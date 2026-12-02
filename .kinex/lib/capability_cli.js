// Shared helpers for the capability_* Kinex tools (not itself a tool).
//
// Simulation tier only: these tools run `uv run --locked sim2claw capability ...`
// in this repository, never request the physical tier and never touch hardware.
import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)

export const project = fileURLToPath(new URL('../../', import.meta.url))
export const defaultModel = path.join(project, 'outputs', 'capability-model', 'functional-model.json')
const OUTPUT_LIMIT = 28_000

// Kinex tools must describe their parameters with the zod that Kinex itself
// uses (v4). The repository has no node_modules, so resolve it from the Kinex
// launcher script (process.argv[1]), then from the managed install directory.
export function loadZod() {
  const candidates = []
  if (process.argv[1]) candidates.push(() => createRequire(process.argv[1])('zod'))
  const install = path.join(homedir(), '.local', 'share', 'kinex', 'install', 'node_modules', 'zod')
  candidates.push(() => createRequire(path.join(install, 'package.json'))(install))
  const failures = []
  for (const load of candidates) {
    try {
      const module = load()
      const z = module.z ?? module
      if (typeof z.object === 'function') return z
    } catch (error) {
      failures.push(error.message)
    }
  }
  throw new Error(`Cannot resolve Kinex's zod (${failures.join('; ')}). Run these tools from Kinex.`)
}

export function truncate(text) {
  return text.length <= OUTPUT_LIMIT ? text : `${text.slice(0, OUTPUT_LIMIT)}\n... [truncated ${text.length - OUTPUT_LIMIT} characters]`
}

export function present(title, value, isError = false) {
  const text = typeof value === 'string' ? value : JSON.stringify(value, null, 2)
  return { title, output: truncate(text), isError }
}

export function modelExists(file) {
  return existsSync(file)
}

// Runs one `sim2claw capability` command. Exit 1 means the requested work ran
// and failed (e.g. a capability did not certify); 2 and 3 are caller errors and
// policy refusals. All three still print a JSON verdict on stdout.
export async function capability(args, context, { timeoutMs = 300_000 } = {}) {
  const argv = ['run', '--locked', 'sim2claw', 'capability', ...args]
  let stdout
  let exit = 0
  let stderr = ''
  try {
    ;({ stdout, stderr } = await run('uv', argv, {
      cwd: project, signal: context?.abort, timeout: timeoutMs, maxBuffer: 64 * 1024 * 1024,
    }))
  } catch (error) {
    if (error.name === 'AbortError' || context?.abort?.aborted) throw error
    if (typeof error.code !== 'number' || !String(error.stdout ?? '').trim()) {
      const reason = error.killed ? `timed out after ${timeoutMs / 1000}s` : (error.stderr || error.message)
      return { exit: error.code ?? -1, failure: String(reason).trim().slice(-2000) }
    }
    ;({ stdout, stderr } = error)
    exit = error.code
  }
  let parsed = null
  try {
    parsed = JSON.parse(stdout)
  } catch {
    // Not JSON: return the raw text.
  }
  return { exit, parsed, text: stdout, stderr }
}

export function failureResult(title, result) {
  return present(title, result.failure ?? result.parsed ?? result.text, true)
}
