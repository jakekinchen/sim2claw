// Shared helpers for the capability_* Kinex tools (not itself a tool).
//
// Simulation tier only: these tools run `uv run --locked sim2claw capability ...`
// in this repository, never request the physical tier and never touch hardware.
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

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

const KILL_GRACE_MS = 2_000

// Runs a command in its own process group so that an abort or timeout reaches
// the multiprocessing workers that discover/compile spawn, not just `uv`.
// Only the group created here is signalled: SIGTERM, then SIGKILL after a grace.
export function runGrouped(command, argv, { cwd, signal, timeoutMs, maxBuffer = 64 * 1024 * 1024 }) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, argv, { cwd, detached: true, stdio: ['ignore', 'pipe', 'pipe'] })
    let stdout = ''
    let stderr = ''
    let timedOut = false
    let aborted = false
    let killTimer
    const capture = (current, chunk) => (current + chunk).slice(-maxBuffer)
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout = capture(stdout, chunk) })
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr = capture(stderr, chunk) })
    const signalGroup = name => {
      try { process.kill(-child.pid, name) } catch { /* group already gone */ }
    }
    const stop = () => {
      signalGroup('SIGTERM')
      killTimer ??= setTimeout(() => signalGroup('SIGKILL'), KILL_GRACE_MS)
    }
    const onAbort = () => { aborted = true; stop() }
    if (signal?.aborted) onAbort()
    else signal?.addEventListener('abort', onAbort, { once: true })
    const timer = timeoutMs ? setTimeout(() => { timedOut = true; stop() }, timeoutMs) : undefined
    child.on('error', error => {
      clearTimeout(timer)
      clearTimeout(killTimer)
      reject(error)
    })
    child.on('close', code => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      signalGroup('SIGKILL') // reap any worker that outlived the leader
      clearTimeout(killTimer)
      if (aborted) {
        const error = new Error('aborted')
        error.name = 'AbortError'
        reject(error)
      } else resolve({ code, stdout, stderr, timedOut })
    })
  })
}

// Runs one `sim2claw capability` command. Exit 1 means the requested work ran
// and failed (e.g. a capability did not certify); 2 and 3 are caller errors and
// policy refusals. All three still print a JSON verdict on stdout.
export async function capability(args, context, { timeoutMs = 300_000 } = {}) {
  const argv = ['run', '--locked', 'sim2claw', 'capability', ...args]
  let outcome
  try {
    outcome = await runGrouped('uv', argv, { cwd: project, signal: context?.abort, timeoutMs })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    return { exit: -1, failure: String(error.message).trim().slice(-2000) }
  }
  const { code, stdout, stderr, timedOut } = outcome
  const exit = code ?? -1
  if (timedOut) {
    return { exit, failure: `timed out after ${timeoutMs / 1000}s\n${stderr.trim().slice(-1500)}`.trim() }
  }
  if (![0, 1, 2, 3].includes(exit) || !stdout.trim()) {
    return { exit, failure: (stderr || `exited with ${exit}`).trim().slice(-2000) }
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
