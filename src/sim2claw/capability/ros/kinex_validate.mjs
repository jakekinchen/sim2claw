// Validate Kinex device profiles with the installed Kinex package's own code.
//
// Usage: node kinex_validate.mjs <@kinex/core dir> <.kinex/devices dir> < trees.json
//
// For every <devices>/<name>/profile.yaml: parse it with Kinex's YAML library,
// as ProfileStore.readDevice does, and validate it with Kinex's Zod schema
// (Device.safeParse). trees.json maps a device name to the URDF tree Kinex's
// Python reader (kinex.common.urdf.read_tree) resolved for it; with a tree,
// the device also gets the checks Kinex runs once its model resolves
// (frameErrors for the device, jointErrors or gripErrors). Finally the frame
// graph of all devices is checked as ProfileStore.validateFrames does.
// Prints one JSON object: {devices: {name: {ok, issues, model_errors,
// profile}}, frame_errors}. Reads only; writes nothing.
import { readdirSync, readFileSync, existsSync } from "node:fs"
import { createRequire } from "node:module"
import path from "node:path"
import { pathToFileURL } from "node:url"

const [core, devicesDir] = process.argv.slice(2)
if (!core || !devicesDir) {
  console.error("usage: node kinex_validate.mjs <@kinex/core dir> <.kinex/devices dir> < trees.json")
  process.exit(2)
}
const load = (file) => import(pathToFileURL(path.join(core, "dist", "device", "profile", file)).href)
const { Device } = await load("schema.js")
const { resolvedTrees, urdfSpec, UrdfTree } = await load("urdf.js")
const { jointErrors } = await load("joint.js")
const { gripErrors } = await load("gripper.js")
const { frameErrors } = await load("frames.js")
const yamlPath = createRequire(path.join(core, "package.json")).resolve("yaml")
const { parse } = await import(pathToFileURL(yamlPath).href)

const input = readFileSync(0, "utf8").trim()
const trees = input ? JSON.parse(input) : {}
const result = { devices: {}, frame_errors: [] }
const parsed = []
for (const entry of readdirSync(devicesDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
  const file = path.join(devicesDir, entry.name, "profile.yaml")
  if (!entry.isDirectory() || !existsSync(file)) continue
  const out = { ok: false, issues: [], model_errors: [], profile: null }
  result.devices[entry.name] = out
  let raw
  try {
    raw = parse(readFileSync(file, "utf8"))
  } catch (error) {
    out.issues.push(`YAML: ${error instanceof Error ? error.message : String(error)}`)
    continue
  }
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    out.issues.push("expected a YAML mapping")
    continue
  }
  const checked = Device.safeParse(raw)
  if (!checked.success) {
    out.issues = checked.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`)
    continue
  }
  const device = checked.data
  out.ok = true
  out.profile = device
  parsed.push(device)
  const spec = urdfSpec(device)
  const tree = trees[device.name]
  if (spec && tree) {
    const resolved = UrdfTree.parse(tree)
    resolvedTrees.set(spec, resolved)
    out.model_errors = [
      ...frameErrors([device], false),
      ...(device.type === "joint" ? jointErrors(device, resolved) : gripErrors(device, resolved)),
    ]
  } else if (spec) {
    out.model_errors = ["URDF tree not supplied"]
  }
}
result.frame_errors = frameErrors(parsed)
process.stdout.write(JSON.stringify(result))
