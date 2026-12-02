# Capability stack tools for Kinex

Simulation tier only. Nothing here opens a camera or serial port or commands
physical motion; a physical request is refused by the gateway.

| Tool | Runs | Purpose |
| --- | --- | --- |
| `capability_discover` | `sim2claw capability discover` | Act on the simulated interface panel and write `outputs/capability-model/functional-model.json`. Parameters: `workers`, `seed`, `presses`, `slides` (all optional). |
| `capability_compile` | `sim2claw capability compile` | Compile a spec (`capability_id`, `title`, `description`, `goal_kind`, `channel`, `value`; optional `model`) and publish it if it certifies on frozen held-out seeds at the CLI's default bar (5 development and 20 held-out seeds, Wilson lower bound at least 0.8). The bar is not a tool parameter: the agent being certified cannot choose it, and the registry refuses a weaker bar than the published one within a major. |
| `capability_list` | `sim2claw capability list --json` | List published capabilities and their certification evidence. |
| `capability_invoke` | `sim2claw capability invoke` | Run a published capability (`tool_name`, optional `arguments`) in simulation and report the verdict. |

Skill: `.kinex/skills/capability-compiler/SKILL.md`.

## Registry

Published capabilities live under `$SIM2CLAW_CAPABILITY_REGISTRY` or
`outputs/capability-registry` (git-ignored). Gateway receipts and the audit log go
to `runs/capability-gateway`.

## Implementation notes

- Tools are Kinex 1.1.4 JavaScript modules with a Zod v4 `parameters` schema.
  The repository has no `node_modules`, so `.kinex/lib/capability_cli.js` loads
  Kinex's own zod: `createRequire(process.argv[1])('zod')` from the Kinex launcher
  script, falling back to `~/.local/share/kinex/install/node_modules/zod`. It writes
  nothing into the Kinex install.
- Shared code is in `.kinex/lib/` so Kinex does not load it as a tool.
- Each tool spawns `uv run --locked sim2claw capability ...` in the repository root
  and passes Kinex's abort signal to the child process.

## Command line

```
uv run --locked sim2claw capability specs
uv run --locked sim2claw capability discover [--out PATH] [--workers N]
uv run --locked sim2claw capability compile --spec SPEC.json --model MODEL.json [--development N --heldout N --threshold X]   # bar options: humans only
uv run --locked sim2claw capability list [--json]
uv run --locked sim2claw capability invoke TOOL_NAME [--args JSON] [--client ID]
uv run --locked sim2claw capability serve-mcp [--client ID] [--policy PATH]
uv run --locked sim2claw capability serve-rest [--client ID] [--port N] [--policy PATH]   # serves client ID only
uv run --locked sim2claw capability demo
```
