import { capability, failureResult, loadZod, present } from '../lib/capability_cli.js'

const z = loadZod()

// Lamp state is the evidence an agent needs; the full joint trace is not.
function trim(outcome) {
  for (const key of ['observations_before', 'observations_after']) {
    const observations = outcome?.[key]
    if (observations && typeof observations === 'object') delete observations.joint_state
  }
  return outcome
}

export default {
  description: 'Run a published capability in MuJoCo simulation through the permissioned gateway and report whether its goal held. Simulation tier only: this tool never requests the physical tier, and physical execution stays with the reviewed physical gateway. Use capability_list for tool names.',
  parameters: z.object({
    tool_name: z.string().regex(/^[a-z][a-z0-9_]*_v[0-9]+$/).describe('Gateway tool name from capability_list, e.g. panel_lamp_b_turn_on_v1'),
    arguments: z.record(z.string(), z.unknown()).optional().describe('Tool arguments as a JSON object; must satisfy the capability input schema (the panel capabilities take none)'),
  }),
  async execute(args, context) {
    const given = args.arguments ?? {}
    if ('tier' in given) {
      return present('Capability invoke blocked', 'This tool runs the simulation tier only; do not pass a tier argument.', true)
    }
    const result = await capability(['invoke', args.tool_name, '--args', JSON.stringify(given)], context, { timeoutMs: 300_000 })
    if (result.failure) return failureResult('Capability invoke failed', result)
    const outcome = result.parsed ? trim(result.parsed) : result.text
    const ok = result.exit === 0 && result.parsed?.success === true
    return present(ok ? `${args.tool_name} succeeded (simulation)` : `${args.tool_name} did not succeed`, outcome, !ok)
  },
}
