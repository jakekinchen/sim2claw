import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { capability, defaultModel, project, failureResult, loadZod, modelExists, present } from '../lib/capability_cli.js'

const z = loadZod()

export default {
  description: 'Compile a capability spec against the functional model and publish it only if it certifies on frozen held-out simulation seeds. A spec that cannot be achieved comes back as failed with a reason for every backend rung. Run capability_discover first. Simulation proof class only. Can take several minutes.',
  parameters: z.object({
    capability_id: z.string().regex(/^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$/).describe('Dotted lowercase id, e.g. panel.lamp_b.turn_on'),
    title: z.string().min(1).describe('Short human title'),
    description: z.string().min(1).describe('What the capability achieves'),
    goal_kind: z.enum(['observable_equals', 'observable_pulse']).describe('observable_equals: the channel ends at value; observable_pulse: the channel becomes true at some point'),
    channel: z.string().min(1).describe('Observable channel, e.g. lamp_b'),
    value: z.boolean().optional().describe('Required for observable_equals: the final channel value; ignored for observable_pulse'),
    development: z.number().int().min(0).max(50).optional().describe('Development seeds (default 5)'),
    heldout: z.number().int().min(1).max(100).optional().describe('Held-out certification seeds (default 20)'),
    threshold: z.number().min(0).max(1).optional().describe('Minimum Wilson lower bound on held-out success (default 0.8)'),
    model: z.string().optional().describe('Functional model path (relative paths resolve against the repository root; default outputs/capability-model/functional-model.json)'),
  }),
  async execute(args, context) {
    const goal = { kind: args.goal_kind, channel: args.channel }
    if (args.goal_kind === 'observable_equals') {
      if (args.value === undefined) {
        return present('Capability compile blocked', 'observable_equals needs a boolean value.', true)
      }
      goal.value = args.value
    }
    const model = args.model ? path.resolve(project, args.model) : defaultModel
    if (!modelExists(model)) {
      return present('Capability compile blocked', `No functional model at ${model}. Run capability_discover first.`, true)
    }
    const spec = {
      capability_id: args.capability_id,
      title: args.title,
      description: args.description,
      goal,
      workcell_id: 'capability_lab_v1',
    }
    const scratch = await mkdtemp(path.join(tmpdir(), 'kinex-capability-'))
    try {
      const specPath = path.join(scratch, 'spec.json')
      await writeFile(specPath, JSON.stringify(spec))
      const argv = ['compile', '--spec', specPath, '--model', model]
      if (args.development !== undefined) argv.push('--development', String(args.development))
      if (args.heldout !== undefined) argv.push('--heldout', String(args.heldout))
      if (args.threshold !== undefined) argv.push('--threshold', String(args.threshold))
      const result = await capability(argv, context, { timeoutMs: 1_800_000 })
      if (result.failure) return failureResult('Capability compile failed', result)
      const published = result.exit === 0 && result.parsed?.published === true
      return present(
        published ? `Published ${result.parsed.tool_name}` : 'Capability not published',
        result.parsed ?? result.text,
        !published,
      )
    } finally {
      await rm(scratch, { recursive: true, force: true })
    }
  },
}
