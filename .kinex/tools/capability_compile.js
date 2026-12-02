import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { capability, defaultModel, project, failureResult, loadZod, modelExists, present } from '../lib/capability_cli.js'

const z = loadZod()

export default {
  description: 'Compile a capability spec against the functional model and publish it only if it certifies on frozen held-out simulation seeds at the default bar (20 held-out seeds, Wilson lower bound at least 0.8; the certification bar is not a parameter). A spec that cannot be achieved comes back as failed with a reason for every backend rung. Run capability_discover first. Simulation proof class only. Can take several minutes.',
  parameters: z.object({
    capability_id: z.string().regex(/^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$/).describe('Dotted lowercase id, e.g. panel.lamp_b.turn_on'),
    title: z.string().min(1).describe('Short human title'),
    description: z.string().min(1).describe('What the capability achieves'),
    goal_kind: z.enum(['observable_equals', 'observable_pulse']).describe('observable_equals: the channel ends at value; observable_pulse: the channel becomes true at some point'),
    channel: z.string().min(1).describe('Observable channel, e.g. lamp_b'),
    value: z.boolean().optional().describe('Required for observable_equals: the final channel value; ignored for observable_pulse'),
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
      // The certification bar (development / held-out seeds, threshold) is the
      // CLI default and deliberately not an agent parameter: the agent being
      // certified must not choose how hard its certificate is to get.
      const argv = ['compile', '--spec', specPath, '--model', model]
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
