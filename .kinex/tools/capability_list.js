import { capability, failureResult, loadZod, present } from '../lib/capability_cli.js'

const z = loadZod()

export default {
  description: 'List the published, certified capabilities (the latest active version of each) with tool name, backend and held-out certification evidence. Read-only.',
  parameters: z.object({}),
  async execute(_args, context) {
    const result = await capability(['list', '--json'], context, { timeoutMs: 60_000 })
    if (result.failure || result.exit !== 0) return failureResult('Capability list failed', result)
    return present(`${result.parsed?.capabilities?.length ?? 0} published capabilities`, result.parsed ?? result.text)
  },
}
