import { capability, failureResult, loadZod, present } from '../lib/capability_cli.js'

const z = loadZod()

export default {
  description: 'Discover what the simulated interface panel does by acting on it, and write a functional model for capability_compile. Simulation only: it presses and slides every candidate element in MuJoCo and records which lamps react. Takes about a minute.',
  parameters: z.object({
    workers: z.number().int().min(1).max(8).optional().describe('Parallel worker processes (default 4)'),
    seed: z.number().int().min(0).optional().describe('Discovery seed (default 0)'),
    presses: z.number().int().min(1).max(10).optional().describe('Press trials per element (default 3)'),
    slides: z.number().int().min(1).max(10).optional().describe('Slide trials per direction (default 2)'),
  }),
  async execute(args, context) {
    const argv = ['discover']
    if (args.workers !== undefined) argv.push('--workers', String(args.workers))
    if (args.seed !== undefined) argv.push('--seed', String(args.seed))
    if (args.presses !== undefined) argv.push('--presses', String(args.presses))
    if (args.slides !== undefined) argv.push('--slides', String(args.slides))
    const result = await capability(argv, context, { timeoutMs: 900_000 })
    if (result.failure || result.exit !== 0) return failureResult('Capability discovery failed', result)
    return present('Capability discovery finished', result.parsed ?? result.text)
  },
}
