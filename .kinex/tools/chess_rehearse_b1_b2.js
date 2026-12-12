import { execFile } from 'node:child_process'
import { mkdtemp, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)
const project = fileURLToPath(new URL('../../', import.meta.url))

export default {
  description: 'Rehearse the B1 to B2 side grasp in the canonical MuJoCo scene with a recorded SO-101 start. Simulation only.',
  async execute(_arguments, context) {
    const { stdout } = await run('uv', ['run', '--locked', 'python', '.kinex/support/b1_b2_rehearsal.py'], {
      cwd: project, signal: context.abort, timeout: 60_000,
    })
    const result = JSON.parse(stdout)
    const dir = await mkdtemp(path.join(project, 'runs', 'kinex-b1-b2-'))
    const receipt = path.join(dir, 'rehearsal.json')
    await writeFile(receipt, stdout, { flag: 'wx' })
    return {
      title: result.rehearsal_passed ? 'B1 to B2 rehearsal passed' : 'B1 to B2 rehearsal failed',
      output: JSON.stringify({ ...result, receipt: path.relative(project, receipt) }, null, 2),
      isError: !result.rehearsal_passed,
    }
  },
}
