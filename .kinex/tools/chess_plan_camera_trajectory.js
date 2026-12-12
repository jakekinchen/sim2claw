import { execFile } from 'node:child_process'
import { mkdtemp } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)
const project = fileURLToPath(new URL('../../', import.meta.url))

export default {
  description: 'Build fixed-elbow and articulated B1 to B2 trajectory candidates offline from this arm’s recorded camera calibration. Returns holdout errors and reach at each phase.',
  async execute(_args, context) {
    const output = await mkdtemp(path.join(project, 'runs', 'kinex-camera-route-'))
    const { stdout } = await run('uv', ['run', '--locked', 'python',
      '.kinex/support/calibrated_pawn_route.py', 'runs/kinex-board-calibration-dec01/survey.json',
      path.join(output, 'trajectory.json')], { cwd: project, signal: context.abort, timeout: 90_000 })
    return { title: 'Camera-calibrated B1 to B2 candidate trajectories', output: stdout, attachments: [] }
  },
}
