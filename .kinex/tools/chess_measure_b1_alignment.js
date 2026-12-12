import { execFile } from 'node:child_process'
import { writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import capture from './chess_capture_cameras.js'

const run = promisify(execFile)
const project = fileURLToPath(new URL('../../', import.meta.url))

export default {
  description: 'Capture the stationary workcell. Measure the B1 crown in the Logitech and Pi views and distinguish B1 from A2 between the wrist camera landmarks at the registered approach pose. Results are image pixels.',
  async execute(args, context) {
    const snapshot = await capture.execute(args, context)
    const dir = path.dirname(JSON.parse(snapshot.output).receipt_path)
    const { stdout } = await run('uv', ['run', '--locked', 'python', '.kinex/support/b1_alignment.py', dir], {
      cwd: project, signal: context.abort, timeout: 15_000,
    })
    const result = JSON.parse(stdout)
    const receipt = path.join(dir, 'b1-alignment.json')
    await writeFile(path.join(project, receipt), stdout, { flag: 'wx' })
    return {
      title: result.both_views_measured ? 'B1 camera offsets measured' : 'B1 camera alignment unavailable',
      output: JSON.stringify({ ...result, receipt }, null, 2), attachments: snapshot.attachments,
      isError: !result.both_views_measured,
    }
  },
}
