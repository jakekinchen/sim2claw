import { execFile } from 'node:child_process'
import { writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import capture from './chess_capture_cameras.js'

const run = promisify(execFile)
const project = fileURLToPath(new URL('../../', import.meta.url))

export default {
  description: 'Capture the stationary chess workcell and check the visible B1 and B2 crown regions in the Logitech and Pi views. Returns visual evidence for placement review.',
  async execute(args, context) {
    const snapshot = await capture.execute(args, context)
    const captureDirectory = path.dirname(JSON.parse(snapshot.output).receipt_path)
    const { stdout } = await run('uv', ['run', '--locked', 'python',
      '.kinex/support/b1_b2_camera_review.py', captureDirectory], {
      cwd: project, signal: context.abort, timeout: 20_000,
    })
    const report = JSON.parse(stdout)
    const receipt = path.join(project, captureDirectory, 'b1-b2-camera-review.json')
    await writeFile(receipt, stdout, { flag: 'wx' })
    const attachments = Object.values(report.views)
      .filter(view => view.review_image)
      .map(view => ({ mime: 'image/jpeg', path: view.review_image }))
    return {
      title: 'B1 to B2 camera review',
      output: JSON.stringify({ ...report, receipt }, null, 2),
      attachments: [...attachments, ...snapshot.attachments],
      isError: attachments.length === 0,
    }
  },
}
