import { execFile } from 'node:child_process'
import { mkdtemp, rename, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const runCommand = promisify(execFile)
const project = fileURLToPath(new URL('../../', import.meta.url))
const snapshot = fileURLToPath(new URL('../support/ChessCameraSnapshot.swift', import.meta.url))

async function capturePi(run, signal) {
  const host = 'vexy@vexy.local'
  const result = { name: 'pi-board', host, model_id: 'imx708_wide' }
  const rawFile = 'pi-board-raw.jpg'
  const file = 'pi-board.jpg'
  const startedAt = new Date().toISOString()
  try {
    // The known key for this workcell Pi is also pinned under its former IP.
    const { stdout } = await runCommand('/usr/bin/ssh', [
      '-4', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
      '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2',
      '-o', 'StrictHostKeyChecking=yes', '-o', 'HostKeyAlias=192.168.1.117', host,
      'timeout', '-k', '2s', '12s', 'rpicam-still', '--nopreview', '--timeout', '1500',
      '--width', '4608', '--height', '2592', '--hflip', '--vflip',
      '--autofocus-mode', 'auto', '--output', '-',
    ], { encoding: 'buffer', maxBuffer: 8 * 1024 * 1024, signal, timeout: 20_000 })
    const receivedAt = new Date().toISOString()
    await writeFile(path.join(run, rawFile), stdout, { flag: 'wx' })
    await runCommand('ffmpeg', [
      '-nostdin', '-hide_banner', '-loglevel', 'error', '-n', '-i', path.join(run, rawFile),
      '-vf', 'transpose=clock,scale=864:1536', '-frames:v', '1', '-update', '1', path.join(run, file),
    ], { signal, timeout: 8_000 })
    return { ...result, file, raw_file: rawFile, rotation_degrees: 90,
      raw_size_px: [4608, 2592], size_px: [864, 1536],
      capture_requested_at: startedAt, image_received_at: receivedAt }
  } catch (error) {
    signal.throwIfAborted()
    return { ...result, error: String(error.stderr || error.message).trim().slice(0, 1500) }
  }
}

export default {
  description: 'Capture fresh stills from this workcell’s Logitech, two InnoMaker cameras, and Raspberry Pi board camera. Reads cameras only.',
  async execute(_arguments, context) {
    const run = await mkdtemp(path.join(project, 'runs', 'kinex-uvc-'))
    const { stdout } = await runCommand('/usr/bin/swift', [snapshot, run], {
      cwd: project, signal: context.abort, timeout: 45_000,
    })
    const receipt = JSON.parse(stdout)
    receipt.cameras.push(await capturePi(run, context.abort))
    const images = receipt.cameras.filter(camera => camera.file)
    const output = { ...receipt, receipt_path: path.relative(project, path.join(run, 'receipt.json')) }
    await writeFile(path.join(run, 'receipt.tmp'), JSON.stringify(output, null, 2) + '\n', { flag: 'wx' })
    await rename(path.join(run, 'receipt.tmp'), path.join(run, 'receipt.json'))
    return {
      title: `${images.length}/${receipt.cameras.length} chess camera views captured`,
      output: JSON.stringify(output, null, 2),
      attachments: images.map(camera => ({ mime: 'image/jpeg', path: path.join(run, camera.file) })),
      isError: images.length === 0,
    }
  },
}
