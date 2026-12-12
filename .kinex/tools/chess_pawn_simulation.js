import { execFile } from 'node:child_process'
import { access, mkdtemp } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const evaluate = promisify(execFile)
const project = fileURLToPath(new URL('../../', import.meta.url))
const episodes = path.join(project, 'runs', 'geometric-pawn-sequence')
const cases = [
  ['canonical', '20260726-c8-a6-canonical-v2', true],
  ['alternate-wrist-path', '20260727-c8-a6-current-wrist-homotopy-v1', false],
]

export default {
  description: 'Replay two fixed c8-to-a6 SO-101 pawn trajectories in MuJoCo and report strict outcomes. This tool uses local Sim2Claw evidence and has no hardware interface.',
  async execute(_arguments, context) {
    for (const [, episode] of cases) {
      try {
        await access(path.join(episodes, episode, 'recording_receipt.json'))
      } catch (error) {
        if (error.code !== 'ENOENT') throw error
        return { title: 'Chess simulation blocked', output: `Missing local episode ${episode}.`, isError: true }
      }
    }

    const run = await mkdtemp(path.join(project, 'runs', 'kinex-chess-'))
    const results = []
    for (const [name, episode, expectedSuccess] of cases) {
      const receipt = path.join(run, `${name}.json`)
      const args = ['run', '--locked', 'sim2claw', 'source-eval', '--episode', path.join(episodes, episode), '--output', receipt]
      let stdout
      try {
        ({ stdout } = await evaluate('uv', args, { cwd: project, signal: context.abort, timeout: 60_000 }))
      } catch (error) {
        // The evaluator exits 1 for an evaluated failure and still emits its receipt.
        if (error.code !== 1 || !error.stdout.trim()) throw error
        stdout = error.stdout
      }
      const verdict = JSON.parse(stdout)
      const metrics = verdict.measurements
      results.push({
        case: name,
        episode,
        receipt: path.relative(project, receipt),
        expected_success: expectedSuccess,
        strict_success: verdict.strict_success,
        exact_sample_hold_replay: verdict.exact_float32_sample_hold_replay_passed,
        outcome: verdict.terminal_outcome,
        lift_m: metrics.maximum_piece_rise_m,
        final_xy_error_m: metrics.final_xy_error_m,
        upright_cosine: metrics.final_upright_cosine,
        wrong_piece_contact: metrics.wrong_piece_contact,
      })
    }
    const passed = results.every(result =>
      result.exact_sample_hold_replay === true &&
      result.strict_success === result.expected_success &&
      result.wrong_piece_contact === !result.expected_success)
    return {
      title: passed ? 'Chess simulation controls matched' : 'Unexpected chess simulation result',
      output: JSON.stringify({ proof_class: 'mujoco_geometric_replay', passed, results }, null, 2),
      isError: !passed,
    }
  },
}
