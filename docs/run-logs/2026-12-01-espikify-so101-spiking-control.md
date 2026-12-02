# Espikify-inspired SO-101 control in MuJoCo

A 64-unit spiking controller trained by imitation and ran in a host C99 kernel.
The kernel matched the NumPy implementation on 8,712 recorded observations and
1,452 observations from live simulation. Both the spiking and matched dense
controllers failed the 40 mm lift gate and full placement gate on all four
held-out resets. The earlier same-phase waypoint interpolation remains the best
observed lift and placement-error reference in this comparison.

## What transferred

The upstream work uses learned spiking control and event-driven C inference on a
flapping-wing robot. The pinned Espikify revision
`c67539e2f2b943c8278e7c3b7bd52dbf73371025` targets specific flight inputs and a
scalar pitch output. Sim2Claw implements a fresh six-joint kernel. It accumulates
synaptic current using the current continuous input and previous spikes,
updates membrane voltage, emits a spike strictly above threshold, and resets
voltage while retaining current. The C kernel sums active weight columns for
recurrence and readout. [Paper](https://arxiv.org/html/2605.19430v3) ·
[Pinned converter](https://github.com/NEAR-the-future/Espikify/blob/c67539e2f2b943c8278e7c3b7bd52dbf73371025/src/espikify/converter.py) ·
[Pinned MIT license](https://github.com/NEAR-the-future/Espikify/blob/c67539e2f2b943c8278e7c3b7bd52dbf73371025/LICENSE)

Both models learn a residual relative to the observed current joint position
for all six targets, including the gripper. They get the same live simulated
joint positions, destination XY, exact simulator-injected reset offset, piece
identity, and phase and progress from the frozen clock. Each output is held for
10 original 5 ms MuJoCo steps and follows the existing actuator limits. Each
episode starts with fresh recurrent state. The dense comparator uses a tanh
activation and continuous membrane state. Both use the same layer widths,
initial weight draws, normalization, 100 Adam epochs, and Smooth L1 loss. The
spiking model trains with a sigmoid surrogate and uses binary spikes in the
forward pass. Training uses the project's pinned CPU PyTorch and NumPy.
Evaluation loads frozen weights and uses NumPy for the dense model and C99 for
the spiking model. The existing independent consequence evaluator scores each
rollout. The C compiler, flags, and source digest are recorded in the report.

## Frozen comparison

The fit used all 24 verified nominal simulation episodes (8,712 rows). Neither
fit nor evaluation read held-out demonstrations. The contract supplies only the
reset and goal for each held-out episode. Supplying the held-out dataset as the
training input to the evaluation CLI failed at the source receipt check. The
earlier waypoint plans use the same
resets and consequence gates. Their linear mode has access to the next waypoint
in its precomputed plan. The matched architecture comparison is between the two
closed-loop controllers, both run under sample hold.
[Prior replay receipt](2026-12-02-corl-project-and-offline-waypoint-reference.md)

| Controller | Lift gate | Full placement | Mean final XY error |
| --- | ---: | ---: | ---: |
| Sample-held training waypoint | 2/4 | 0/4 | 168.2 mm |
| Same-phase linear training waypoint | 4/4 | 0/4 | 50.4 mm |
| Dense recurrent imitation | 0/4 | 0/4 | 104.0 mm |
| Spiking recurrent imitation, host C99 | 0/4 | 0/4 | 95.4 mm |

| Seed | Dense lift | Spiking lift | Dense final XY | Spiking final XY |
| --- | ---: | ---: | ---: | ---: |
| 9301 | 0.00 mm | 0.00 mm | 125.72 mm | 125.72 mm |
| 9302 | 0.00 mm | 0.00 mm | 126.26 mm | 126.26 mm |
| 9311 | 14.21 mm | 19.28 mm | 85.40 mm | 63.03 mm |
| 9312 | 14.20 mm | 17.38 mm | 78.55 mm | 66.68 mm |

All final XY errors exceeded the 15 mm placement tolerance. On the recorded
training observations, the dense and spiking action RMSEs were 0.904 and
1.128 mrad. The low teacher-forced errors did not carry over to closed-loop
lift. The pinned training cohort covers one rook destination and two king
destinations. Both evaluated destinations are outside their piece's training
goals. These four trials cannot isolate the cause of the lift failures.

The native spiking trace had zero spikes disagreeing with NumPy. The maximum
normalized readout difference was 7.15e-7 on recorded observations and
4.77e-7 in the simulation shadow. The shadow read the same observations and
never supplied actions. The spiking model activated 39.2% to 42.5% of its hidden
units per decision on average across the held-out runs. This is numerical
agreement and activation evidence for host inference. Embedded timing, power,
and physical task performance remain unmeasured.

## Reproduce

Run from the CoRL worktree with the pinned nominal dataset and a C99 compiler
named `cc` on PATH. Choose a fresh run directory for each fit.

```sh
dataset=/Users/kelly/Developer/sim2claw/datasets/chess_pick_place_groot_v1
run_dir=outputs/offline-spiking-corl-reproduction
mkdir -p "$run_dir"
~/.local/bin/training-ram run --gib 2 -- \
  uv run --locked sim2claw offline-spiking-control train \
  --training-dataset "$dataset" --checkpoints "$run_dir/checkpoints" \
  > "$run_dir/train.json"
~/.local/bin/training-ram run --gib 2 -- \
  uv run --locked sim2claw offline-spiking-control evaluate \
  --training-dataset "$dataset" --checkpoints "$run_dir/checkpoints" \
  > "$run_dir/evaluate.json"
```

The run used arm64, Python 3.12.12, PyTorch 2.11.0, NumPy 2.2.6, MuJoCo 3.10.0,
and Apple Clang 21.0.0. Artifacts are local under
`outputs/offline-spiking-corl-final/`. The nominal dataset receipt SHA-256 is
`f910646690147518f05a89e7157be39b745051d768cece5f0e485b8d11eea3be`.
The evaluator task hash is
`473915817b3a8474f796df53e199df92031d17fad152599a1d43ccecd3f15683`.
Three evaluations of the same checkpoint bytes yielded identical JSON,
SHA-256 `40b5bb17632b1c10a7e96296f18f3d280c05c0cb5fd80f06392084b4a281e0fd`.
The historical waypoint JSON also reproduced byte-for-byte.

Focused tests passed 8/8. The wider GR00T and multisource selection passed
34 tests with the two base failures recorded in the prior replay receipt.
The RAM launcher released both CPU runs and evaluation compiles used ephemeral
files. Reopen the controller experiment when a goal-aware reference has
demonstrated lift on a frozen development split or when verified training
demonstrations cover destination variation for each piece.
