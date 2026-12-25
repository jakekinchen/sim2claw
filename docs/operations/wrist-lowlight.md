# Replay a dark wrist pickup

The offline estimator checks whether the camera recorded enough detail to measure the arm's offset from a pawn at pre-close height. It has no connection to motion control. The live observer and its P90 minimum of 90 are unchanged. A replay cannot resume a trial.

## Reproduce an archived stop

From the sim2claw root, set `recording` to a transfer's `loaded_transfer/controller` directory. On the lab Mac run

```sh
PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ~/.local/bin/training-ram run --gib 4 -- .venv/bin/python -B \
  tools/replay_wrist_lowlight.py "$recording"
```

The command reads a stopped wrist exposure check with zero executed corrections, one wrist frame index, the trial receipt and its original exposure JPEGs. It checks the transfer, camera, calibration IDs, sample count, sequence and timestamps. Every frame needs a nearby recorded sample of all six joints. Each output source includes the JPEG digest, height, orientation and time skew. The old recorder has only nearest joint samples. It cannot establish the pose during movement.

## Interpret the result

* P90 is the 90th percentile of sampled grayscale levels. Equal P90 values can hide differences in contrast, blur, color and noise.
* The estimator checks the unmodified frames first. In low light it checks the fixed finger, jaw color and pawn region, then combines stationary images by taking the median at each pixel before bounded color and gain adjustment. It compares a template match against the edge of the pawn head and perturbs the gain to check sensitivity. The last image must still support the measurement. An earlier clear image cannot rescue an obstructed last view.
* `estimate.ok` means a measurement was available. File and rank errors are **arm minus pawn** in millimeters. The uncertainty includes a provisional low-light allowance. Repeated frames share calibration error and do not provide independent physical samples.
* `overhead_context`, when present, compares the wrist estimate with the final encoder-based pinch position minus an earlier overhead pawn observation. Both estimates can have systematic errors. This comparison does not participate in estimation. The library can separately use an independent prior to reject disagreement. It never blends that prior into the result.
* For a controlled comparison, capture paired bright and dim frames without moving the arm or pawn between exposures. Vary position, tile color, approach direction and occlusion between pairs. Measure the actual pinch-to-pawn offset independently and bracket exposures with encoder samples. Report rejected cases as well as radial error and changes in decisions near the correction threshold.

## Regression tests

```sh
PYTHONPATH="$PWD:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ~/.local/bin/training-ram run --gib 4 -- .venv/bin/python -B -m pytest -q \
  tests/test_wrist_lowlight.py tests/test_replay_wrist_lowlight.py
```

Archived-image tests use `GYROID_OUTPUTS` and `CODEX_RECORDINGS`. The default roots are `~/Developer/Gyroid/outputs` and `~/Documents/Codex`. Missing local recordings skip the corresponding cases. Synthetic and recorded views of a single pose measure photometric consistency. Independent position measurements are necessary to establish physical accuracy.
