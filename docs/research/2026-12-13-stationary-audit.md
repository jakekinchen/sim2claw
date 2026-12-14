# What the cameras saw at startup and shutdown

**December 13.** Four [new passive observations](../../runs/qualification/stationary-audit-dec13/passive-1797147184632807000.json)
over 3.25 seconds agree with each other and with the observations from about
39 minutes earlier. This is sampled repeatability across two windows.
The elbow position is 3051 and its retained goal is 2979. Every torque bit
read zero. The gateway sent no register writes or motion commands.

## What the historical starts tell us

The [video replay](../../runs/qualification/stationary-audit-dec13/paired-result.json)
covers 16 overhead views and 14 side views. These are 14 December 11
bench sessions including interrupted attempts, the December 12 stationary
hold and the December 12 wrist trial with delayed elbow travel. They are
16 events. The two views of the same event are correlated.

* The largest elbow mismatch, 155 counts, was in an aborted session with
  no subsequent trajectory. The tracked arm patch shifted by at most
  0.051 image pixels overhead and 0.075 from the side relative to the
  reference features in the sampled startup frames.
* The largest overhead movement estimate was 2.66 pixels. The supposedly
  fixed board also shifted 1.60 pixels, beginning before the first logged
  hold phase. The side-view arm estimate was only 0.074 pixels. This
  discrepancy prevents attributing the overhead change to arm motion.
* The [earlier stationary hold](../../runs/qualification/drag_v1/direct-hold-01/receipt.json)
  started at elbow 2984 with retained goal 2979. Its 40 loaded readings
  reported zero travel and the independent endpoints were identical.
  It had only 40 release samples and no goal-write timing. It cannot
  validate the present 72-count mismatch or the current 121-sample check.
* During the known 66-count release incident the side view showed about
  31 pixels of relative travel. The larger 161-count event was already
  moving before disable. Both views lost tracks during parts of that
  release. Missing observations are unknown. Peak pixels are not a
  calibration of displacement in millimeters.

### How to interpret these numbers

The [replay tool](../../tools/audit_stationary_video.py) uses the
[inspected image regions](../../runs/qualification/stationary-audit-dec13/paired.json)
and tracks corners directly from each window's reference frame. It rejects
inconsistent forward and backward matches and estimates a partial affine
fit to exclude outliers. It subtracts the median motion of static scene
features. Units are pixels on a 1080 by 612 analysis image. Decimal places
describe tracker output, not certified optical accuracy. The measurement
does not bound axial travel, deformation or movement between frames.

Each startup window begins at least 150 ms before the first recorded hold
phase and extends at least 400 ms after. That phase is a software timestamp,
not the electrical activation time. Frame matching uses presentation
timestamps, with worst absolute decoder residual under 0.84 ms relative to
the recording index. This residual does not measure synchronization with
the servo clock. The wrist trial has only host timestamps plus relative
movie times. Other recordings retain separate camera and callback times.
In the 155-count case the callbacks lagged by about 82 ms overhead and
47 ms from the side. Gaps of about 34–42 ms between images allow a brief
transient to go unseen. The [simulated 10 ms event](2026-12-13-startup-history.md)
is still hypothetical.

## A separate check for reaching park

The [bench replay](../../runs/qualification/stationary-audit-dec13/parking.json)
compared terminal telemetry with each run's final logged desired pose.
Six of fourteen had evidence of a stationary hold at the requested pose.
Four more were stationary but missed an arm joint by 1.088 degrees.
Four lacked the completed hold, including two interrupted attempts. In
the 161-count release, measured joint position changed by up to 5.1 degrees
in the last six samples. The 76-count release ended during a grasp retry.

Closed-loop pick-and-place now records its park target before departure.
After shutdown it checks for six or more consecutive park samples spanning
at least 250 ms, no gap over 100 ms through disable, a constant requested
target, and agreement with the last pre-disable encoder reading. Across
that window the measured spread must stay within six counts per joint and
the pose within one degree per arm joint and two jaw percentage points.
These are local diagnostic thresholds drawn from the existing trajectory
and release tests. They do not establish mechanical safety. A missing,
moving or inaccurate park fails the receipt independently of release.
The existing fault shutdown still runs immediately. This change adds
no powered recovery, retry or dwell.

## Reopening physical evaluation

A supported, independently inspected configuration and a verified means of
reconciling the servo targets are still missing. The strict model also
reports a 0.91 mm clearance deficit at the recorded folded pose. The
agent profile rejects the divergent checkout. No software was deployed.
A matched, supervised stationary engagement and full release with
independent observation spanning first activation and the next passive
start are prerequisites for attributing any autonomy result to this
configuration.

The [closed-loop regression suite](../../runs/qualification/stationary-audit-dec13/regression.log)
passed 122 tests. The [park and video fixtures](../../runs/qualification/stationary-audit-dec13/audit-tests.log)
passed another 14, including interrupted parking, stale clocks, a final
encoder slip, a shifted synthetic image and missing image texture.
