# SO-101 timed motion on the local controller

The existing control server owns all bus access. Gyroid checks the status capability `timed_motion_v1` before sending a trajectory. Its ROS listener and offline analysis commands are documented in the sibling Gyroid checkout under `docs/ROS2.md`.

## Mac controller configuration

Keep this entry in the existing control LaunchAgent dictionary on macOS. The workcell uses `~/Library/LaunchAgents/com.sim2claw.control.plist`.

```xml
<key>ProcessType</key>
<string>Interactive</string>
```

In the December 18 workcell comparison, the default timer bunched encoder reads. The two interactive runs had zero intervals over 40 ms across 300 samples. This setting gives no hard real-time guarantee. The repository does not install or restart the service. Keep the host's device and calibration settings local.

## Stream contract

- `GET /api/status` returns the last measured `encoder_sample` separately from interpolated targets. Check timestamp advancement before recording another sample.
- `POST /api/trajectory` uses a dedicated IPv4 loopback connection with `X-Sim2Claw-Stream: 1` and `Connection: close, X-Sim2Claw-Stream`. Keep the stream open and drain NDJSON feedback through the terminal result. Disconnect cancels motion and attempts to hold measured positions. An active E-stop takes precedence.
- The JSON body specifies the exact owner mode and port, unique revolute joint names, timed positions in degrees, final tolerance in degrees and settling grace in seconds. The owner rejects sleeping joints. The caller must already own an awake, supervised session. The command cannot enable torque.
- Compensation defaults to `off`. The opt-in wrist and arm policies use the controller's local `DEFAULT_SYSID_V2_MODEL` in `sim2claw.actuator_feedforward`. That World Forge candidate file stays outside Git. Missing model data prevents compensated dispatch. Keep the model SHA with each trace. The independent `precision_finish` option defaults to false.
- The success trace records the reference, completed writes, encoder reads and their clocks. Gyroid adds the action identity, original request, completion marker, tool and load before recording an observation. Keep simulation and unverified runs out of physical model fitting.
- `POST /api/encoder-timing` with `X-Sim2Claw-Probe: 1` samples timer dispatch and reads for a connected sleeping arm. It uses the same motion lock. Run it separately from active sessions.

For offline verification run `python -m pytest -q tests/test_timed_trajectory.py` with the sim2claw environment. The tests use MockArmBus and a temporary actuator model.
