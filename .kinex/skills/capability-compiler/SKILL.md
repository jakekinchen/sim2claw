---
name: capability-compiler
description: Discover what an unfamiliar simulated interface does, compile a goal into a certified capability, and invoke published capabilities in simulation.
---

# Capability compiler

Four tools, in this order. All run at the simulation tier in MuJoCo; the proof class of every result is `simulation`.

1. **Discover** with `capability_discover` when you do not know what the panel's elements do, or the functional model at `outputs/capability-model/functional-model.json` is missing. It acts on every candidate element and records which observable channels (lamps) react. Re-run it only when the workcell changed; compiling reuses the saved model.
2. **Compile** with `capability_compile` when a goal is not yet published. Give a dotted id (`panel.lamp_b.turn_on`), a title, a description, and the goal: `observable_equals` (the channel ends at `value`) or `observable_pulse` (the channel becomes true at some point). The compiler tries the cheapest backend first, freezes held-out seeds before any trial, and publishes only when the Wilson lower bound on held-out success reaches the threshold. A `failed` result is information: read the reason on every rung. A momentary lamp cannot be held on, so `observable_equals ... true` on it fails everywhere by design. The certification bar (held-out seeds, threshold) is fixed by the tool, and the registry refuses a weaker bar than an already published version's; do not try to get a pass another way.
3. **List** with `capability_list` before invoking, or to check whether a goal is already published. If it is, invoke it rather than compiling again.
4. **Invoke** with `capability_invoke` using the tool name from the list (`panel_lamp_b_turn_on_v1`). It runs the certified program once through the permissioned gateway and returns the goal verdict, the lamps before and after, and a receipt path. Never pass a `tier` argument.

## What a result proves

A certificate proves the program met the goal on frozen simulated trials with perturbed starts and no disallowed contacts. It is simulation evidence, not physical success, and says nothing about a real panel or arm. The tools report held-out outcomes as counts only; they do not guide tuning.

## Physical execution

These tools never request the physical tier. The gateway refuses it with a pointer to the reviewed procedures. Physical motion stays with the existing Sim2Claw physical gateway and its operator procedures, which need current device and calibration identity, a fresh observation, and a reviewed packet. Nothing here grants camera, serial, servo or motion authority.

Command-line equivalents: `uv run --locked sim2claw capability {discover,compile,list,invoke,specs,demo}`. See `.kinex/CAPABILITIES.md`.
