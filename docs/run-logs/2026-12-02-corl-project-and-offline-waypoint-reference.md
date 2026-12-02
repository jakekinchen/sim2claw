# CoRL project identification and SO-101 waypoint reference

## Project identity

The November 10 CoRL poster session lists #222, *Neuromorphic Control of a Flapping-Wing Robot on Resource-Constrained Hardware*. The four authors are Rim El Filali, Chenrui Feng, Chao Gao and Weibin Gu. Their Neuro-Embodied Adaptive Robotics (NEAR) Lab identifies the paper as accepted at CoRL. The updated paper calls its software **Espikify**, a PyTorch spiking-network converter for the ESP32. Its source at `c67539e2f2b943c8278e7c3b7bd52dbf73371025` carries the MIT license. This identifies a venue-matched lab and code release. Jake's description leaves open whether this was the demo he intended. [Program](https://www.corl.org/program/accepted-papers) · [NEAR Lab](https://near-the-future.github.io/) · [Paper and code link](https://arxiv.org/html/2605.19430v3) · [Pinned release tree](https://github.com/NEAR-the-future/Espikify/tree/c67539e2f2b943c8278e7c3b7bd52dbf73371025) · [License](https://raw.githubusercontent.com/NEAR-the-future/Espikify/c67539e2f2b943c8278e7c3b7bd52dbf73371025/LICENSE)

| Other name match | Presentation and source |
| --- | --- |
| Negative Energy as Reward (NEaR) | Vélez García et al. identify their cube-manipulation planner as an ICRA 2026 RL4IL poster. The tree at `205ed7a3367cc8d15e84c784a46829eaa58fa048` has no license file. [Authors' repository](https://github.com/cvg25/near/tree/205ed7a3367cc8d15e84c784a46829eaa58fa048) |
| Noise-conditioned Energy-based Annealed Rewards (NEAR) | Diwan et al. identify their humanoid imitation work as ICLR 2025. The tree at `de073951be008cae118faca31cd3e1abe33a5916` carries BSD-3-Clause and refers to additional asset licenses. [Paper](https://arxiv.org/abs/2501.14856) · [License](https://raw.githubusercontent.com/anishhdiwan/near/de073951be008cae118faca31cd3e1abe33a5916/LICENSE.txt) |

The official program's embedded tables contained 687 distinct paper links, 17 researcher demos and 39 distinct late-breaking paper links. A text search across the 32 linked workshop landing pages and 21 linked program or paper pages also yielded no named energy-model presentation. Unindexed slides, videos, exhibitor displays and separately hosted poster files could provide additional evidence. The original project request and searches of the Sim2Claw repository supplied no author or link. [Demos](https://www.corl.org/program/demos) · [Late-breaking results](https://www.corl.org/program/late-breaking-results) · [Workshops](https://www.corl.org/program/workshops)

## Reproduce the reference

On Kelly's Mac Studio, from the isolated worktree based on `a14ed59eec7475c34a58cb8b6d18eea3e3423cdf`, run

```sh
uv run --locked sim2claw offline-waypoint-reference \
  --training-dataset /Users/kelly/Developer/sim2claw/datasets/chess_pick_place_groot_v1
```

The argument is the existing local nominal simulation dataset. Its receipt SHA-256 is `f910646690147518f05a89e7157be39b745051d768cece5f0e485b8d11eea3be`. The loader verifies its manifest against the repository's pinned cohort. Each episode exposes 20 Hz timestamps, six ordered left-arm joint positions and six absolute joint targets in radians, and a destination-square center in simulation world coordinates (meters). It uses the historical `photo_aligned_chess_workcell_v1` registration. The canonical task hash is `473915817b3a8474f796df53e199df92031d17fad152599a1d43ccecd3f15683`.

The reference loads 24 whole training episodes (8,712 rows). For each of the four frozen evaluation resets it selects the same piece's demonstration with the nearest destination square and breaks ties by the lowest training seed. It supplies the entire precomputed training plan to each execution mode. Both modes use the same evaluator and ten 5 ms simulation steps per waypoint. Lookahead for interpolation comes only from the selected training plan. The four evaluation seeds, goals and reset offsets come from the task contract. Their expert trajectories and terminal states are unnecessary. As an input-boundary check, providing the actual held-out dataset to the CLI exited 1 at the receipt check.

| Evaluation seed | Goal | Source seed and goal | Final XY error, sample hold | Final XY error, same-phase linear |
| --- | --- | --- | ---: | ---: |
| 9301 | Rook a8 → c6 | 1301, rook a8 → b6 | 461.18 mm | 50.60 mm |
| 9302 | Rook a8 → c6 | 1301, rook a8 → b6 | 123.13 mm | 48.92 mm |
| 9311 | King e8 → e6 | 1311, king e8 → d6 | 35.35 mm | 46.01 mm |
| 9312 | King e8 → e6 | 1311, king e8 → d6 | 53.15 mm | 56.01 mm |

Both execution modes scored **0/4** on the full task. The XY placement tolerance was 15 mm. Sample hold passed the lift gate on two episodes, linear interpolation on four. These are open-loop reference measurements on the historical simulation. The candidate project's training, evaluation and integration remain pending identification. A link, author, or clip identifying the intended project reopens that work.

Two CLI runs produced identical JSON, SHA-256 `88c83f884852a36a1f35bcc336010eed5995047b272d0177af665424e7a39d1a`, with Python 3.12.12, MuJoCo 3.10.0, NumPy 2.2.6 and PyArrow 23.0.1 on arm64 CPU. The offline waypoint, GR00T chess and multisource tests returned 28 passes and two failures. Both failures reproduced separately at the base commit: the held-out expert missed a consequence gate and the sample-held training expert exceeded the IK residual tolerance (43.384 mm). The repository's campaign agent check and role packet require branch `main` and reported branch drift on the isolated research branch.
