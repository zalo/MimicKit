# Work Summary: SuperMimic, GPC, robust controllers and the web demo

This branch adds a model-based tracker (SuperMimic), a reusable motion prior built on it (GPC), tools to measure and improve how robustly the resulting controllers move, and browser exports of the results. This file summarizes what was built, what was measured, and what was learned. The usage of each part is documented in [README_SuperMimic.md](README_SuperMimic.md) and [README_GPC.md](README_GPC.md).

All numbers are from the humanoid on the 56 locomotion clips, trained in Isaac Gym on one GPU, unless noted. The trained checkpoints are not in the repository; the exported ONNX files in `web/` are.

## What was added

| Area | Files |
|---|---|
| SuperMimic agent (differentiable world model, optional FSQ bottleneck, Muon optimizer) | `mimickit/learning/supermimic_*.py`, `mp_optimizer.py` |
| GPC: tracker, autoregressive code prior, task adapters (DoRA/FiLM, PPO + KL) | `mimickit/learning/gpc_*.py`, `data/agents/gpc_*`, `data/envs/gpc_*`, `args/gpc_*` |
| Return-based reset sampling | `mimickit/envs/reset_sampler.py` ([README_DeepMimic.md](README_DeepMimic.md)) |
| Contact phase and state history observations, code hold | `deepmimic_env.py`, `task_steering_env.py` |
| Distillation of an adapter into one MLP with DAgger | `tools/gpc_distill.py` |
| Stumble metric and robustness report | `tools/stumble_*.py`, `tools/robustness_report.py`, `tools/gpc_rollout_util.py` |
| Pushes, knock-downs, fallen starts, get-up reward, action noise | `deepmimic_env.py`, `char_env.py` |
| Randomized dynamics in Isaac Gym (motor gains, torque limits, friction) | `mimickit/engines/isaac_gym_engine.py`, `data/engines/isaac_gym_rand_engine.yaml` |
| Web export and demo modes | `tools/export_onnx_gpc.py`, `tools/export_onnx_smp.py`, `tools/gpc_init_states.py`, `web/smp.html` |

## Steering controller: from adapter to a robust MLP

1. **Adapter on the prior.** The steering adapter reaches the task return, but the return says little about how well it walks, so the stumble metric was added: it counts trunk lurches, sideways jolts, repeated steps of the same foot, and irregular step lengths, with thresholds calibrated on the tracker following the reference motions.
2. **State history.** One frame of state history (`char_obs_history: 1`), added to a trained tracker with the prior and adapter trained on top, kept the return and made the steering policy lose its left/right stepping pattern about 40% less often (two seeds). Longer history and the contact reward did not help.
3. **Distillation.** A 2x1024 MLP distilled from the adapter with DAgger reached a higher return than the adapter and stumbled less, and it runs on the CPU in the browser in a fraction of the time, since the adapter evaluates a transformer several times per step.
4. **Pushes and getting up.** Training all three stages with the two get-up clips, random pushes and fallen starts gave a controller that gets up from 100% of tidy fallen starts. Undisturbed return 218.6 for the MLP (215.1 for its adapter), 1.21 stumbles per minute, 0.15 falls per minute without pushes, 0.26 with 1 m/s pushes and 1.74 with 2 m/s pushes. The controller trained without disturbances never recovers from a fall.
5. **Sprawled starts and knock-downs.** Adding pose noise and tumbling to the fallen starts, and pushes strong enough to knock the character over, lowered the falls per minute from 1.74 to 0.79 at 2 m/s and from 4.86 to 2.32 at 3-4 m/s. Stumbles rose to 1.67 per minute.
6. **Randomized dynamics.** In the browser, about a quarter of the get-ups from the back stood up and then fell again, which Isaac Gym showed in only 0-2% of cases. Training the adapter with per-environment motor gains, torque limits and friction, plus action noise, fixed most of it:

| Model (web mode) | Sim, randomized physics: standing at end from back / front | Browser: back get-ups that fell again | Stumbles per minute |
|---|---|---|---|
| Pushes and get-up (`gpc_robust`) | 69% / 85% | 10 of 55 | 1.21 |
| + sprawled starts, knock-downs (`gpc_robust2`) | 70% / 79% | 12 of 40 | 1.67 |
| + randomized dynamics (`gpc_robust3`) | 95% / 98% | 2 of 39 | 2.65 |

The cost of the last step is more stumbling in undisturbed walking; the return is unchanged (221.6). A longer adapter run without the action noise is the first thing to try against that.

The configuration of the last chain is in `data/envs/gpc_{tracker,prior,steering}_robust_humanoid_env.yaml` and `data/engines/isaac_gym_rand_engine.yaml`. It also used the Muon tracker agent, `dagger_prob: 0.3` and `dagger_len: 10` for the prior, and `code_hold: 2` for the adapter. Only the adapter was trained with randomized dynamics.

## Spin kick

The pretrained single-clip SMP model (`data/models/smp_humanoid_spinkick_model.pt`) was trained further for 45 minutes with randomized dynamics, pushes of up to 0.5 m/s and action noise (`data/envs/smp_humanoid_robust_env.yaml`).

| Model (web mode) | Sim: mean episode length of 300, standard / randomized physics | Browser: falls in 100 s with no / 0.5 / 1 m/s pushes |
|---|---|---|
| Pretrained (`spinkick`) | 300 / 116 | 0 / 1 / 1 |
| Randomized dynamics (`spinkick_robust`) | 300 / 298 | 0 / 0 / 0 |

## What was learned about matching the browser to Isaac Gym

The browser demo runs PhysX compiled to WebAssembly, and a policy that is solid in Isaac Gym can still fail there. Most failures turned out to be mismatches in the page, not thin margins, and the fastest way to find them was to record a start state, the actions and the trajectory in Isaac Gym and replay them in the browser, comparing the observations at the first step and the step where the trajectories part.

- **Self-collision.** Isaac Gym simulates collisions between the links of the character. With them off, getting up from the back fails every time, in the browser and in Isaac Gym alike. The GPC modes enable them, which also requires the collision filter mask of the shapes to include the character's own group.
- **Torque limits.** Isaac Gym's position drives are not limited by the torque limits in the character file. The GPC modes disable them in the page.
- **World-frame observations.** The page ignored `global_obs`, which only the single-clip models use, so the spin kick saw wrong inputs as soon as it turned.
- **Start velocities.** Applying the articulation cache on reset discarded the start velocities that were set before it. They are now set again afterwards.
- **Start states.** The policies are trained from states along the reference motions and fall when started from a standing pose. Both export tools can bake start states into the model, and states that the policy visits itself work best for steering.
- **Reading PhysX from JavaScript.** The getters of the bindings return a shared temporary object, so components have to be copied before the next call.
- **What remains.** With all of this matched (masses, inertias, gains, action bounds, friction, contact offsets, solver type and iterations, time steps), open-loop replays still drift apart after about two seconds, and eleven variations of the solver settings did not close that. Randomized dynamics during training is what made the policies indifferent to it.

Other things that were checked and did not matter or did not help: restricting the adapter to its most likely codes during distillation gave a worse MLP; rated torque limits make the first robust model fall again after 58% of get-ups in Isaac Gym, but turning them on or off in the browser made no difference there.

## Web demo

Serve `web/` and open `smp.html?mode=<mode>`:

| Mode | Shows |
|---|---|
| `gpc`, `gpc_mlp` | steering adapter, and its distilled MLP |
| `gpc_robust`, `gpc_robust2`, `gpc_robust3` | the three robust steering MLPs above; P pushes, K knocks the character down, and it gets up |
| `spinkick`, `spinkick_robust` | the spin kick, pretrained and trained with randomized dynamics |
| `location`, `steering`, `dodgeball` | the SMP task policies |

## Open items

- The stumble rate of `gpc_robust3` (see above).
- Randomized dynamics was only applied to the adapter stage; the tracker and prior were trained in standard physics.
- Recovery from the back under repeated strong shoves improved less than the other cases.
- AMP steering baselines were trained for comparison; further AMP runs with the same additions (state history, Muon) are paused.
- The touch joystick of the steering modes is untested, and the spin kick modes have no push buttons in their panel.

## Live demos

The demos are deployed to GitHub Pages from this branch by `.github/workflows/deploy-pages.yml`, on top of the demo of the `ovphysx-engine` branch: https://zalo.github.io/MimicKit/demos.html

## Papers and posts that the work builds on

- **SuperMimic** (Liao et al., CoRL 2026, https://supermimic.github.io): the world-model tracker that everything else is trained on.
- **SuperGPC** (Dollhouse Robotics, https://www.dollhouserobots.com/posts/super-gpc): the tracker, prior and adapter structure, the FSQ bottleneck, and the KL-regularized adapters.
- **Finite Scalar Quantization** (Mentzer et al., 2023): the discrete codes between the reference motion and the decoder.
- **DoRA** (Liu et al., 2024) and **FiLM** (Perez et al., 2018): the task-conditioned low-rank adapters on the prior.
- **PPO** (Schulman et al., 2017): training the adapters.
- **DAgger** (Ross et al., 2011): distilling the adapter into an MLP, and keeping the prior on states that it visits itself.
- **Muon** (Jordan et al., https://kellerjordan.github.io/posts/muon/): the optimizer of the tracker.
- **Success-Guided Sampling** (https://sgs-rl.github.io): the frontier mode of the return-based reset sampler.
- **DeepMimic** (Peng et al., 2018): the environment, rewards, and reference state initialization.
- **Dynamics randomization** (Peng et al., 2018, "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization"): the technique that closed the gap between Isaac Gym and the browser.
- **SMP** (Mu et al., SIGGRAPH 2026): the spin kick model and its prior.
- **AMP** (Peng et al., 2021) and **ASE** (Peng et al., 2022): the baselines that the steering controller was compared with.
