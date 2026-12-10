# SuperMimic

"SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model"
(https://supermimic.github.io).

---

SuperMimic is a model-based method for training motion tracking controllers. Instead of estimating policy gradients from sampled simulator rollouts, it learns a differentiable world model of the character's dynamics, and trains the policy by backpropagating the return of short imagined rollouts through the model. Each training iteration consists of three phases:
1. The policy collects transitions from the simulator, which are stored in a replay buffer.
2. The world model is fit to short windows of transitions from the replay buffer.
3. The policy is updated by backpropagating through imagined rollouts in the world model, which are initialized from states in the replay buffer. A critic estimates the return beyond the end of the rollouts.

This implementation uses the same environments, observations, and rewards as [DeepMimic](README_DeepMimic.md), and it does not reproduce all of the components from the paper, such as domain randomization. The policy observes the target frames from the reference motion directly by default. A discrete bottleneck between the reference motion and the policy can be enabled with `fsq_latent_size`, which is used to build a reusable motion prior with [GPC](README_GPC.md).

To train a SuperMimic model, use the following command:
```
python mimickit/run.py --mode train --num_envs 4096 --engine_config data/engines/isaac_gym_engine.yaml --env_config data/envs/deepmimic_humanoid_env.yaml --agent_config data/agents/supermimic_humanoid_agent.yaml --visualize false --out_dir output/
```
To test a SuperMimic model, run the following command:
```
python mimickit/run.py --mode test --num_envs 4 --engine_config data/engines/isaac_gym_engine.yaml --env_config data/envs/deepmimic_humanoid_env.yaml --agent_config data/agents/supermimic_humanoid_agent.yaml --visualize true --model_file output/model.pt
```

Useful hyperparameters in [`data/agents/supermimic_humanoid_agent.yaml`](../data/agents/supermimic_humanoid_agent.yaml):
- `steps_per_iter`: number of simulator steps collected on each iteration.
- `replay_buffer_length`: number of steps from each environment that are stored in the replay buffer.
- `wm_window`: number of steps that the world model is rolled out for when fitting it to the recorded transitions.
- `wm_updates`: number of world model updates on each iteration.
- `imag_horizon`: number of steps in the imagined rollouts used to update the policy.
- `imag_batch_size`: number of imagined rollouts used for each policy update.
- `policy_ema_decay`: decay of a moving average of the policy's parameters, which is used for testing when it is larger than 0.
- `type: "Muon"` in `actor_optimizer` and `wm_optimizer`: updates the weight matrices of the hidden layers with [Muon](https://kellerjordan.github.io/posts/muon/), and the remaining parameters with Adam.

The world model only predicts the state of the character, so this method currently supports environments where the character moves on flat ground without interacting with other objects.

## Citation
```
@inproceedings{
	liao2026supermimic,
	title = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
	author = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
	booktitle = {Conference on Robot Learning (CoRL)},
	year = {2026}
}
```
