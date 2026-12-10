# DeepMimic

![DeepMimic](../images/DeepMimic_teaser.png)

"DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills"
(https://xbpeng.github.io/projects/DeepMimic/index.html).

---

To train a DeepMimic model, use the following command:
```
python mimickit/run.py --mode train --num_envs 4096 --engine_config data/engines/isaac_gym_engine.yaml --env_config data/envs/deepmimic_humanoid_env.yaml --agent_config data/agents/deepmimic_humanoid_ppo_agent.yaml --visualize false --out_dir output/
```
To test a DeepMimic model, run the following command:
```
python mimickit/run.py --mode test --num_envs 4 --engine_config data/engines/isaac_gym_engine.yaml --env_config data/envs/deepmimic_humanoid_env.yaml --agent_config data/agents/deepmimic_humanoid_ppo_agent.yaml --visualize true --model_file data/models/deepmimic_humanoid_spinkick_model.pt
```
The motion data used to train the controller can be specified through `motion_file` in [`data/envs/deepmimic_humanoid_env.yaml`](../data/envs/deepmimic_humanoid_env.yaml). The default configuration trains a controller to imitate a single motion clip. To train a more general controller that can imitate different motion clips, `motion_file` can be used to specify a dataset file, located in [`data/datasets/`](../data/datasets/), which will train a controller to imitate multiple motion clips.

## Return-Based Reset Sampling

When training on a dataset with multiple motion clips, episodes are by default initialized by selecting a clip according to its weight in the dataset file, and then sampling a time uniformly from the clip. Return-based reset sampling instead focuses the resets on the parts of the dataset where the controller is currently performing poorly. The motions are divided into bins of a fixed duration, and each bin tracks the normalized return of the episodes that started from it. This can be enabled by adding the following to the environment configuration file:
```
reset_sampler:
    type: "return"
    bin_duration: 1.0   # duration of each bin in seconds
    default_prob: 0.5   # probability of sampling from the default distribution
    hard_prob: 0.4      # probability of sampling in favor of bins with low returns
    temp: 25.0          # larger values focus more on the bins with the lowest returns
    ema_rate: 0.25      # update rate of the return estimate of each bin
    discount: 0.99      # discount factor used to calculate the returns
```
Setting `hard_mode: "frontier"` replaces the low-return distribution with one that favors bins whose returns are close to `frontier_target`, following [Success-Guided Sampling](https://sgs-rl.github.io/). This avoids spending samples on segments that the controller is not yet able to make progress on, such as corrupted clips.

The remaining probability (`1 - default_prob - hard_prob`) is assigned to the accumulated history of the low-return distribution, so that difficult segments continue to be practiced after they have been learned. All fields other than `type` are optional. The sampler is only used during training, test episodes are still initialized from the default distribution. The expected and minimum return across the bins are logged as `Reset_Bin_Return` and `Reset_Bin_Return_Min`. This sampling strategy follows [SuperMimic](https://arxiv.org/abs/2610.28480), and requires an environment with a tracking reward, so it is not available for AMP, ASE, ADD, or SMP.

## Citation
```
@article{
	2018-TOG-deepMimic,
	author = {Peng, Xue Bin and Abbeel, Pieter and Levine, Sergey and van de Panne, Michiel},
	title = {DeepMimic: Example-guided Deep Reinforcement Learning of Physics-based Character Skills},
	journal = {ACM Trans. Graph.},
	issue_date = {August 2018},
	volume = {37},
	number = {4},
	month = jul,
	year = {2018},
	issn = {0730-0301},
	pages = {143:1--143:14},
	articleno = {143},
	numpages = {14},
	url = {http://doi.acm.org/10.1145/3197517.3201311},
	doi = {10.1145/3197517.3201311},
	acmid = {3201311},
	publisher = {ACM},
	address = {New York, NY, USA},
	keywords = {motion control, physics-based character animation, reinforcement learning},
}
```
