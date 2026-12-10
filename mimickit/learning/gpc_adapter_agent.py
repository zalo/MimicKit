import numpy as np
import torch

import learning.base_agent as base_agent
import learning.gpc_model as gpc_model
import learning.mp_optimizer as mp_optimizer
import learning.ppo_agent as ppo_agent
import util.torch_util as torch_util

class GPCAdapterAgent(ppo_agent.PPOAgent):
    # Trains a policy for a task by adapting a frozen prior over the codes of a tracking policy.
    # The prior is augmented with low-rank adapters that are conditioned on the task observations.
    # Only the adapters and the critic are trained. The policy selects codes, which are then mapped
    # to actions by the frozen decoder of the tracking policy. The observations of the environment
    # must consist of the observations of the character's state, followed by the task observations.
    def __init__(self, config, env, device):
        super().__init__(config, env, device)
        return

    def _load_params(self, config):
        super()._load_params(config)
        self._kl_weight = config.get("kl_weight", 0.1)
        self._test_top_p = config.get("test_top_p", 1.0)
        # number of timesteps that each set of codes is held for. The policy only selects new codes
        # at the start of each interval, and only those timesteps are used to update the policy
        self._code_hold = config.get("code_hold", 1)
        self._hold_steps = torch.zeros([self.get_num_envs()], device=self._device, dtype=torch.long)
        self._held_tokens = None

        # the policy is not updated for the rest of an iteration, once the KL divergence between
        # the policy before and after the updates exceeds a threshold
        self._update_kl_max = config.get("update_kl_max", 0.03)
        # the advantages are centered, but not rescaled, so that the weight of the KL penalty
        # is independent of the scale of the advantages
        self._scale_adv = config.get("scale_adv", False)
        return

    def _build_model(self, config):
        prior_config = gpc_model.load_config(config["prior_agent_config"])
        tracker_config = gpc_model.load_config(prior_config["tracker_agent_config"])["model"]
        model_config = {**prior_config["model"], **config["model"]}

        obs_size = int(np.prod(self._env.get_obs_space().shape))
        task_obs_size = obs_size - self._env.get_char_obs_size()
        assert(task_obs_size > 0), "The environment must provide task observations"

        self._model = gpc_model.GPCModel(model_config, self._env, tracker_config, tar_obs_size=0,
                                         task_obs_size=task_obs_size)

        prior_state = torch.load(config["prior_model_file"], map_location="cpu")
        self._model.load_prior(prior_state)
        return

    def _build_optimizer(self, config):
        prior = self._model.get_prior()
        for param in prior.get_base_params():
            param.requires_grad_(False)

        actor_config = config["actor_optimizer"]
        actor_params = prior.get_adapter_params()
        self._actor_optimizer = mp_optimizer.MPOptimizer(actor_config, actor_params)

        critic_config = config["critic_optimizer"]
        critic_params = self._model.get_critic_params()
        self._critic_optimizer = mp_optimizer.MPOptimizer(critic_config, critic_params)
        return

    def _split_obs(self, obs):
        # the character observations are normalized with the statistics of the tracking policy,
        # and the task observations are normalized with the statistics of the current task
        char_obs_size = self._model.get_char_obs_size()
        norm_char_obs = self._model.normalize_obs(obs[..., :char_obs_size])
        norm_task_obs = self._obs_norm.normalize(obs)[..., char_obs_size:]
        return norm_char_obs, norm_task_obs

    def _decide_action(self, obs, info):
        norm_char_obs, norm_task_obs = self._split_obs(obs)
        prior = self._model.get_prior()

        if (self._mode == base_agent.AgentMode.TRAIN):
            # the codes are sampled from the full distribution, without truncation,
            # which is needed to calculate the likelihood ratios
            top_p = 1.0
        elif (self._mode == base_agent.AgentMode.TEST):
            top_p = self._test_top_p
        else:
            assert(False), "Unsupported agent mode: {}".format(self._mode)

        device_type = torch.device(self._device).type
        with torch.amp.autocast(device_type=device_type, enabled=self._use_mixed_precision, dtype=torch.bfloat16):
            tokens, a_logp, logits = prior.sample(norm_char_obs, task_obs=norm_task_obs, top_p=top_p,
                                                  return_logits=True)
            # divergence from the behaviors of the original prior, which is subtracted from the reward
            base_logits = prior.eval_logits_teacher(norm_char_obs, tokens)
            prior_kl = gpc_model.calc_token_kl(logits, base_logits)

        act_mask = torch.ones_like(a_logp)
        if (self._code_hold > 1):
            if (self._held_tokens is None):
                self._held_tokens = tokens.clone()
            new_codes = (self._hold_steps % self._code_hold) == 0
            tokens = torch.where(new_codes.unsqueeze(-1), tokens, self._held_tokens)
            self._held_tokens = tokens
            self._hold_steps += 1
            # the penalty is only applied when new codes are selected, and it is scaled by
            # the length of the interval, so that the penalty per timestep is unchanged
            act_mask = new_codes.type(a_logp.dtype)
            prior_kl = self._code_hold * act_mask * prior_kl

        norm_a = self._model.eval_decoder(norm_char_obs, tokens).mode
        a = self._a_norm.unnormalize(norm_a.detach())

        a_info = {
            "a_logp": a_logp.detach(),
            "rand_action_mask": act_mask,
            "tokens": tokens,
            "prior_kl": prior_kl.detach()
        }
        return a, a_info

    def _record_data_pre_step(self, obs, info, action, action_info):
        super()._record_data_pre_step(obs, info, action, action_info)
        self._exp_buffer.record("tokens", action_info["tokens"])
        self._curr_prior_kl = action_info["prior_kl"]
        return

    def _record_data_post_step(self, next_obs, r, done, next_info):
        # the returns that are logged do not include the penalty
        r = r - self._kl_weight * self._curr_prior_kl
        super()._record_data_post_step(next_obs, r, done, next_info)
        return

    def _reset_envs(self, env_ids=None):
        if (env_ids is None):
            self._hold_steps[:] = 0
        else:
            self._hold_steps[env_ids] = 0
        return super()._reset_envs(env_ids)

    def _build_train_data(self):
        info = super()._build_train_data()
        if (not self._scale_adv):
            adv = self._exp_buffer.get_data("adv")
            adv_std = torch.clamp_min(info["adv_std"], 1e-5)
            self._exp_buffer.set_data("adv", adv * adv_std)
        return info

    def _update_actor(self, batch_size, num_steps):
        info = dict()
        device_type = torch.device(self._device).type
        steps = 0

        for i in range(num_steps):
            batch = self._exp_buffer.sample(batch_size)

            with torch.amp.autocast(device_type=device_type, enabled=self._use_mixed_precision, dtype=torch.bfloat16):
                loss_info = self._compute_actor_loss(batch)
                loss = loss_info["actor_loss"]

            torch_util.add_torch_dict(loss_info, info)
            steps += 1

            if (loss_info["update_kl"].item() > self._update_kl_max):
                break

            self._actor_optimizer.step(loss)

        torch_util.scale_torch_dict(1.0 / steps, info)
        info["actor_steps"] = steps
        return info

    @torch.compile
    def _compute_actor_loss(self, batch):
        norm_char_obs, norm_task_obs = self._split_obs(batch["obs"])
        tokens = batch["tokens"]
        old_a_logp = batch["a_logp"]
        adv = batch["adv"]
        # timesteps where the codes were held from a previous timestep are not used for the update
        mask = batch["rand_action_mask"]
        mask = mask / torch.clamp_min(torch.sum(mask), 1.0)

        prior = self._model.get_prior()
        logits = prior.eval_logits_teacher(norm_char_obs, tokens, norm_task_obs)
        logp = torch.log_softmax(logits, dim=-1)
        a_logp = torch.sum(torch.gather(logp, -1, tokens.unsqueeze(-1)).squeeze(-1), dim=-1)

        with torch.no_grad():
            base_logits = prior.eval_logits_teacher(norm_char_obs, tokens)
            base_logp = torch.log_softmax(base_logits, dim=-1)

        a_ratio = torch.exp(a_logp - old_a_logp)
        actor_loss0 = adv * a_ratio
        actor_loss1 = adv * torch.clamp(a_ratio, 1.0 - self._ppo_clip_ratio, 1.0 + self._ppo_clip_ratio)
        actor_loss = -torch.sum(mask * torch.minimum(actor_loss0, actor_loss1))

        # penalizes deviations from the behaviors of the original prior
        kl = torch.sum(torch.exp(logp) * (logp - base_logp), dim=-1)
        kl = torch.sum(mask * torch.sum(kl, dim=-1))
        actor_loss += self._kl_weight * kl

        clip_frac = (torch.abs(a_ratio - 1.0) > self._ppo_clip_ratio).type(torch.float)
        clip_frac = torch.sum(mask * clip_frac)
        imp_ratio = torch.sum(mask * a_ratio)

        update_kl = torch.sum(mask * (old_a_logp - a_logp))

        info = {
            "actor_loss": actor_loss,
            "clip_frac": clip_frac.detach(),
            "imp_ratio": imp_ratio.detach(),
            "prior_kl": kl.detach(),
            "update_kl": update_kl.detach()
        }
        return info

