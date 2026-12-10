import numpy as np
import torch

import learning.base_agent as base_agent
import learning.gpc_model as gpc_model
import learning.mp_optimizer as mp_optimizer
import util.torch_util as torch_util

class GPCPriorAgent(base_agent.BaseAgent):
    # Trains a generative prior over the codes of a frozen tracking policy. The data is collected
    # by using the tracking policy to imitate the reference motions. The prior is then trained to
    # predict the codes that the tracking policy selects, given only the state of the character.
    # During testing, the codes are sampled from the prior instead of the tracking policy's encoder,
    # which produces motions without following a reference motion.
    def __init__(self, config, env, device):
        super().__init__(config, env, device)
        return

    def _load_params(self, config):
        super()._load_params(config)
        self._batch_size = config["batch_size"]
        self._label_smoothing = config.get("label_smoothing", 0.01)
        self._top_p = config.get("top_p", 0.9)
        self._temperature = config.get("temperature", 1.0)

        # fraction of the training timesteps where the character is controlled by codes that are sampled
        # from the prior, instead of the tracking policy's codes, and the mean duration of each of these
        # intervals. The prior is still trained to predict the tracking policy's codes, so it also learns
        # from the states that it visits when it drifts away from the reference motions
        self._dagger_prob = config.get("dagger_prob", 0.0)
        self._dagger_len = config.get("dagger_len", 10)
        # number of timesteps that each set of codes is held for during testing
        self._code_hold = config.get("code_hold", 1)
        # use the tracking policy's codes during testing, instead of sampling codes from the prior
        self._test_tracker = config.get("test_tracker", False)

        num_envs = self.get_num_envs()
        self._prior_ctrl = torch.zeros([num_envs], device=self._device, dtype=torch.bool)
        self._hold_steps = torch.zeros([num_envs], device=self._device, dtype=torch.long)
        self._held_tokens = None
        return

    def _build_model(self, config):
        model_config = config["model"]
        tracker_config = gpc_model.load_config(config["tracker_agent_config"])["model"]

        obs_size = int(np.prod(self._env.get_obs_space().shape))
        tar_obs_size = obs_size - self._env.get_char_obs_size()
        assert(tar_obs_size > 0), "The environment must provide observations of the reference motion"

        self._model = gpc_model.GPCModel(model_config, self._env, tracker_config, tar_obs_size=tar_obs_size)

        tracker_state = torch.load(config["tracker_model_file"], map_location="cpu")
        self._model.load_tracker(tracker_state)
        return

    def _build_optimizer(self, config):
        opt_config = config["optimizer"]
        params = self._model.get_prior().get_base_params()
        self._optimizer = mp_optimizer.MPOptimizer(opt_config, params)
        return

    def _sync_optimizer(self):
        self._optimizer.sync()
        return

    def _get_exp_buffer_length(self):
        return self._steps_per_iter

    def _init_iter(self):
        super()._init_iter()
        self._exp_buffer.reset()
        return

    def _need_normalizer_update(self):
        # the observations are normalized with the statistics of the tracking policy
        return False

    def _decide_action(self, obs, info):
        norm_obs = self._model.normalize_obs(obs)
        norm_char_obs = norm_obs[..., :self._model.get_char_obs_size()]

        prior = self._model.get_prior()
        if (self._mode == base_agent.AgentMode.TRAIN):
            tokens = self._model.eval_tracker_tokens(norm_obs)
            exec_tokens = tokens
            if (self._dagger_prob > 0.0):
                prior_tokens, _ = prior.sample(norm_char_obs, top_p=self._top_p, temperature=self._temperature)
                exec_tokens = torch.where(self._prior_ctrl.unsqueeze(-1), prior_tokens, tokens)
                self._update_prior_ctrl()
        elif (self._mode == base_agent.AgentMode.TEST):
            if (self._test_tracker):
                tokens = self._model.eval_tracker_tokens(norm_obs)
            else:
                tokens, _ = prior.sample(norm_char_obs, top_p=self._top_p, temperature=self._temperature)

            if (self._code_hold > 1):
                if (self._held_tokens is None):
                    self._held_tokens = tokens.clone()
                new_codes = (self._hold_steps % self._code_hold) == 0
                tokens = torch.where(new_codes.unsqueeze(-1), tokens, self._held_tokens)
                self._held_tokens = tokens
                self._hold_steps += 1
            exec_tokens = tokens
        else:
            assert(False), "Unsupported agent mode: {}".format(self._mode)

        norm_a = self._model.eval_decoder(norm_char_obs, exec_tokens).mode
        a = self._a_norm.unnormalize(norm_a.detach())

        a_info = {
            "norm_char_obs": norm_char_obs,
            "tokens": tokens
        }
        return a, a_info

    def _update_prior_ctrl(self):
        # each environment switches between the tracking policy's codes and the prior's codes
        p_off = 1.0 / self._dagger_len
        p_on = self._dagger_prob * p_off / (1.0 - self._dagger_prob)
        rand = torch.rand(self._prior_ctrl.shape, device=self._device)
        self._prior_ctrl = torch.where(self._prior_ctrl, rand >= p_off, rand < p_on)
        return

    def _record_data_pre_step(self, obs, info, action, action_info):
        self._exp_buffer.record("obs", action_info["norm_char_obs"])
        self._exp_buffer.record("tokens", action_info["tokens"])
        return

    def _record_data_post_step(self, next_obs, r, done, next_info):
        return

    def _reset_envs(self, env_ids=None):
        if (env_ids is None):
            env_ids = slice(None)
        self._hold_steps[env_ids] = 0
        # every episode starts with the tracking policy's codes
        self._prior_ctrl[env_ids] = False
        return super()._reset_envs(env_ids if isinstance(env_ids, torch.Tensor) else None)

    def _update_model(self):
        self.train()

        num_samples = self._exp_buffer.get_sample_count()
        num_steps = int(np.ceil(float(num_samples) / self._batch_size))
        info = dict()
        device_type = torch.device(self._device).type

        for i in range(num_steps):
            batch = self._exp_buffer.sample(self._batch_size)
            with torch.amp.autocast(device_type=device_type, enabled=self._use_mixed_precision, dtype=torch.bfloat16):
                loss_info = self._compute_loss(batch)
            self._optimizer.step(loss_info["loss"])
            torch_util.add_torch_dict(loss_info, info)

        torch_util.scale_torch_dict(1.0 / num_steps, info)
        return info

    @torch.compile
    def _compute_loss(self, batch):
        obs = batch["obs"]
        tokens = batch["tokens"]

        prior = self._model.get_prior()
        logits = prior.eval_logits_teacher(obs, tokens)
        logits_flat = logits.reshape([-1, logits.shape[-1]])
        tokens_flat = tokens.reshape([-1])

        loss = torch.nn.functional.cross_entropy(logits_flat, tokens_flat, label_smoothing=self._label_smoothing)
        nll = torch.nn.functional.cross_entropy(logits_flat.detach(), tokens_flat)
        acc = torch.mean((torch.argmax(logits_flat, dim=-1) == tokens_flat).type(torch.float))

        info = {
            "loss": loss,
            "token_nll": nll.detach(),
            "token_acc": acc.detach()
        }
        return info
