import copy
import numpy as np
import torch

import envs.base_env as base_env
import learning.base_agent as base_agent
import learning.mp_optimizer as mp_optimizer
import learning.normalizer as normalizer
import learning.supermimic_model as supermimic_model
import util.mp_util as mp_util
import util.torch_util as torch_util

# number of dimensions used to represent the root in the character state,
# [root pos (3), root rot (4), root vel (3), root ang vel (3)]
ROOT_STATE_SIZE = 13

# number of dimensions used to represent a change in the root state,
# [root pos (3), root rot (3), root vel (3), root ang vel (3)]
ROOT_DELTA_SIZE = 12

class SequenceBuffer():
    # FIFO buffer that records the transitions from each environment in the order
    # that they were collected, which allows for sampling contiguous windows of transitions

    def __init__(self, buffer_length, batch_size, device):
        self._buffer_length = buffer_length
        self._batch_size = batch_size
        self._device = device

        self._head = 0
        self._count = 0
        self._total_samples = 0
        self._buffers = dict()
        return

    def get_count(self):
        return self._count

    def get_total_samples(self):
        return self._total_samples

    def clear(self):
        self._head = 0
        self._count = 0
        self._total_samples = 0
        return

    def push(self, data_dict):
        for key, data in data_dict.items():
            assert(data.shape[0] == self._batch_size)
            if (key not in self._buffers):
                buffer_shape = [self._buffer_length, self._batch_size] + list(data.shape[1:])
                self._buffers[key] = torch.zeros(buffer_shape, dtype=data.dtype, device=self._device)
            self._buffers[key][self._head] = data

        self._head = (self._head + 1) % self._buffer_length
        self._count = min(self._count + 1, self._buffer_length)
        self._total_samples += self._batch_size
        return

    def sample(self, n, window):
        # samples n windows of consecutive transitions, with shape [n, window, ...]
        assert(self._count >= window)

        beg = torch.randint(0, self._count - window + 1, [n, 1], device=self._device)
        offset = torch.arange(window, device=self._device).unsqueeze(0)
        oldest = (self._head - self._count) % self._buffer_length
        time_idx = (oldest + beg + offset) % self._buffer_length
        env_idx = torch.randint(0, self._batch_size, [n, 1], device=self._device)

        output = {key: buf[time_idx, env_idx] for key, buf in self._buffers.items()}
        return output


class SuperMimicAgent(base_agent.BaseAgent):
    # Model-based agent that trains a tracking policy by backpropagating through a learned
    # differentiable world model, based on
    # "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model".
    # Each iteration alternates between three phases:
    #   1. the policy collects transitions from the simulator into a replay buffer,
    #   2. the world model is fit to short windows of transitions from the replay buffer,
    #   3. the policy is improved by backpropagating the return of imagined rollouts through
    #      the world model, where the rollouts are initialized from states in the replay buffer.

    def __init__(self, config, env, device):
        super().__init__(config, env, device)
        return

    def _load_params(self, config):
        super()._load_params(config)

        self._replay_buffer_length = config["replay_buffer_length"]
        self._warmup_steps = config.get("warmup_steps", 64)

        self._wm_window = config["wm_window"]
        # weight of the new velocities when the world model integrates the poses, 0 uses the current velocities
        self._wm_vel_blend = config.get("wm_vel_blend", 0.0)
        self._wm_batch_size = config["wm_batch_size"]
        self._wm_updates = config["wm_updates"]
        self._term_loss_weight = config.get("term_loss_weight", 1.0)

        self._imag_horizon = config["imag_horizon"]
        self._imag_batch_size = config["imag_batch_size"]
        self._policy_updates = config.get("policy_updates", 1)

        self._critic_epochs = config["critic_epochs"]
        self._critic_minibatches = config["critic_minibatches"]

        self._td_lambda = config["td_lambda"]
        self._action_bound_weight = config["action_bound_weight"]

        # decay of the moving average of the policy's parameters, which is used for testing
        self._policy_ema_decay = config.get("policy_ema_decay", 0.0)

        assert(self._replay_buffer_length >= self._wm_window)
        assert(self._warmup_steps >= self._wm_window)
        return

    def _build_normalizers(self):
        super()._build_normalizers()

        dof_size = self._get_dof_size()
        feat_size = calc_dyn_feature_size(dof_size)
        delta_size = calc_delta_size(dof_size)

        self._dyn_feat_norm = normalizer.Normalizer([feat_size], clip=10.0, device=self._device)
        self._dyn_delta_norm = normalizer.Normalizer([delta_size], device=self._device)
        return

    def _build_model(self, config):
        model_config = config["model"]
        dof_size = self._get_dof_size()
        dyn_in_size = calc_dyn_feature_size(dof_size) + self.get_action_size()
        dyn_out_size = calc_delta_size(dof_size)
        self._model = supermimic_model.SuperMimicModel(model_config, self._env,
                                                       dyn_in_size=dyn_in_size,
                                                       dyn_out_size=dyn_out_size)

        if (self._policy_ema_decay > 0.0):
            self._ema_actor = copy.deepcopy(self._model.get_actor_module())
            self._ema_actor.requires_grad_(False)
        return

    def test_model(self, num_episodes):
        # the moving average of the policy's parameters is used for testing
        self._swap_ema_actor()
        test_info = super().test_model(num_episodes)
        self._swap_ema_actor()
        return test_info

    def _swap_ema_actor(self):
        if (self._policy_ema_decay > 0.0):
            with torch.no_grad():
                actor = self._model.get_actor_module()
                for p, p_ema in zip(actor.parameters(), self._ema_actor.parameters()):
                    tmp = p.detach().clone()
                    p.copy_(p_ema)
                    p_ema.copy_(tmp)
        return

    def _update_ema_actor(self):
        if (self._policy_ema_decay > 0.0):
            with torch.no_grad():
                actor = self._model.get_actor_module()
                for p, p_ema in zip(actor.parameters(), self._ema_actor.parameters()):
                    p_ema.lerp_(p, 1.0 - self._policy_ema_decay)
        return

    def _build_optimizer(self, config):
        actor_config = config["actor_optimizer"]
        actor_params = list(self._model.get_actor_params())
        actor_params = [p for p in actor_params if p.requires_grad]
        self._actor_optimizer = mp_optimizer.MPOptimizer(actor_config, actor_params, 
                                                         self._model.get_actor_hidden_params())

        critic_config = config["critic_optimizer"]
        critic_params = list(self._model.get_critic_params())
        critic_params = [p for p in critic_params if p.requires_grad]
        self._critic_optimizer = mp_optimizer.MPOptimizer(critic_config, critic_params)

        wm_config = config["wm_optimizer"]
        wm_params = list(self._model.get_wm_params())
        wm_params = [p for p in wm_params if p.requires_grad]
        self._wm_optimizer = mp_optimizer.MPOptimizer(wm_config, wm_params,
                                                      self._model.get_wm_hidden_params())

        # parameters that are held fixed while the policy is updated
        self._policy_fixed_params = critic_params + wm_params
        return

    def _sync_optimizer(self):
        self._actor_optimizer.sync()
        self._critic_optimizer.sync()
        self._wm_optimizer.sync()
        return

    def _build_exp_buffer(self, config):
        super()._build_exp_buffer(config)

        num_envs = self.get_num_envs()
        self._replay_buffer = SequenceBuffer(buffer_length=self._replay_buffer_length,
                                             batch_size=num_envs, device=self._device)
        self._timestep = self._env.get_timestep()

        # auxiliary observations of the character's recent past, which are carried through the imagined rollouts
        self._hist_steps = self._env.get_char_obs_history()
        self._base_char_obs_size = self._env.get_base_char_obs_size()
        self._contact_phase_size = self._env.get_contact_phase().shape[-1]
        self._reward_contact_w = self._env.get_reward_contact_w()

        # the termination model does not observe the auxiliary observations
        obs_size = self._env.get_obs_space().shape[-1]
        char_obs_size = self._env.get_char_obs_size()
        self._term_obs_mask = torch.ones([obs_size], device=self._device, dtype=torch.float)
        self._term_obs_mask[self._base_char_obs_size:char_obs_size] = 0.0
        return

    def _get_exp_buffer_length(self):
        return 1

    def _get_dof_size(self):
        dof_pos = self._env.get_char_state()[4]
        return dof_pos.shape[-1]

    def _init_train(self):
        super()._init_train()
        self._replay_buffer.clear()
        return

    def _update_sample_count(self):
        sample_count = self._replay_buffer.get_total_samples()
        sample_count = mp_util.reduce_sum(sample_count)
        return sample_count

    def _decide_action(self, obs, info):
        norm_obs = self._obs_norm.normalize(obs)
        norm_action_dist = self._model.eval_actor(norm_obs)

        if (self._mode == base_agent.AgentMode.TRAIN):
            # the action noise widens the range of actions that the world model is fit to
            norm_a = norm_action_dist.sample()
        elif (self._mode == base_agent.AgentMode.TEST):
            norm_a = norm_action_dist.mode
        else:
            assert(False), "Unsupported agent mode: {}".format(self._mode)

        norm_a = norm_a.detach()
        a = self._a_norm.unnormalize(norm_a)

        a_info = {
            "norm_a": norm_a
        }
        return a, a_info

    def _record_data_pre_step(self, obs, info, action, action_info):
        if (self._need_normalizer_update()):
            self._obs_norm.record(obs)

        motion_ids, motion_times = self._env.get_motion_state()
        self._curr_trans = {
            "state": pack_state(*self._env.get_char_state()),
            # the env clips the actions to the bounds of the action space
            "action": torch.clamp(action_info["norm_a"], -1.0, 1.0),
            "motion_ids": motion_ids.clone(),
            "motion_times": motion_times.clone(),
            # first transition after a reset
            "first": self._env.get_env_time() == 0.0
        }
        if (self._contact_phase_size > 0):
            self._curr_trans["contact_phase"] = self._env.get_contact_phase().clone()
        return

    def _record_data_post_step(self, next_obs, r, done, next_info):
        trans = self._curr_trans
        trans["next_state"] = pack_state(*self._env.get_char_state())
        trans["fail"] = (done == base_env.DoneFlags.FAIL.value)
        # the character's state was changed by a disturbance at the end of this timestep
        trans["pushed"] = self._env.get_pushed().clone()
        self._replay_buffer.push(trans)

        if (self._need_normalizer_update()):
            feat = calc_dyn_features(trans["state"])
            delta = calc_state_delta(trans["state"], trans["next_state"], self._timestep, self._wm_vel_blend)
            self._dyn_feat_norm.record(feat)
            self._dyn_delta_norm.record(delta)
        return

    def _update_normalizers(self):
        super()._update_normalizers()
        self._dyn_feat_norm.update()
        self._dyn_delta_norm.update()
        return

    def _update_model(self):
        self.train()
        info = dict()

        if (self._replay_buffer.get_count() >= self._warmup_steps):
            wm_info = dict()
            for i in range(self._wm_updates):
                curr_info = self._update_world_model()
                torch_util.add_torch_dict(curr_info, wm_info)
            torch_util.scale_torch_dict(1.0 / self._wm_updates, wm_info)

            policy_info = dict()
            for i in range(self._policy_updates):
                curr_info = self._update_policy()
                self._update_ema_actor()
                torch_util.add_torch_dict(curr_info, policy_info)
            torch_util.scale_torch_dict(1.0 / self._policy_updates, policy_info)

            info = {**wm_info, **policy_info}
        else:
            # the logger expects the same entries on every iteration
            info = {key: 0.0 for key in self._get_train_info_keys()}

        return info

    def _get_train_info_keys(self):
        keys = ["wm_loss", "dyn_loss", "term_loss", "term_acc", "fail_rate",
                "actor_loss", "action_bound_loss", "imag_reward", "imag_survive",
                "critic_loss", "imag_val"]
        return keys

    def _update_world_model(self):
        batch = self._replay_buffer.sample(self._wm_batch_size, self._wm_window)
        loss_info = self._compute_wm_loss(batch)
        self._wm_optimizer.step(loss_info["wm_loss"])
        return loss_info

    @torch.compile
    def _compute_wm_loss(self, batch):
        window = self._wm_window
        actions = batch["action"]
        next_states = batch["next_state"]

        # a transition is only valid if the window has not been interrupted by a reset
        resets = batch["first"][:, 1:].type(torch.long)
        valid = torch.cumsum(resets, dim=-1) == 0
        valid = torch.cat([torch.ones_like(valid[:, 0:1]), valid], dim=-1)
        # or by a disturbance, which the model is not able to predict
        pushed = batch["pushed"].type(torch.long)
        valid = torch.logical_and(valid, torch.cumsum(pushed, dim=-1) == 0)
        valid = valid.type(torch.float)
        num_valid = torch.clamp_min(torch.sum(valid), 1.0)

        # roll out the model autoregressively from the first state using the recorded actions,
        # so that the model learns to correct its own prediction errors
        delta_std = self._dyn_delta_norm.get_std()
        state = batch["state"][:, 0]
        dyn_loss = 0.0
        for j in range(window):
            state = self._step_dyn(state, actions[:, j])
            err = calc_state_diff(state, next_states[:, j]) / delta_std
            step_loss = torch.mean(torch.square(err), dim=-1)
            dyn_loss = dyn_loss + torch.sum(valid[:, j] * step_loss)
        dyn_loss = dyn_loss / num_valid

        # the termination model is fit to the recorded states
        with torch.no_grad():
            flat_next_states = next_states.flatten(0, 1)
            motion_ids = batch["motion_ids"].flatten()
            motion_times = batch["motion_times"].flatten() + self._timestep
            next_obs, term_feat = self._calc_state_obs(flat_next_states, motion_ids, motion_times)
            norm_next_obs = self._obs_norm.normalize(next_obs)
            fail = batch["fail"].flatten().type(torch.float)
            flat_valid = valid.flatten()

        term_logit = self._model.eval_term(self._term_obs_mask * norm_next_obs, term_feat).squeeze(-1)
        term_loss = torch.nn.functional.binary_cross_entropy_with_logits(term_logit, fail, reduction="none")
        term_loss = torch.sum(flat_valid * term_loss) / num_valid

        loss = dyn_loss + self._term_loss_weight * term_loss

        fail_pred = (term_logit > 0.0).type(torch.float)
        term_acc = torch.sum(flat_valid * (fail_pred == fail).type(torch.float)) / num_valid

        info = {
            "wm_loss": loss,
            "dyn_loss": dyn_loss.detach(),
            "term_loss": term_loss.detach(),
            "term_acc": term_acc.detach(),
            "fail_rate": (torch.sum(flat_valid * fail) / num_valid).detach()
        }
        return info

    def _step_dyn(self, state, norm_action):
        feat = calc_dyn_features(state)
        norm_feat = self._dyn_feat_norm.normalize(feat)
        dyn_in = torch.cat([norm_feat, norm_action], dim=-1)

        norm_delta = self._model.eval_dyn(dyn_in)
        delta = self._dyn_delta_norm.unnormalize(norm_delta)
        next_state = integrate_state(state, delta, self._timestep, self._wm_vel_blend)
        return next_state

    def _calc_state_obs(self, state, motion_ids, motion_times):
        # computes the observations for states at arbitrary times in the reference motions
        tar_steps = self._env.get_tar_obs_steps()
        num_tar_steps = tar_steps.shape[0]
        n = motion_ids.shape[0]

        ref_data = self._env.calc_ref_data(motion_ids, motion_times)

        tar_times = motion_times.unsqueeze(-1) + self._timestep * tar_steps
        tar_ids = torch.broadcast_to(motion_ids.unsqueeze(-1), tar_times.shape)
        tar_data = self._env.calc_ref_data(tar_ids.flatten(), tar_times.flatten())
        tar_data = {k: v.reshape((n, num_tar_steps) + v.shape[1:]) if v.numel() > 0 else v
                    for k, v in tar_data.items()}

        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(state)
        joint_rot, body_pos, key_pos = self._env.calc_state_body_data(root_pos, root_rot, dof_pos)
        obs = self._env.calc_state_obs(root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel,
                                       key_pos, ref_data["phase"], tar_data)
        term_feat = self._env.calc_state_term_features(root_rot, body_pos, ref_data)
        return obs, term_feat

    def _calc_imag_ref_data(self, motion_ids, motion_times):
        # precompute the reference motion for every step of the imagined rollouts,
        # the output tensors have the shape [horizon + 1 + max_tar_step, batch, ...]
        tar_steps = self._env.get_tar_obs_steps()
        num_steps = self._imag_horizon + 1 + int(torch.max(tar_steps).item())
        n = motion_ids.shape[0]

        steps = torch.arange(num_steps, device=self._device, dtype=torch.float)
        times = motion_times.unsqueeze(0) + self._timestep * steps.unsqueeze(-1)
        ids = torch.broadcast_to(motion_ids.unsqueeze(0), times.shape)

        ref_data = self._env.calc_ref_data(ids.flatten(), times.flatten())
        ref_data = {k: v.reshape((num_steps, n) + v.shape[1:]) if v.numel() > 0 else v
                    for k, v in ref_data.items()}

        if (self._reward_contact_w > 0.0):
            foot_pos = self._env.calc_foot_pos(ref_data["body_pos"])
            prev_foot_pos = torch.cat([2.0 * foot_pos[0:1] - foot_pos[1:2], foot_pos[:-1]], dim=0)
            ref_data["foot_contact"] = self._env.calc_ref_foot_contact(foot_pos, prev_foot_pos)
        return ref_data

    def _slice_imag_ref_data(self, ref_data, t):
        # reference data for the current step and the target steps at step t of the imagined rollouts
        tar_steps = self._env.get_tar_obs_steps()
        curr_ref = {k: v[t] if v.numel() > 0 else v for k, v in ref_data.items()}
        tar_data = {k: v[t + tar_steps].transpose(0, 1) if v.numel() > 0 else v for k, v in ref_data.items()}
        return curr_ref, tar_data

    def _calc_imag_obs_reward(self, state, curr_ref, tar_data, aux, init):
        # aux: (character observations, history of character observations, contact phase, foot positions),
        # which are from the previous step, or if init is set, the history and contact phase of the current step
        prev_char_obs, hist, contact_phase, prev_foot_pos = aux

        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(state)
        joint_rot, body_pos, key_pos = self._env.calc_state_body_data(root_pos, root_rot, dof_pos)
        foot_pos = self._env.calc_foot_pos(body_pos)

        if (not init):
            # gradients are not propagated through the auxiliary observations
            if (self._hist_steps > 0):
                hist = torch.cat([prev_char_obs.detach().unsqueeze(-2), hist[:, :-1]], dim=-2)
            if (self._contact_phase_size > 0):
                contact_phase = self._env.calc_next_contact_phase(contact_phase, foot_pos.detach())

        aux_obs = torch.cat([hist.flatten(start_dim=-2), contact_phase], dim=-1)
        obs = self._env.calc_state_obs(root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, 
                                       key_pos, curr_ref["phase"], tar_data, aux_obs)
        r = self._env.calc_state_reward(root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel,
                                        key_pos, curr_ref)
        if (self._reward_contact_w > 0.0 and not init):
            r = r + self._env.calc_state_contact_reward(foot_pos, prev_foot_pos, curr_ref["foot_contact"])

        term_feat = self._env.calc_state_term_features(root_rot, body_pos, curr_ref)
        aux = (obs[..., :self._base_char_obs_size], hist, contact_phase, foot_pos)
        return obs, r, term_feat, aux

    def _calc_imag_init_aux(self, batch):
        # reconstructs the history of character observations for the last states in the windows,
        # steps from before a reset are replaced by the first step of the episode
        n = batch["state"].shape[0]
        num_steps = self._hist_steps

        if (num_steps > 0):
            past_states = batch["state"][:, :-1].flatten(0, 1)
            root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(past_states)
            joint_rot, body_pos, key_pos = self._env.calc_state_body_data(root_pos, root_rot, dof_pos)
            past_obs = self._env.calc_state_char_obs(root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, key_pos)
            past_obs = past_obs.reshape(n, num_steps, -1)

            state = batch["state"][:, -1]
            root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(state)
            joint_rot, body_pos, key_pos = self._env.calc_state_body_data(root_pos, root_rot, dof_pos)
            curr_obs = self._env.calc_state_char_obs(root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, key_pos)

            first = batch["first"]
            stop = torch.zeros_like(first[:, 0])
            hist = []
            for j in reversed(range(num_steps)):
                stop = torch.logical_or(stop, first[:, j + 1])
                curr_obs = torch.where(stop.unsqueeze(-1), curr_obs, past_obs[:, j])
                hist.append(curr_obs)
            hist = torch.stack(hist, dim=1)
        else:
            hist = torch.zeros([n, 0, self._base_char_obs_size], device=self._device)

        if (self._contact_phase_size > 0):
            contact_phase = batch["contact_phase"][:, -1]
        else:
            contact_phase = torch.zeros([n, 0], device=self._device)

        empty = torch.zeros([0], device=self._device)
        aux = (empty, hist, contact_phase, empty)
        return aux

    @torch.compile
    def _imag_step(self, state, norm_obs, aux, curr_ref, tar_data):
        # advances the imagined rollouts by one step using the policy and world model,
        # curr_ref and tar_data are the reference data for the next step
        norm_a = self._model.eval_actor(norm_obs).mode
        action_bound_loss = calc_action_bound_loss(norm_a)
        norm_a = torch.clamp(norm_a, -1.0, 1.0)

        next_state = self._step_dyn(state, norm_a)
        next_obs, r, term_feat, next_aux = self._calc_imag_obs_reward(next_state, curr_ref, tar_data, aux, False)
        next_norm_obs = self._obs_norm.normalize(next_obs)

        term_logit = self._model.eval_term(self._term_obs_mask * next_norm_obs, term_feat).squeeze(-1)
        term_prob = torch.sigmoid(term_logit)
        # the end of a motion is treated as a termination, since no rewards are received afterwards
        term_prob = torch.where(curr_ref["motion_end"], torch.ones_like(term_prob), term_prob)

        return next_state, next_norm_obs, next_aux, r, term_prob, action_bound_loss

    def _update_policy(self):
        horizon = self._imag_horizon
        batch = self._replay_buffer.sample(self._imag_batch_size, self._hist_steps + 1)
        state = batch["state"][:, -1]
        motion_ids = batch["motion_ids"][:, -1]
        motion_times = batch["motion_times"][:, -1]

        with torch.no_grad():
            ref_data = self._calc_imag_ref_data(motion_ids, motion_times)
            curr_ref, tar_data = self._slice_imag_ref_data(ref_data, 0)
            aux = self._calc_imag_init_aux(batch)
            obs, _, _, aux = self._calc_imag_obs_reward(state, curr_ref, tar_data, aux, True)
            norm_obs = self._obs_norm.normalize(obs)

        # the world model and critic are held fixed while the policy is updated
        for p in self._policy_fixed_params:
            p.requires_grad_(False)

        norm_obs_buf = [norm_obs]
        reward_buf = []
        term_buf = []

        # survival weight of each rollout, which keeps the return differentiable through terminations
        survive = torch.ones_like(motion_times)
        discount = 1.0
        imag_return = 0.0
        action_bound_loss = 0.0

        for t in range(horizon):
            curr_ref, tar_data = self._slice_imag_ref_data(ref_data, t + 1)
            state, norm_obs, aux, r, term_prob, bound_loss = self._imag_step(state, norm_obs, aux, curr_ref, tar_data)

            action_bound_loss = action_bound_loss + torch.mean(survive.detach() * bound_loss)
            imag_return = imag_return + discount * survive * r
            survive = survive * (1.0 - term_prob)
            discount *= self._discount

            norm_obs_buf.append(norm_obs.detach())
            reward_buf.append(r.detach())
            term_buf.append(term_prob.detach())

        # the critic estimates the return beyond the horizon
        final_val = self._model.eval_critic(norm_obs).squeeze(-1)
        imag_return = imag_return + discount * survive * final_val

        actor_loss = -torch.mean(imag_return) / horizon
        action_bound_loss = action_bound_loss / horizon
        loss = actor_loss + self._action_bound_weight * action_bound_loss
        self._actor_optimizer.step(loss)

        for p in self._policy_fixed_params:
            p.requires_grad_(True)

        norm_obs_buf = torch.stack(norm_obs_buf, dim=0)
        reward_buf = torch.stack(reward_buf, dim=0)
        term_buf = torch.stack(term_buf, dim=0)
        critic_info = self._update_critic(norm_obs_buf, reward_buf, term_buf)

        info = {
            "actor_loss": actor_loss.detach(),
            "action_bound_loss": action_bound_loss.detach(),
            "imag_reward": torch.mean(reward_buf),
            "imag_survive": torch.mean(survive.detach()),
            **critic_info
        }
        return info

    def _update_critic(self, norm_obs, rewards, term_probs):
        # norm_obs: [horizon + 1, batch, obs_dim]
        # rewards and term_probs: [horizon, batch], for the transitions into steps 1, ..., horizon
        horizon = rewards.shape[0]

        with torch.no_grad():
            vals = torch_util.eval_minibatch(self._model.eval_critic, {"obs": norm_obs.flatten(0, 1)},
                                             norm_obs.shape[1])
            vals = vals.reshape(norm_obs.shape[0:2])

            # lambda returns computed backwards in time over the imagined transitions, the targets are
            # computed once and held fixed while the critic is updated
            tar_vals = torch.zeros_like(rewards)
            next_ret = vals[-1]
            for t in reversed(range(horizon)):
                next_val = (1.0 - self._td_lambda) * vals[t + 1] + self._td_lambda * next_ret
                next_ret = rewards[t] + self._discount * (1.0 - term_probs[t]) * next_val
                tar_vals[t] = next_ret

        flat_obs = norm_obs[:-1].flatten(0, 1)
        flat_tar_vals = tar_vals.flatten()
        num_samples = flat_tar_vals.shape[0]
        batch_size = int(np.ceil(num_samples / self._critic_minibatches))

        critic_loss = 0.0
        for e in range(self._critic_epochs):
            rand_idx = torch.randperm(num_samples, device=self._device)
            for b in range(self._critic_minibatches):
                idx = rand_idx[b * batch_size:(b + 1) * batch_size]
                pred = self._model.eval_critic(flat_obs[idx]).squeeze(-1)
                loss = torch.mean(torch.square(flat_tar_vals[idx] - pred))
                self._critic_optimizer.step(loss)
                critic_loss = critic_loss + loss.detach()

        critic_loss = critic_loss / (self._critic_epochs * self._critic_minibatches)

        info = {
            "critic_loss": critic_loss,
            "imag_val": torch.mean(vals)
        }
        return info


###=========================state functions=========================###
# The character state is represented by a flat tensor
#   [root pos (3), root rot (4), root vel (3), root ang vel (3), dof pos, dof vel]
# and a change in the state is represented by
#   [root pos (3), root rot (3), dof pos, root vel (3), root ang vel (3), dof vel]
# where the rotation is an exponential map, and the root quantities are expressed in the heading frame.

def calc_dyn_feature_size(dof_size):
    # [root height (1), root rot (6), root vel (3), root ang vel (3), dof pos, dof vel]
    return 13 + 2 * dof_size

def calc_delta_size(dof_size):
    return ROOT_DELTA_SIZE + 2 * dof_size

def pack_state(root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel):
    return torch.cat([root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel], dim=-1)

def unpack_state(state):
    dof_size = (state.shape[-1] - ROOT_STATE_SIZE) // 2
    root_pos = state[..., 0:3]
    root_rot = state[..., 3:7]
    root_vel = state[..., 7:10]
    root_ang_vel = state[..., 10:13]
    dof_pos = state[..., 13:13 + dof_size]
    dof_vel = state[..., 13 + dof_size:]
    return root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel

def exp_map_to_quat(exp_map):
    # differentiable for rotations that are close to 0
    angle = torch.sqrt(torch.sum(torch.square(exp_map), dim=-1, keepdim=True) + 1e-12)
    half_angle = 0.5 * angle
    q = torch.cat([exp_map * (torch.sin(half_angle) / angle), torch.cos(half_angle)], dim=-1)
    return q

def quat_to_exp_map(q):
    # differentiable for rotations that are close to 0
    q = torch_util.quat_pos(q)
    q_xyz = q[..., 0:3]
    length = torch.sqrt(torch.sum(torch.square(q_xyz), dim=-1, keepdim=True) + 1e-12)
    angle = 2.0 * torch.atan2(length, q[..., 3:4])
    exp_map = q_xyz * (angle / length)
    return exp_map

def calc_dyn_features(state):
    # features that are invariant to the horizontal position and heading of the character
    root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(state)
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)

    root_h = root_pos[..., 2:3]
    local_root_rot = torch_util.quat_mul(heading_inv_rot, root_rot)
    root_rot_feat = torch_util.quat_to_tan_norm(local_root_rot)
    local_root_vel = torch_util.quat_rotate(heading_inv_rot, root_vel)
    local_root_ang_vel = torch_util.quat_rotate(heading_inv_rot, root_ang_vel)

    feat = torch.cat([root_h, root_rot_feat, local_root_vel, local_root_ang_vel, dof_pos, dof_vel], dim=-1)
    return feat

def integrate_state(state, delta, dt, vel_blend=0.0):
    # the poses are integrated analytically using the current velocities,
    # and the model predicts the residual changes in the poses and velocities
    root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(state)
    dof_size = dof_pos.shape[-1]
    heading_rot = torch_util.calc_heading_quat(root_rot)

    d_root_pos = torch_util.quat_rotate(heading_rot, delta[..., 0:3])
    d_root_rot = torch_util.quat_rotate(heading_rot, delta[..., 3:6])
    d_dof_pos = delta[..., 6:6 + dof_size]
    d_root_vel = torch_util.quat_rotate(heading_rot, delta[..., 6 + dof_size:9 + dof_size])
    d_root_ang_vel = torch_util.quat_rotate(heading_rot, delta[..., 9 + dof_size:12 + dof_size])
    d_dof_vel = delta[..., 12 + dof_size:]

    new_root_vel = root_vel + d_root_vel
    new_root_ang_vel = root_ang_vel + d_root_ang_vel
    new_dof_vel = dof_vel + d_dof_vel

    # vel_blend is the weight of the new velocities in the velocities that are used to integrate the poses,
    # a simulator that updates the velocities before the positions over n substeps is approximated by (n + 1) / 2n
    int_root_vel = torch.lerp(root_vel, new_root_vel, vel_blend)
    int_root_ang_vel = torch.lerp(root_ang_vel, new_root_ang_vel, vel_blend)
    int_dof_vel = torch.lerp(dof_vel, new_dof_vel, vel_blend)

    new_root_pos = root_pos + dt * int_root_vel + d_root_pos
    root_drot = exp_map_to_quat(dt * int_root_ang_vel + d_root_rot)
    new_root_rot = torch_util.quat_unit(torch_util.quat_mul(root_drot, root_rot))
    new_dof_pos = dof_pos + dt * int_dof_vel + d_dof_pos

    new_state = pack_state(new_root_pos, new_root_rot, new_root_vel, new_root_ang_vel, new_dof_pos, new_dof_vel)
    return new_state

def calc_state_delta(state, next_state, dt, vel_blend=0.0):
    # inverse of integrate_state
    root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = unpack_state(state)
    next_root_pos, next_root_rot, next_root_vel, next_root_ang_vel, next_dof_pos, next_dof_vel = unpack_state(next_state)
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)

    int_root_vel = torch.lerp(root_vel, next_root_vel, vel_blend)
    int_root_ang_vel = torch.lerp(root_ang_vel, next_root_ang_vel, vel_blend)
    int_dof_vel = torch.lerp(dof_vel, next_dof_vel, vel_blend)

    d_root_pos = next_root_pos - root_pos - dt * int_root_vel
    root_drot = torch_util.quat_mul(next_root_rot, torch_util.quat_conjugate(root_rot))
    d_root_rot = quat_to_exp_map(root_drot) - dt * int_root_ang_vel
    d_dof_pos = next_dof_pos - dof_pos - dt * int_dof_vel

    d_root_vel = next_root_vel - root_vel
    d_root_ang_vel = next_root_ang_vel - root_ang_vel
    d_dof_vel = next_dof_vel - dof_vel

    delta = torch.cat([torch_util.quat_rotate(heading_inv_rot, d_root_pos),
                       torch_util.quat_rotate(heading_inv_rot, d_root_rot),
                       d_dof_pos,
                       torch_util.quat_rotate(heading_inv_rot, d_root_vel),
                       torch_util.quat_rotate(heading_inv_rot, d_root_ang_vel),
                       d_dof_vel], dim=-1)
    return delta

def calc_state_diff(state0, state1):
    # difference between two states, which follows the same layout as the state delta
    root_pos0, root_rot0, root_vel0, root_ang_vel0, dof_pos0, dof_vel0 = unpack_state(state0)
    root_pos1, root_rot1, root_vel1, root_ang_vel1, dof_pos1, dof_vel1 = unpack_state(state1)

    root_drot = torch_util.quat_mul(root_rot0, torch_util.quat_conjugate(root_rot1))
    diff = torch.cat([root_pos0 - root_pos1,
                      quat_to_exp_map(root_drot),
                      dof_pos0 - dof_pos1,
                      root_vel0 - root_vel1,
                      root_ang_vel0 - root_ang_vel1,
                      dof_vel0 - dof_vel1], dim=-1)
    return diff

def calc_action_bound_loss(norm_a):
    # assume that actions have been normalized between [-1, 1]
    violation_min = torch.clamp_max(norm_a + 1.0, 0.0)
    violation_max = torch.clamp_min(norm_a - 1.0, 0.0)
    loss = torch.sum(torch.square(violation_min), dim=-1) + torch.sum(torch.square(violation_max), dim=-1)
    return loss
