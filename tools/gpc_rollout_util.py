"""Shared helpers for the tools that roll out a trained agent: tools/gpc_distill.py, tools/stumble_rollout.py
and tools/gpc_init_states.py. These tools are run from the root of the repository."""
import os
import sys

try:
    # Isaac Gym has to be imported before PyTorch
    import isaacgym
except ImportError:
    pass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mimickit"))

import numpy as np
import torch

import envs.base_env as base_env
import envs.env_builder as env_builder
import learning.agent_builder as agent_builder
import learning.base_agent as base_agent
import run
import util.mp_util as mp_util
import util.torch_util as torch_util
import util.util as util


def build(env_config, agent_config, engine_config, model_file, num_envs, rand_seed, device="cuda:0", **env_args):
    # builds an environment and an agent in test mode
    run.disable_torch_compile()
    run.set_tf32(True)
    mp_util.init(0, 1, device, 6400 + rand_seed)
    env = env_builder.build_env(env_config, engine_config, num_envs, device, visualize=False, **env_args)
    agent = agent_builder.build_agent(agent_config, env, device)
    if (model_file is not None and model_file != ""):
        agent.load(model_file)
    agent.eval()
    agent.set_mode(base_agent.AgentMode.TEST)
    util.set_rand_seed(rand_seed)
    return env, agent


class RolloutRecorder():
    # records the signals of a rollout that are needed by the stumble metric (tools/stumble_metric.py)
    def __init__(self, env, foot_bodies):
        self._env = env
        self._engine = env._engine
        self._char_id = env._get_char_id()
        self._foot_ids = env._build_body_ids_tensor(foot_bodies)
        self._has_cmd = hasattr(env, "_tar_dir") and hasattr(env, "_tar_speed") and hasattr(env, "_face_dir")
        self._data = dict()
        return

    def _append(self, key, val):
        self._data.setdefault(key, []).append(val.clone())
        return

    def record_pre_step(self, first):
        # first: environments that are at the first step of an episode
        env = self._env
        e = self._engine
        cid = self._char_id
        self._append("root_vel", e.get_root_vel(cid))
        self._append("root_ang_vel", e.get_root_ang_vel(cid))
        self._append("root_h", e.get_root_pos(cid)[:, 2])
        # z component of the direction that the front of the root faces: positive when lying face up
        root_rot = e.get_root_rot(cid)
        front = torch.zeros_like(root_rot[:, 0:3])
        front[:, 0] = 1.0
        self._append("front_z", torch_util.quat_rotate(root_rot, front)[:, 2])
        self._append("foot_h", e.get_body_pos(cid)[:, self._foot_ids, 2])
        self._append("first", first)
        if (self._has_cmd):
            cmd = torch.cat([env._tar_dir * env._tar_speed.unsqueeze(-1), env._face_dir], dim=-1)
            self._append("cmd", cmd)
        return

    def record_post_step(self, done):
        self._append("fail", done == base_env.DoneFlags.FAIL.value)
        return

    def save(self, out_file):
        data = {k: torch.stack(v, dim=1).cpu().numpy() for k, v in self._data.items()}
        np.savez_compressed(out_file, dt=self._engine.get_timestep(), **data)
        return data

