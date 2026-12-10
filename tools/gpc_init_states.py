"""Records states that a GPC adapter visits, which the web demo starts the character from
(tools/export_onnx_gpc.py --init_states). The exported networks are also checked against the agent.

Usage (from the root of the repository):
    python tools/gpc_init_states.py --env_config data/envs/gpc_steering_humanoid_env.yaml \
        --agent_config data/agents/gpc_adapter_humanoid_agent.yaml --model_file output/gpc_adapter_steering/model.pt \
        --out_file output/gpc_adapter_steering/init_states.json
"""
import argparse
import json

import gpc_rollout_util as rollout_util
import numpy as np
import torch

import export_onnx_gpc
import learning.gpc_model as gpc_model
import util.torch_util as torch_util


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_config", required=True)
    parser.add_argument("--agent_config", required=True)
    parser.add_argument("--model_file", required=True)
    parser.add_argument("--engine_config", default="data/engines/isaac_gym_engine.yaml")
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--num_states", type=int, default=16)
    parser.add_argument("--step", type=int, default=100, help="timestep of the episodes at which the states are recorded")
    parser.add_argument("--rand_seed", type=int, default=5)
    args = parser.parse_args()

    num_envs = 4 * args.num_states
    env, agent = rollout_util.build(args.env_config, args.agent_config, args.engine_config, args.model_file,
                                    num_envs, args.rand_seed)
    agent._use_mixed_precision = False
    device = agent._device
    prior, decoder, _, _ = export_onnx_gpc.build_policy(args.model_file, args.agent_config)
    prior = prior.to(device)
    decoder = decoder.to(device)

    engine = env._engine
    char_id = env._get_char_id()
    alive = torch.ones([num_envs], dtype=torch.bool, device=device)
    max_action_diff = 0.0
    max_logit_diff = 0.0

    with torch.no_grad():
        obs, info = env.reset()
        for _ in range(args.step):
            a, a_info = agent._decide_action(obs, info)
            tokens = a_info["tokens"]

            # the exported networks should select the same actions as the agent
            codes = gpc_model.tokens_to_codes(tokens, prior._levels, prior._group)
            max_action_diff = max(max_action_diff, torch.max(torch.abs(decoder(obs, codes) - a)).item())
            norm_char_obs, norm_task_obs = agent._split_obs(obs)
            ref_logits = agent._model.get_prior().eval_logits_teacher(norm_char_obs, tokens, norm_task_obs)
            max_logit_diff = max(max_logit_diff, torch.max(torch.abs(prior.eval_logits(obs, tokens) - ref_logits)).item())

            obs, r, done, info = env.step(a)
            alive &= done == 0
            obs, info = agent._reset_envs((done != 0).nonzero().flatten())

        root_rot = torch_util.quat_to_exp_map(engine.get_root_rot(char_id))
        pose = torch.cat([engine.get_root_pos(char_id), root_rot, engine.get_dof_pos(char_id)], dim=-1)
        vel = torch.cat([engine.get_root_vel(char_id), engine.get_root_ang_vel(char_id),
                         engine.get_dof_vel(char_id)], dim=-1)
        has_cmd = hasattr(env, "_tar_dir") and hasattr(env, "_tar_speed")
        if (has_cmd):
            cmd = torch.cat([env._tar_dir, env._tar_speed.unsqueeze(-1)], dim=-1)

    print("Exported networks vs agent: max action diff {:.2e}, max logit diff {:.2e}".format(max_action_diff, max_logit_diff))

    # only the states of the episodes that have not ended are used
    ids = alive.nonzero().flatten()[:args.num_states].tolist()
    states = []
    for i in ids:
        curr_pose = pose[i].cpu().numpy().copy()
        curr_pose[0:2] = 0.0
        state = {"pose": curr_pose.tolist(), "vel": vel[i].cpu().numpy().tolist()}
        if (has_cmd):
            state["cmd"] = cmd[i].cpu().numpy().tolist()
        states.append(state)

    with open(args.out_file, "w") as f:
        json.dump(states, f)
    print("Saved {} states to {}".format(len(states), args.out_file))
    return


if __name__ == "__main__":
    main()
