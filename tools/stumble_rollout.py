"""Rolls out a trained agent in test mode, and saves the signals that are needed by the stumble metric.

Usage (from the root of the repository):
    python tools/stumble_rollout.py --env_config data/envs/gpc_steering_humanoid_env.yaml \
        --agent_config data/agents/gpc_adapter_humanoid_agent.yaml --model_file output/gpc_adapter_steering/model.pt \
        --out_file output/stumble/adapter.npz

The rollouts are scored with tools/stumble_report.py.
"""
import argparse
import os

import gpc_rollout_util as rollout_util
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_config", required=True)
    parser.add_argument("--agent_config", required=True)
    parser.add_argument("--model_file", default="", help="when this is not specified, the agent is not loaded, "
                        "a GPC adapter agent then acts with the prior that it was built from")
    parser.add_argument("--engine_config", default="data/engines/isaac_gym_engine.yaml")
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--rand_seed", type=int, default=5)
    parser.add_argument("--foot_bodies", nargs="+", default=["right_foot", "left_foot"])
    args = parser.parse_args()

    env, agent = rollout_util.build(args.env_config, args.agent_config, args.engine_config, args.model_file,
                                    args.num_envs, args.rand_seed)
    recorder = rollout_util.RolloutRecorder(env, args.foot_bodies)

    with torch.no_grad():
        obs, info = env.reset()
        first = torch.ones([args.num_envs], dtype=torch.bool, device=obs.device)
        for _ in range(args.steps):
            recorder.record_pre_step(first)
            a, _ = agent._decide_action(obs, info)
            obs, r, done, info = env.step(a)
            recorder.record_post_step(done)
            first = done != 0
            obs, info = agent._reset_envs(first.nonzero().flatten())

    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    data = recorder.save(args.out_file)
    print("Saved {}: {} envs, {} steps, {} falls".format(args.out_file, args.num_envs, args.steps, int(data["fail"].sum())))
    return


if __name__ == "__main__":
    main()
