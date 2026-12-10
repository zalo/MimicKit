"""Distills a GPC adapter (transformer prior + decoder) into a single MLP.

The MLP observes the same features as the adapter, and it is trained to output the action that the adapter
selects. The data is collected with DAgger: the MLP controls a growing share of the timesteps, so that it is
trained on the states that it visits itself, and the adapter labels every state with its action.

Usage (from the root of the repository):
    python tools/gpc_distill.py --mode train --env_config data/envs/gpc_steering_humanoid_env.yaml \
        --agent_config data/agents/gpc_adapter_humanoid_agent.yaml --model_file output/gpc_adapter_steering/model.pt \
        --student_file output/gpc_adapter_steering/student.pt

    python tools/gpc_distill.py --mode test ... --student_file output/gpc_adapter_steering/student.pt \
        --rollout_file output/stumble/student.npz

The MLP is exported for the web demo with tools/export_onnx_gpc.py --student_file.
"""
import argparse
import math
import os
import time

import gpc_rollout_util as rollout_util
import torch


def build_student(obs_dim, act_dim, layer_sizes, device):
    layers = []
    in_size = obs_dim
    for out_size in layer_sizes:
        layers += [torch.nn.Linear(in_size, out_size), torch.nn.ReLU()]
        in_size = out_size
    layers.append(torch.nn.Linear(in_size, act_dim))
    return torch.nn.Sequential(*layers).to(device)


def normalize_obs(agent, obs):
    # the same normalization as the adapter: the observations of the character with the statistics
    # of the tracking policy, and the task observations with the statistics of the adapter
    norm_char_obs, norm_task_obs = agent._split_obs(obs)
    return torch.cat([norm_char_obs, norm_task_obs], dim=-1)


def train(args):
    env, agent = rollout_util.build(args.env_config, args.agent_config, args.engine_config, args.model_file,
                                    args.num_envs, args.rand_seed)
    agent._test_top_p = args.teacher_top_p
    device = agent._device
    num_envs = args.num_envs

    obs, info = env.reset()
    obs_dim = obs.shape[-1]
    act_dim = agent._a_norm._mean.shape[0]
    student = build_student(obs_dim, act_dim, args.layer_sizes, device)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.learning_rate)

    # the most recent timesteps are kept in a buffer, and the batches are sampled from the buffer
    buf_obs = torch.zeros([args.buffer_steps, num_envs, obs_dim], device=device)
    buf_act = torch.zeros([args.buffer_steps, num_envs, act_dim], device=device)

    # the student takes control of an environment for segments of timesteps
    student_ctrl = torch.zeros([num_envs], dtype=torch.bool, device=device)
    p_off = 1.0 / args.ctrl_len

    ep_len = torch.zeros([num_envs], device=device)
    len_sum = 0.0
    len_count = 0
    loss_avg = 0.0
    start_time = time.time()

    for step in range(args.steps):
        frac = step / args.steps
        # share of the timesteps that the student controls
        beta = min(args.ctrl_prob_max, args.ctrl_prob_min + 1.4 * frac)
        lr = args.learning_rate * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for group in optimizer.param_groups:
            group["lr"] = lr

        with torch.no_grad():
            teacher_a, _ = agent._decide_action(obs, info)
            norm_obs = normalize_obs(agent, obs)
            student_a = agent._a_norm.unnormalize(student(norm_obs))

            p_on = min(1.0, beta * p_off / max(1e-6, 1.0 - beta))
            rand = torch.rand([num_envs], device=device)
            student_ctrl = torch.where(student_ctrl, rand >= p_off, rand < p_on)
            a = torch.where(student_ctrl.unsqueeze(-1), student_a, teacher_a)

            buf_obs[step % args.buffer_steps] = norm_obs
            buf_act[step % args.buffer_steps] = agent._a_norm.normalize(teacher_a)

        num_steps = min(step + 1, args.buffer_steps)
        for _ in range(args.updates_per_step):
            step_ids = torch.randint(0, num_steps, [args.batch_size], device=device)
            env_ids = torch.randint(0, num_envs, [args.batch_size], device=device)
            loss = torch.nn.functional.mse_loss(student(buf_obs[step_ids, env_ids]), buf_act[step_ids, env_ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss_avg += 0.01 * (loss.item() - loss_avg)

        with torch.no_grad():
            obs, r, done, info = env.step(a)
            ep_len += 1
            done_mask = done != 0
            if (done_mask.any()):
                len_sum += ep_len[done_mask].sum().item()
                len_count += int(done_mask.sum())
                ep_len[done_mask] = 0
            obs, info = agent._reset_envs(done_mask.nonzero().flatten())

        if ((step + 1) % 500 == 0):
            print("Step {:d}, {:.1f} min, student control {:.2f}, loss {:.5f}, episode length {:.1f}".format(
                step + 1, (time.time() - start_time) / 60.0, beta, loss_avg, len_sum / max(len_count, 1)), flush=True)
            len_sum = 0.0
            len_count = 0

    os.makedirs(os.path.dirname(os.path.abspath(args.student_file)), exist_ok=True)
    torch.save({"student": student.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim,
                "layer_sizes": args.layer_sizes}, args.student_file)
    print("Saved {}: {} steps, {} samples".format(args.student_file, args.steps, args.steps * num_envs))
    return


def test(args):
    env, agent = rollout_util.build(args.env_config, args.agent_config, args.engine_config, args.model_file,
                                    args.num_envs, args.rand_seed)
    device = agent._device
    num_envs = args.num_envs

    ckpt = torch.load(args.student_file, map_location=device, weights_only=False)
    student = build_student(ckpt["obs_dim"], ckpt["act_dim"], ckpt.get("layer_sizes", [1024, 1024]), device)
    student.load_state_dict(ckpt["student"])
    student.eval()

    recorder = None
    if (args.rollout_file != ""):
        recorder = rollout_util.RolloutRecorder(env, args.foot_bodies)

    ret = torch.zeros([num_envs], device=device)
    ep_len = torch.zeros([num_envs], device=device)
    rets = []
    lens = []
    with torch.no_grad():
        obs, info = env.reset()
        first = torch.ones([num_envs], dtype=torch.bool, device=device)
        for _ in range(args.steps):
            if (recorder is not None):
                recorder.record_pre_step(first)
            a = agent._a_norm.unnormalize(student(normalize_obs(agent, obs)))
            obs, r, done, info = env.step(a)
            if (recorder is not None):
                recorder.record_post_step(done)

            ret += r
            ep_len += 1
            first = done != 0
            if (first.any()):
                rets.append(ret[first].clone())
                lens.append(ep_len[first].clone())
                ret[first] = 0
                ep_len[first] = 0
            obs, info = agent._reset_envs(first.nonzero().flatten())

    if (recorder is not None):
        os.makedirs(os.path.dirname(os.path.abspath(args.rollout_file)), exist_ok=True)
        recorder.save(args.rollout_file)
        print("Saved {}".format(args.rollout_file))
    rets = torch.cat(rets)
    lens = torch.cat(lens)
    print("Episodes: {:d}".format(rets.shape[0]))
    print("Mean Return: {:.2f}".format(rets.mean().item()))
    print("Mean Episode Length: {:.2f}".format(lens.mean().item()))
    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="train", choices=["train", "test"])
    parser.add_argument("--env_config", required=True)
    parser.add_argument("--agent_config", required=True, help="agent file of the adapter")
    parser.add_argument("--model_file", required=True, help="checkpoint of the adapter")
    parser.add_argument("--engine_config", default="data/engines/isaac_gym_engine.yaml")
    parser.add_argument("--student_file", required=True)
    parser.add_argument("--num_envs", type=int, default=None, help="default: 4096 for training, 512 for testing")
    parser.add_argument("--steps", type=int, default=None, help="default: 15000 for training, 600 for testing")
    parser.add_argument("--rand_seed", type=int, default=None)

    # training
    parser.add_argument("--teacher_top_p", type=float, default=1.0,
                        help="the adapter samples its codes from the most likely codes with this total probability. "
                             "An MLP that is distilled from the full distribution (1.0) performs best")
    parser.add_argument("--layer_sizes", type=int, nargs="+", default=[1024, 1024])
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--updates_per_step", type=int, default=2)
    parser.add_argument("--buffer_steps", type=int, default=64)
    parser.add_argument("--ctrl_prob_min", type=float, default=0.2)
    parser.add_argument("--ctrl_prob_max", type=float, default=0.9)
    parser.add_argument("--ctrl_len", type=float, default=30.0, help="mean number of timesteps that the student stays in control")

    # testing
    parser.add_argument("--rollout_file", default="", help="saves the rollout for tools/stumble_report.py")
    parser.add_argument("--foot_bodies", nargs="+", default=["right_foot", "left_foot"])
    args = parser.parse_args()

    train_mode = args.mode == "train"
    if (args.num_envs is None):
        args.num_envs = 4096 if train_mode else 512
    if (args.steps is None):
        args.steps = 15000 if train_mode else 600
    if (args.rand_seed is None):
        args.rand_seed = 11 if train_mode else 5

    if (train_mode):
        train(args)
    else:
        test(args)
    return


if __name__ == "__main__":
    main()
