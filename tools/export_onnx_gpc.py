"""Export a GPC adapter (tracker decoder + code prior + task adapters) to ONNX for the web demo.

The checkpoint of a GPC adapter agent contains every network that is needed at test time, so the
policy is rebuilt from the saved tensors, without building the environment or the simulator.
Two files are written, since the prior is only evaluated when new codes are selected:

    <output>_prior.onnx    obs (1, obs_dim), u (1, num_tokens)       -> codes (1, latent_dim)
    <output>_decoder.onnx  obs (1, obs_dim), codes (1, latent_dim)   -> action (1, act_dim)

obs is the raw observation of the environment. u are uniform random numbers in [0, 1), which
are used to sample the tokens from the distribution of the adapted prior. The metadata for the
web demo (observation layout, character file, task settings) is stored in the decoder.

Usage:
    python tools/export_onnx_gpc.py \
        --model_file output/gpc_adapter_steering/model.pt \
        --env_config data/envs/gpc_steering_humanoid_env.yaml \
        --agent_config data/agents/gpc_adapter_humanoid_agent.yaml \
        --output web/gpc_steering
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mimickit"))
import learning.gpc_model as gpc_model

TASK_OBS_INFO = {
    "task_location": {"dim": 2, "kind": "location"},
    "task_steering": {"dim": 5, "kind": "steering"},
}


def _load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _sub_dict(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


class _Norm(torch.nn.Module):
    # normalization of the raw observations: the observations of the character are normalized with the
    # statistics of the tracking policy, the task observations with the statistics of the adapter agent
    def __init__(self, sd, obs_clip=10.0):
        super().__init__()
        char_size = sd["_model._tracker_obs_mean"].shape[0]
        self._char_size = char_size
        self._obs_clip = obs_clip
        self.register_buffer("_char_mean", sd["_model._tracker_obs_mean"].clone().float())
        self.register_buffer("_char_std", sd["_model._tracker_obs_std"].clone().float())
        self.register_buffer("_task_mean", sd["_obs_norm._mean"][char_size:].clone().float())
        self.register_buffer("_task_std", sd["_obs_norm._std"][char_size:].clone().float())

    def forward(self, obs):
        char_obs = (obs[..., :self._char_size] - self._char_mean) / self._char_std
        char_obs = torch.clamp(char_obs, -self._obs_clip, self._obs_clip)
        task_obs = (obs[..., self._char_size:] - self._task_mean) / self._task_std
        return char_obs, task_obs


class GPCPriorWrapper(torch.nn.Module):
    def __init__(self, sd, levels, num_heads, prior_obs_idx=None):
        super().__init__()
        prior_sd = _sub_dict(sd, "_model._prior.")
        width = prior_sd["_pos_embed"].shape[-1]
        num_layers = len([k for k in prior_sd if k.endswith("._qkv.weight")])
        config = {
            "prior_width": width,
            "prior_ff_size": prior_sd["_layers.0._ff0.weight"].shape[0],
            "prior_layers": num_layers,
            "prior_heads": num_heads,
        }
        vocab_size = prior_sd["_token_embed.weight"].shape[0]
        self._num_tokens = prior_sd["_pos_embed"].shape[1]
        self._levels = levels
        self._group = int(round(np.log(vocab_size) / np.log(levels)))
        assert(levels ** self._group == vocab_size)

        obs_size = sd["_model._tracker_obs_mean"].shape[0]
        self._prior = gpc_model.CodePrior(config, obs_size, vocab_size, self._num_tokens, obs_idx=prior_obs_idx)
        task_size = prior_sd["_adapters.0._gamma.weight"].shape[1]
        rank = prior_sd["_adapters.0._A"].shape[1]
        self._prior.build_adapters(task_size, rank, alpha=1.0)
        self._prior.load_state_dict(prior_sd)
        self._norm = _Norm(sd)

    def set_adapter_alpha(self, alpha):
        for adapter in self._prior._adapters:
            adapter._scale = alpha / adapter._A.shape[1]

    def get_latent_size(self):
        return self._num_tokens * self._group

    def eval_logits(self, obs, tokens):
        # the logits of each token, given the tokens that precede it
        char_obs, task_obs = self._norm(obs)
        return self._prior.eval_logits_teacher(char_obs, tokens, task_obs)

    def forward(self, obs, u):
        char_obs, task_obs = self._norm(obs)
        prior = self._prior
        vocab_size = prior._vocab_size
        half = 0.5 * (self._levels - 1)

        x = prior._encode_obs(char_obs).unsqueeze(-2) + prior._pos_embed[:, 0:1]
        caches = [None] * len(prior._layers)
        codes = []
        for k in range(self._num_tokens):
            for i, layer in enumerate(prior._layers):
                y, caches[i] = layer.step(x, caches[i])
                y = y + prior._adapters[i](x, task_obs)
                x = y

            # sample a token with the inverse of the cumulative distribution
            probs = torch.softmax(prior._head(x.squeeze(-2)), dim=-1)
            cdf = torch.cumsum(probs, dim=-1)
            tok = torch.sum((cdf < u[..., k:k + 1]).type(torch.long), dim=-1)
            tok = torch.clamp(tok, max=vocab_size - 1)

            digits = tok
            for _ in range(self._group):
                codes.append(((digits % self._levels).type(torch.float) - half) / half)
                digits = torch.div(digits, self._levels, rounding_mode="floor")

            if (k < self._num_tokens - 1):
                x = prior._token_embed(tok).unsqueeze(-2) + prior._pos_embed[:, k + 1:k + 2]

        codes = torch.stack(codes, dim=-1)
        return codes


class GPCDecoderWrapper(torch.nn.Module):
    def __init__(self, sd):
        super().__init__()
        dec_sd = _sub_dict(sd, "_model._tracker._dec_layers.")
        layer_ids = sorted({int(k.split(".")[0]) for k in dec_sd})
        layers = []
        for i in layer_ids:
            w = dec_sd["{}.weight".format(i)]
            layer = torch.nn.Linear(w.shape[1], w.shape[0])
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(dec_sd["{}.bias".format(i)])
            layers += [layer, torch.nn.ReLU()]
        self._dec_layers = torch.nn.Sequential(*layers)

        mean_w = sd["_model._tracker._action_dist._mean_net.weight"]
        self._mean_net = torch.nn.Linear(mean_w.shape[1], mean_w.shape[0])
        self._mean_net.weight.data.copy_(mean_w)
        self._mean_net.bias.data.copy_(sd["_model._tracker._action_dist._mean_net.bias"])

        self.register_buffer("_a_mean", sd["_a_norm._mean"].clone().float())
        self.register_buffer("_a_std", sd["_a_norm._std"].clone().float())
        self._norm = _Norm(sd)

    def forward(self, obs, codes):
        char_obs, _ = self._norm(obs)
        h = self._dec_layers(torch.cat([char_obs, codes], dim=-1))
        action = self._mean_net(h) * self._a_std + self._a_mean
        return action


class GPCStudentWrapper(torch.nn.Module):
    # an MLP that was trained to output the actions of the adapter, from the same observations
    def __init__(self, sd, student_sd):
        super().__init__()
        layer_ids = sorted({int(k.split(".")[0]) for k in student_sd})
        layers = []
        for n, i in enumerate(layer_ids):
            w = student_sd["{}.weight".format(i)]
            layer = torch.nn.Linear(w.shape[1], w.shape[0])
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(student_sd["{}.bias".format(i)])
            layers.append(layer)
            if (n < len(layer_ids) - 1):
                layers.append(torch.nn.ReLU())
        self._layers = torch.nn.Sequential(*layers)
        self.register_buffer("_a_mean", sd["_a_norm._mean"].clone().float())
        self.register_buffer("_a_std", sd["_a_norm._std"].clone().float())
        self._norm = _Norm(sd)

    def forward(self, obs):
        char_obs, task_obs = self._norm(obs)
        action = self._layers(torch.cat([char_obs, task_obs], dim=-1)) * self._a_std + self._a_mean
        return action


def _exp_map_to_quat(e):
    angle = np.linalg.norm(e)
    if (angle < 1e-8):
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = e / angle
    return np.concatenate([np.sin(0.5 * angle) * axis, [np.cos(0.5 * angle)]])


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def load_init_states(motion_file, num_states):
    # states that the character can start from, taken at regular intervals from a motion clip
    # the policies are trained from states along the reference motions, and not from a standing pose
    # each state: pose [root pos (3), root rotation as an exponential map (3), dof positions],
    #             vel [root velocity (3), root angular velocity (3), dof velocities]
    import pickle
    with open(motion_file, "rb") as f:
        motion = pickle.load(f)
    frames = np.array(motion["frames"], dtype=np.float64)
    # some clips do not specify the rotations of every joint
    frames = np.nan_to_num(frames, nan=0.0)
    dt = 1.0 / motion["fps"]
    step = max(1, int(round((1.0 / 30.0) / dt)))

    states = []
    ids = np.linspace(0, frames.shape[0] - 1 - step, num_states, endpoint=False).astype(int)
    for i in ids:
        f0 = frames[i]
        f1 = frames[i + step]
        root_vel = (f1[0:3] - f0[0:3]) / (step * dt)
        q0 = _exp_map_to_quat(f0[3:6])
        q1 = _exp_map_to_quat(f1[3:6])
        dq = _quat_mul(q1, q0 * np.array([-1.0, -1.0, -1.0, 1.0]))
        if (dq[3] < 0.0):
            dq = -dq
        root_ang_vel = 2.0 * dq[0:3] / (step * dt)
        dof_vel = (f1[6:] - f0[6:]) / (step * dt)

        pose = f0.copy()
        pose[0:2] = 0.0
        states.append({"pose": pose.tolist(), "vel": np.concatenate([root_vel, root_ang_vel, dof_vel]).tolist()})
    return states


def build_policy(model_file, agent_config):
    sd = torch.load(model_file, map_location="cpu", weights_only=False)
    agent_cfg = _load_yaml(agent_config)
    prior_cfg = _load_yaml(agent_cfg["prior_agent_config"])
    tracker_cfg = _load_yaml(prior_cfg["tracker_agent_config"])
    assert(prior_cfg["model"].get("prior_obs_history", True)), "prior_obs_history: False is not supported"

    levels = tracker_cfg["model"].get("fsq_levels", 7)
    prior = GPCPriorWrapper(sd, levels, prior_cfg["model"]["prior_heads"])
    prior.set_adapter_alpha(agent_cfg["model"]["adapter_alpha"])
    decoder = GPCDecoderWrapper(sd)
    prior.eval()
    decoder.eval()
    return prior, decoder, agent_cfg, sd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_file", required=True, help="checkpoint of a GPC adapter agent")
    parser.add_argument("--env_config", required=True, help="environment file that the adapter was trained with")
    parser.add_argument("--agent_config", required=True, help="agent file that the adapter was trained with")
    parser.add_argument("--output", required=True, help="prefix of the output files, e.g. web/gpc_steering")
    parser.add_argument("--contact_height", type=float, default=None,
                        help="height below which a foot is on the ground, this is printed at the start of training "
                             "when it is not specified in the environment file")
    parser.add_argument("--student_file", default=None,
                        help="an MLP that was distilled from the adapter. When this is specified, only "
                             "<output>_mlp.onnx is written, which maps obs to action")
    parser.add_argument("--init_motion", default=None,
                        help="motion clip to take the starting states of the web demo from, the policies are not "
                             "trained to start from the standing pose in the environment file")
    parser.add_argument("--num_init_states", type=int, default=8)
    parser.add_argument("--init_states", default=None,
                        help="json file with the starting states of the web demo, a list of {pose, vel, cmd}, "
                             "with the same layout as the states from --init_motion. cmd is optional, and for "
                             "the steering task, it is the initial command [direction (2), speed]")
    args = parser.parse_args()

    prior, decoder, agent_cfg, sd = build_policy(args.model_file, args.agent_config)
    env_cfg = _load_yaml(args.env_config)

    obs_dim = sd["_obs_norm._mean"].shape[0]
    char_obs_dim = sd["_model._tracker_obs_mean"].shape[0]
    act_dim = sd["_a_norm._mean"].shape[0]
    latent_dim = prior.get_latent_size()
    num_tokens = prior._num_tokens

    env_name = env_cfg["env_name"]
    assert(env_name in TASK_OBS_INFO), "Unsupported task: {}".format(env_name)
    task = TASK_OBS_INFO[env_name]
    assert(obs_dim - char_obs_dim == task["dim"])

    hist = int(env_cfg.get("char_obs_history", 0))
    foot_bodies = env_cfg.get("foot_bodies", []) if env_cfg.get("contact_phase_obs", False) else []
    phase_dim = 3 * len(foot_bodies)
    base_obs_dim = (char_obs_dim - phase_dim) // (1 + hist)
    assert(base_obs_dim * (1 + hist) + phase_dim == char_obs_dim)

    contact_height = args.contact_height if args.contact_height is not None else env_cfg.get("contact_height", None)
    assert(phase_dim == 0 or contact_height is not None), "--contact_height is needed for the contact phase"

    obs_mean = torch.cat([sd["_model._tracker_obs_mean"], sd["_obs_norm._mean"][char_obs_dim:]]).float()
    obs_std = torch.cat([sd["_model._tracker_obs_std"], sd["_obs_norm._std"][char_obs_dim:]]).float()
    obs = (obs_mean + 0.5 * obs_std * torch.randn(1, obs_dim)).float()
    u = torch.rand(1, num_tokens)

    prior_file = args.output + "_prior.onnx"
    decoder_file = args.output + "_decoder.onnx"
    os.makedirs(os.path.dirname(os.path.abspath(prior_file)), exist_ok=True)

    student = None
    if (args.student_file is not None):
        student_sd = torch.load(args.student_file, map_location="cpu", weights_only=False)["student"]
        student = GPCStudentWrapper(sd, student_sd)
        student.eval()
        decoder_file = args.output + "_mlp.onnx"
        with torch.no_grad():
            ref_action = student(obs)
        torch.onnx.export(student, (obs,), decoder_file, input_names=["obs"], output_names=["action"],
                          opset_version=17)
        import onnxruntime as ort
        sess = ort.InferenceSession(decoder_file, providers=["CPUExecutionProvider"])
        action = sess.run(["action"], {"obs": obs.numpy()})[0]
        max_diff = float(np.max(np.abs(action - ref_action.numpy())))
        print("PyTorch vs ONNX: max action diff {:.2e}".format(max_diff))
        assert(max_diff < 1e-3), "the exported model does not match the PyTorch model"

    if (student is None):
        with torch.no_grad():
            ref_codes = prior(obs, u)
            ref_action = decoder(obs, ref_codes)
        torch.onnx.export(prior, (obs, u), prior_file, input_names=["obs", "u"], output_names=["codes"],
                          opset_version=17)
        torch.onnx.export(decoder, (obs, ref_codes), decoder_file, input_names=["obs", "codes"],
                          output_names=["action"], opset_version=17)

        # check the exported models against the PyTorch models
        import onnxruntime as ort
        prior_sess = ort.InferenceSession(prior_file, providers=["CPUExecutionProvider"])
        decoder_sess = ort.InferenceSession(decoder_file, providers=["CPUExecutionProvider"])
        num_tests = 64
        num_match = 0
        max_diff = 0.0
        for _ in range(num_tests):
            obs = (obs_mean + 0.5 * obs_std * torch.randn(1, obs_dim)).float()
            u = torch.rand(1, num_tokens)
            with torch.no_grad():
                ref_codes = prior(obs, u)
                ref_action = decoder(obs, ref_codes)
            codes = prior_sess.run(["codes"], {"obs": obs.numpy(), "u": u.numpy()})[0]
            action = decoder_sess.run(["action"], {"obs": obs.numpy(), "codes": ref_codes.numpy()})[0]
            num_match += int(np.allclose(codes, ref_codes.numpy(), atol=1e-4))
            max_diff = max(max_diff, float(np.max(np.abs(action - ref_action.numpy()))))
        print("PyTorch vs ONNX: codes match in {}/{} samples, max action diff {:.2e}".format(num_match, num_tests, max_diff))
        # a sample can differ when a random number falls within rounding error of a boundary between tokens
        assert(num_match >= num_tests - 2), "the exported prior does not match the PyTorch model"
        assert(max_diff < 1e-3), "the exported decoder does not match the PyTorch model"

    meta = {
        "model_kind": "gpc",
        "task_kind": task["kind"],
        "obs_dim": obs_dim,
        "base_obs_dim": base_obs_dim,
        "task_obs_dim": task["dim"],
        "act_dim": act_dim,
        "obs_mean": obs_mean.numpy().tolist(),
        "obs_std": obs_std.numpy().tolist(),
        "latent_dim": latent_dim,
        "num_tokens": num_tokens,
        "code_hold": int(agent_cfg.get("code_hold", 1)) if student is None else 1,
        "single_model": student is not None,
        "char_obs_history": hist,
        "foot_bodies": foot_bodies,
        "contact_height": contact_height,
        "contact_phase_max_time": float(env_cfg.get("contact_phase_max_time", 1.0)),
        "global_obs": bool(env_cfg.get("global_obs", False)),
        "root_height_obs": bool(env_cfg.get("root_height_obs", True)),
        "key_bodies": env_cfg.get("key_bodies", []),
        "init_pose": env_cfg.get("init_pose"),
    }
    if (env_name == "task_location"):
        meta["task_cfg"] = {
            "tar_speed": env_cfg.get("tar_speed", 1.0),
            "tar_dist_min": env_cfg.get("tar_dist_min", 1.0),
            "tar_dist_max": env_cfg.get("tar_dist_max", 10.0),
            "tar_change_time_min": env_cfg.get("tar_change_time_min", 5.0),
            "tar_change_time_max": env_cfg.get("tar_change_time_max", 10.0),
            "dist_threshold": env_cfg.get("dist_threshold", 0.5),
        }
    elif (env_name == "task_steering"):
        meta["task_cfg"] = {
            "tar_speed_min": env_cfg.get("tar_speed_min", 0.5),
            "tar_speed_max": env_cfg.get("tar_speed_max", 5.0),
            "tar_change_time_min": env_cfg.get("tar_change_time_min", 4.0),
            "tar_change_time_max": env_cfg.get("tar_change_time_max", 7.0),
            "rand_face_dir": bool(env_cfg.get("rand_face_dir", False)),
        }

    if (args.init_states is not None):
        with open(args.init_states) as f:
            meta["init_states"] = json.load(f)
    elif (args.init_motion is not None):
        meta["init_states"] = load_init_states(args.init_motion, args.num_init_states)

    with open(env_cfg["char_file"]) as f:
        meta["mjcf_xml"] = f.read()

    # the web demo scans the bytes of the file for this key, since ORT-Web does not expose the metadata
    import onnx
    model = onnx.load(decoder_file)
    config_json = json.dumps(meta, separators=(",", ":"))
    model.metadata_props.append(onnx.StringStringEntryProto(key="mimickit_config", value=config_json))
    onnx.save(model, decoder_file, save_as_external_data=False)

    for f in ([prior_file, decoder_file] if student is None else [decoder_file]):
        print("Wrote {} ({:.1f} MB)".format(f, os.path.getsize(f) / (1024 * 1024)))
    print("obs {} = base {} x (1 + history {}) + contact phase {} + task {}, latent {}, action {}, code_hold {}".format(
        obs_dim, base_obs_dim, hist, phase_dim, task["dim"], latent_dim, act_dim, meta["code_hold"]))
    return


if __name__ == "__main__":
    main()
