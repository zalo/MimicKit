"""Export SMP actor to ONNX directly from a checkpoint (no env / Isaac required).

The SMP policy is a plain PPO actor (`fc_2layers_1024units`) — its full structure
is recoverable from the checkpoint state_dict alone, so we skip the agent build
pipeline and just rebuild the actor + normalizers from saved tensors.

Usage:
    python tools/export_onnx_smp.py \
        --model_file data/models/smp_location_humanoid_model.pt \
        --env_config data/envs/smp_location_humanoid_env.yaml \
        --output web/smp_location_actor.onnx
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

# Task obs schemas — keep in sync with the *_env.py files in mimickit/envs/.
# Each entry: (task_obs_dim, task_kind) where kind tells the web demo how to
# build the task observation slice.
TASK_OBS_INFO = {
    "task_location":  {"dim": 2, "kind": "location"},   # local tar pos xy
    "task_steering":  {"dim": 5, "kind": "steering"},   # local tar_dir xy + speed + face_dir xy
    "task_dodgeball": {"dim": 6, "kind": "dodgeball"},  # local proj pos xyz + vel xyz (per projectile)
    "smp":            {"dim": 0, "kind": "none"},        # single-clip / no task obs
}


class SMPActorWrapper(nn.Module):
    """Wraps the full SMP inference pipeline into one exportable module.

    Input:  raw_obs (B, obs_dim)
    Output: action  (B, act_dim)

    Bakes in: obs normalization, actor network, action unnormalization.
    """

    def __init__(self, state_dict):
        super().__init__()
        sd = state_dict

        # Normalizer parameters
        obs_mean = sd["_obs_norm._mean"].clone()
        obs_std = sd["_obs_norm._std"].clone().clamp(min=1e-4)
        a_mean = sd["_a_norm._mean"].clone()
        a_std = sd["_a_norm._std"].clone().clamp(min=1e-4)

        self.register_buffer("obs_mean", obs_mean)
        self.register_buffer("obs_std", obs_std)
        self.register_buffer("a_mean", a_mean)
        self.register_buffer("a_std", a_std)
        self.obs_clip = float(np.inf)  # default in Normalizer

        # Build actor: Linear → ReLU → Linear → ReLU → mean_net (Linear)
        # Layer indices in the original Sequential are 0, 2 (Linear) with
        # ReLU at 1, 3 — recovered from the state_dict keys.
        fc0_w = sd["_model._actor_layers.0.weight"]
        fc0_b = sd["_model._actor_layers.0.bias"]
        fc1_w = sd["_model._actor_layers.2.weight"]
        fc1_b = sd["_model._actor_layers.2.bias"]
        mean_w = sd["_model._action_dist._mean_net.weight"]
        mean_b = sd["_model._action_dist._mean_net.bias"]

        in_dim = fc0_w.shape[1]
        h0 = fc0_w.shape[0]
        h1 = fc1_w.shape[0]
        act_dim = mean_w.shape[0]

        self.actor_layers = nn.Sequential(
            nn.Linear(in_dim, h0),
            nn.ReLU(),
            nn.Linear(h0, h1),
            nn.ReLU(),
        )
        self.mean_net = nn.Linear(h1, act_dim)

        with torch.no_grad():
            self.actor_layers[0].weight.copy_(fc0_w)
            self.actor_layers[0].bias.copy_(fc0_b)
            self.actor_layers[2].weight.copy_(fc1_w)
            self.actor_layers[2].bias.copy_(fc1_b)
            self.mean_net.weight.copy_(mean_w)
            self.mean_net.bias.copy_(mean_b)

        self.in_dim = int(in_dim)
        self.act_dim = int(act_dim)

    def forward(self, raw_obs: torch.Tensor) -> torch.Tensor:
        norm_obs = (raw_obs - self.obs_mean) / self.obs_std
        norm_obs = torch.clamp(norm_obs, -self.obs_clip, self.obs_clip)
        h = self.actor_layers(norm_obs)
        norm_action = self.mean_net(h)  # deterministic mode
        action = norm_action * self.a_std + self.a_mean
        return action


def _load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_file", required=True, help="Path to *_model.pt checkpoint")
    parser.add_argument("--env_config", required=True, help="Path to env yaml — used to bake task type, key bodies, init pose")
    parser.add_argument("--output", required=True, help="Output .onnx path (web/smp_*_actor.onnx)")
    parser.add_argument("--init_motion", default=None,
                        help="Motion clip to take the starting states of the demo from. Policies that are trained "
                             "from states along a clip can fall over when they start from the standing pose")
    parser.add_argument("--num_init_states", type=int, default=8)
    args = parser.parse_args()

    # --- Load checkpoint ---
    sd = torch.load(args.model_file, map_location="cpu", weights_only=False)
    if not isinstance(sd, dict):
        sys.exit(f"Unexpected checkpoint format: {type(sd)}")

    wrapper = SMPActorWrapper(sd)
    wrapper.eval()
    print(f"Loaded actor: obs={wrapper.in_dim}, act={wrapper.act_dim}")

    # --- Verify forward pass ---
    dummy = torch.randn(1, wrapper.in_dim)
    with torch.no_grad():
        ref = wrapper(dummy)
    print(f"PyTorch action[:5]: {ref[0, :5].numpy()}")

    # --- Export ---
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        args.output,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
    )
    print(f"Wrote ONNX: {args.output}")

    # --- Verify ONNX matches ---
    import onnxruntime as ort
    sess = ort.InferenceSession(args.output)
    # Random gaussian inputs blow up through two ReLUs + 1e6 weight magnitudes,
    # so use realistic in-distribution inputs (≈ obs_mean) for the tolerance check.
    realistic = wrapper.obs_mean.unsqueeze(0) + 0.5 * wrapper.obs_std.unsqueeze(0) * torch.randn(1, wrapper.in_dim)
    with torch.no_grad():
        ref_real = wrapper(realistic)
    ort_action = sess.run(["action"], {"obs": realistic.numpy()})[0]
    diff = float(np.max(np.abs(ref_real.numpy() - ort_action)))
    rel = diff / (float(np.max(np.abs(ref_real.numpy()))) + 1e-9)
    print(f"PyTorch vs ONNX max diff: {diff:.2e} (rel {rel:.2e})")
    assert rel < 1e-4, f"ONNX diverges: rel={rel}"

    # --- Bake metadata ---
    env_cfg = _load_yaml(args.env_config)
    env_name = env_cfg.get("env_name", "smp")
    task = TASK_OBS_INFO.get(env_name, TASK_OBS_INFO["smp"])
    base_obs_dim = wrapper.in_dim - task["dim"]

    meta = {
        "model_kind": "smp",
        "task_kind": task["kind"],
        "obs_dim": wrapper.in_dim,
        "base_obs_dim": base_obs_dim,
        "task_obs_dim": task["dim"],
        "act_dim": wrapper.act_dim,
        "obs_mean": wrapper.obs_mean.numpy().tolist(),
        "obs_std": wrapper.obs_std.numpy().tolist(),
        "a_mean": wrapper.a_mean.numpy().tolist(),
        "a_std": wrapper.a_std.numpy().tolist(),
        "global_obs": bool(env_cfg.get("global_obs", False)),
        "root_height_obs": bool(env_cfg.get("root_height_obs", True)),
        "key_bodies": env_cfg.get("key_bodies", []),
        "init_pose": env_cfg.get("init_pose"),
    }

    if args.init_motion is not None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from export_onnx_gpc import load_init_states
        meta["init_states"] = load_init_states(args.init_motion, args.num_init_states)

    # Task-specific config from env yaml — useful to the demo for marker setup.
    if env_name == "task_location":
        meta["task_cfg"] = {
            "tar_speed": env_cfg.get("tar_speed", 1.0),
            "tar_dist_min": env_cfg.get("tar_dist_min", 1.0),
            "tar_dist_max": env_cfg.get("tar_dist_max", 10.0),
            "tar_change_time_min": env_cfg.get("tar_change_time_min", 5.0),
            "tar_change_time_max": env_cfg.get("tar_change_time_max", 10.0),
            "dist_threshold": env_cfg.get("dist_threshold", 0.5),
        }
    elif env_name == "task_steering":
        meta["task_cfg"] = {
            "tar_speed_min": env_cfg.get("tar_speed_min", 0.5),
            "tar_speed_max": env_cfg.get("tar_speed_max", 5.0),
            "tar_change_time_min": env_cfg.get("tar_change_time_min", 4.0),
            "tar_change_time_max": env_cfg.get("tar_change_time_max", 7.0),
            "rand_face_dir": bool(env_cfg.get("rand_face_dir", False)),
        }
    elif env_name == "task_dodgeball":
        meta["task_cfg"] = {
            "num_projectiles": int(env_cfg.get("num_projectiles", 1)),
            "proj_target_body": env_cfg.get("proj_target_body", "torso"),
            "proj_dist_min": env_cfg.get("proj_dist_min", 8.0),
            "proj_dist_max": env_cfg.get("proj_dist_max", 10.0),
            "proj_speed_min": env_cfg.get("proj_speed_min", 12.0),
            "proj_speed_max": env_cfg.get("proj_speed_max", 15.0),
            "proj_trigger_time_min": env_cfg.get("proj_trigger_time_min", 1.0),
            "proj_trigger_time_max": env_cfg.get("proj_trigger_time_max", 4.0),
        }

    # Bake MJCF
    mjcf_path = env_cfg["char_file"]
    with open(mjcf_path) as f:
        meta["mjcf_xml"] = f.read()
    print(f"Baked MJCF from {mjcf_path} ({len(meta['mjcf_xml'])} chars)")

    import onnx
    model = onnx.load(args.output)

    # Single sentinel blob (web demo scans raw bytes for it because ORT-Web
    # doesn't expose metadata via JS), plus per-key entries for tooling.
    config_json = json.dumps(meta, separators=(",", ":"))
    model.metadata_props.append(onnx.StringStringEntryProto(key="mimickit_config", value=config_json))
    for key, value in meta.items():
        if key == "mjcf_xml":
            continue
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=json.dumps(value)))

    onnx.save(model, args.output, save_as_external_data=False)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Final size: {size_mb:.2f} MB")

    print("\nMetadata summary:")
    for k in sorted(meta.keys()):
        v = meta[k]
        if isinstance(v, list) and len(v) > 5:
            print(f"  {k}: [{v[0]}, ... ({len(v)} items)]")
        elif isinstance(v, str) and len(v) > 80:
            print(f"  {k}: <{len(v)} chars>")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
