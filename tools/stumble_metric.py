# Stumble metric for locomotion rollouts.
#
# A rollout is described by per-step signals of shape [num_envs, num_steps]. Four kinds of events are detected:
#   lurch:  the trunk's roll/pitch rate (horizontal part of the root's angular velocity) exceeds a threshold
#   jolt:   the root's horizontal acceleration exceeds a threshold
#   misstep: the same foot touches down twice in a row (the gait loses its left/right alternation)
#   stutter: the time between consecutive touchdowns is far from the typical step time of that rollout
# The lurch and jolt thresholds are calibrated on reference rollouts (a tracker following motion clips), as a high
# percentile of each signal, so that natural motions rarely exceed them. Events of any kind that are within
# merge_time of each other count as one stumble. Steps right after an episode starts, or right after the commanded
# direction or speed changes, are ignored.
import numpy as np

DEFAULTS = dict(
    contact_height=0.0646,   # foot is down when its height is below this (m)
    contact_hyst=0.02,       # and up again when it is above contact_height + contact_hyst
    calib_percentile=99.9,
    merge_time=0.5,          # s
    ignore_after_start=0.5,  # s
    ignore_after_cmd=1.0,    # s
    stutter_lo=0.45,         # step time below stutter_lo * median, or above stutter_hi * median
    stutter_hi=2.0,
    smooth=3,                # frames of moving average applied to the lurch and jolt signals
)


def _smooth(x, k):
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="edge")
    c = np.cumsum(np.pad(xp, ((0, 0), (1, 0))), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def calc_signals(data, dt, cfg=DEFAULTS):
    # data: dict of numpy arrays with a leading [num_envs, num_steps]
    #   root_vel [..., 3], root_ang_vel [..., 3], foot_h [..., num_feet], first [...] (bool, first step of an episode)
    #   cmd [..., k] (optional, the task command, a change in the command starts an ignored interval)
    first = data["first"].astype(bool)
    n, T = first.shape

    lurch = np.linalg.norm(data["root_ang_vel"][..., 0:2], axis=-1)
    vel = data["root_vel"][..., 0:2]
    acc = np.zeros_like(vel)
    acc[:, 1:] = (vel[:, 1:] - vel[:, :-1]) / dt
    acc[first] = 0.0
    jolt = np.linalg.norm(acc, axis=-1)
    lurch = _smooth(lurch, cfg["smooth"])
    jolt = _smooth(jolt, cfg["smooth"])

    # steps since the episode started, and since the command last changed
    step_idx = np.arange(T)[None, :]
    last_first = np.maximum.accumulate(np.where(first, step_idx, 0), axis=1)
    since_start = (step_idx - last_first) * dt
    valid = since_start >= cfg["ignore_after_start"]
    if "cmd" in data:
        cmd = data["cmd"]
        changed = np.zeros([n, T], dtype=bool)
        changed[:, 1:] = np.linalg.norm(cmd[:, 1:] - cmd[:, :-1], axis=-1) > 1e-4
        changed |= first
        last_change = np.maximum.accumulate(np.where(changed, step_idx, 0), axis=1)
        valid &= (step_idx - last_change) * dt >= cfg["ignore_after_cmd"]

    # foot contacts with hysteresis
    foot_h = data["foot_h"]
    num_feet = foot_h.shape[-1]
    down = np.zeros([n, T, num_feet], dtype=bool)
    lo = cfg["contact_height"]
    hi = lo + cfg["contact_hyst"]
    state = foot_h[:, 0] < hi
    for t in range(T):
        h = foot_h[:, t]
        state = np.where(h < lo, True, np.where(h > hi, False, state))
        if t > 0:
            # an episode boundary restarts the contact state
            state = np.where(first[:, t, None], h < hi, state)
        down[:, t] = state
    touch = np.zeros_like(down)
    touch[:, 1:] = down[:, 1:] & ~down[:, :-1]
    touch[first] = False

    return dict(lurch=lurch, jolt=jolt, valid=valid, first=first, touch=touch, down=down)


def calibrate(data, dt, cfg=DEFAULTS):
    sig = calc_signals(data, dt, cfg)
    v = sig["valid"]
    p = cfg["calib_percentile"]
    return dict(lurch=float(np.percentile(sig["lurch"][v], p)), jolt=float(np.percentile(sig["jolt"][v], p)))


def _gait_events(sig, dt, cfg):
    # returns boolean arrays [n, T] of missteps and stutters, placed at the touchdown where they are detected
    touch = sig["touch"]; first = sig["first"]
    n, T, F = touch.shape
    misstep = np.zeros([n, T], dtype=bool)
    stutter = np.zeros([n, T], dtype=bool)
    step_times = []
    for e in range(n):
        ts, fs = np.nonzero(touch[e])
        if len(ts) < 2:
            continue
        order = np.argsort(ts, kind="stable")
        ts = ts[order]; fs = fs[order]
        ep = np.cumsum(first[e])[ts]
        same_ep = ep[1:] == ep[:-1]
        gap = (ts[1:] - ts[:-1]) * dt
        same_foot = fs[1:] == fs[:-1]
        simultaneous = gap == 0.0   # both feet land on the same frame (a hop), not a misstep
        misstep[e, ts[1:][same_ep & same_foot & ~simultaneous]] = True
        g = gap[same_ep & ~simultaneous]
        if len(g) >= 4:
            med = np.median(g)
            bad = same_ep & ~simultaneous & ((gap < cfg["stutter_lo"] * med) | (gap > cfg["stutter_hi"] * med))
            stutter[e, ts[1:][bad]] = True
            step_times.append(g)
    step_times = np.concatenate(step_times) if len(step_times) > 0 else np.zeros([0])
    return misstep, stutter, step_times


def _count_events(mask, merge_steps):
    # number of events in each row, where exceedances closer than merge_steps are one event
    n, T = mask.shape
    count = np.zeros([n], dtype=np.int64)
    last = np.full([n], -10 ** 9)
    starts = np.zeros([n, T], dtype=bool)
    for t in range(T):
        m = mask[:, t]
        new = m & ((t - last) > merge_steps)
        starts[:, t] = new
        count += new
        last = np.where(m, t, last)
    return count, starts


def evaluate(data, dt, thresholds, cfg=DEFAULTS):
    sig = calc_signals(data, dt, cfg)
    valid = sig["valid"]
    lurch = (sig["lurch"] > thresholds["lurch"]) & valid
    jolt = (sig["jolt"] > thresholds["jolt"]) & valid
    misstep, stutter, step_times = _gait_events(sig, dt, cfg)
    misstep &= valid
    stutter &= valid

    merge_steps = int(round(cfg["merge_time"] / dt))
    minutes = float(np.sum(valid)) * dt / 60.0
    out = dict(minutes=minutes)
    kinds = dict(lurch=lurch, jolt=jolt, misstep=misstep, stutter=stutter)
    for k, m in kinds.items():
        c, _ = _count_events(m, merge_steps)
        out[k + "_per_min"] = float(np.sum(c)) / minutes
    any_mask = lurch | jolt | misstep | stutter
    c, starts = _count_events(any_mask, merge_steps)
    out["stumbles_per_min"] = float(np.sum(c)) / minutes
    # spread across rollouts, as a standard error of the rate
    env_min = np.sum(valid, axis=1) * dt / 60.0
    ok = env_min > 0
    rates = c[ok] / env_min[ok]
    out["stumbles_per_min_se"] = float(np.std(rates) / np.sqrt(max(len(rates), 1)))
    out["step_time_cv"] = float(np.std(step_times) / np.mean(step_times)) if len(step_times) > 1 else float("nan")
    out["step_time_median"] = float(np.median(step_times)) if len(step_times) > 0 else float("nan")
    out["event_starts"] = starts
    out["kinds"] = kinds
    return out
