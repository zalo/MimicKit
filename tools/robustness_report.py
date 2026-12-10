"""Reports how well a policy recovers from falls and disturbances, from rollouts that were recorded with
tools/stumble_rollout.py in environments with fall_init_prob or push_vel_max.

Usage:
    python tools/robustness_report.py --rollouts name=file.npz other=file.npz

For each rollout:
    getup:   (also split by lying face up and face down at the start) share of the episodes that start on the ground where the character is standing at the end,
             and the median time until it first stands
    falls:   number of times per minute that a standing character ends up on the ground
    recover: share of those falls after which the character stands again within recover_time
    land:    recovered falls out of all falls, by the side that the character lands on
    upright: share of the time that the character is standing
"""
import argparse

import numpy as np


def analyze(data, dt, stand_h, down_h, recover_time):
    root_h = data["root_h"]
    first = data["first"].astype(bool)
    n, T = root_h.shape
    recover_steps = int(round(recover_time / dt))

    num_fall_starts = 0
    num_getups = 0
    getup_times = []
    num_falls = 0
    num_recovered = 0
    num_recover_known = 0
    stand_steps = 0
    # get-ups by the side that the character starts on, when the rollout records it
    front_z = data.get("front_z", None)
    side = {"up": [0, 0], "down": [0, 0]}
    # recoveries by the side that the character lands on, half a second after it reaches the ground
    land = {"up": [0, 0], "down": [0, 0]}
    land_steps = int(round(0.5 / dt))

    for e in range(n):
        starts = np.nonzero(first[e])[0].tolist() + [T]
        for k in range(len(starts) - 1):
            h = root_h[e, starts[k]:starts[k + 1]]
            if (len(h) < 2):
                continue
            stand = h >= stand_h
            down = h <= down_h
            stand_steps += int(stand.sum())

            if (down[0]):
                num_fall_starts += 1
                up_ids = np.nonzero(stand)[0]
                if (stand[-1]):
                    num_getups += 1
                if (front_z is not None):
                    s = side["up" if front_z[e, starts[k]] > 0 else "down"]
                    s[0] += 1
                    s[1] += int(stand[-1])
                if (len(up_ids) > 0):
                    getup_times.append(up_ids[0] * dt)

            # a fall is a transition from standing to the ground
            was_standing = False
            for t in range(len(h)):
                if (stand[t]):
                    was_standing = True
                elif (down[t] and was_standing):
                    was_standing = False
                    num_falls += 1
                    if (t + recover_steps < len(h)):
                        num_recover_known += 1
                        recovered = np.any(stand[t:t + recover_steps + 1])
                        num_recovered += int(recovered)
                        if (front_z is not None):
                            l = land["up" if front_z[e, starts[k] + t + land_steps] > 0 else "down"]
                            l[0] += 1
                            l[1] += int(recovered)

    minutes = n * T * dt / 60.0
    res = {
        "fall_starts": num_fall_starts,
        "getup_rate": num_getups / max(num_fall_starts, 1),
        "getup_time": float(np.median(getup_times)) if len(getup_times) > 0 else float("nan"),
        "falls_per_min": num_falls / minutes,
        "recover_rate": num_recovered / max(num_recover_known, 1),
        "recover_known": num_recover_known,
        "upright": stand_steps / float(n * T),
        "land_face_up": land["up"], "land_face_down": land["down"],
        "getup_face_up": side["up"][1] / max(side["up"][0], 1) if front_z is not None else float("nan"),
        "getup_face_down": side["down"][1] / max(side["down"][0], 1) if front_z is not None else float("nan"),
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True, help="name=file.npz")
    parser.add_argument("--stand_height", type=float, default=0.7, help="the character is standing when its root is above this (m)")
    parser.add_argument("--down_height", type=float, default=0.4, help="the character is on the ground when its root is below this (m)")
    parser.add_argument("--recover_time", type=float, default=5.0, help="seconds")
    args = parser.parse_args()

    print("{:<28s} {:>11s} {:>9s} {:>9s} | {:>9s} {:>9s} {:>8s} | {:>8s} {:>9s} | {:>14s} {:>14s}".format(
        "rollout", "fall starts", "getup", "getup_s", "falls/min", "recover", "upright", "face up", "face down", "land up", "land down"))
    for rollout in args.rollouts:
        name, file = rollout.split("=")
        data = dict(np.load(file))
        dt = float(data.pop("dt"))
        res = analyze(data, dt, args.stand_height, args.down_height, args.recover_time)
        print("{:<28s} {:>11d} {:>8.0f}% {:>9.2f} | {:>9.2f} {:>8.0f}% {:>7.0f}% | {:>7.0f}% {:>8.0f}% | {:>14s} {:>14s}".format(
            name, res["fall_starts"], 100 * res["getup_rate"], res["getup_time"], res["falls_per_min"],
            100 * res["recover_rate"], 100 * res["upright"],
            100 * res["getup_face_up"], 100 * res["getup_face_down"],
            "{:d}/{:d}".format(res["land_face_up"][1], res["land_face_up"][0]),
            "{:d}/{:d}".format(res["land_face_down"][1], res["land_face_down"][0])))
    return


if __name__ == "__main__":
    main()
