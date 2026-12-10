"""Scores rollouts from tools/stumble_rollout.py with the stumble metric (tools/stumble_metric.py).

Usage:
    python tools/stumble_report.py --calibration output/stumble/tracker.npz \
        --rollouts adapter=output/stumble/adapter.npz other=output/stumble/other.npz

The thresholds for lurches and jolts are calibrated on the calibration rollout, which should be a policy
that moves naturally, such as a tracker that follows the reference motions.
"""
import argparse

import numpy as np

import stumble_metric


def load(file):
    data = dict(np.load(file))
    dt = float(data.pop("dt"))
    return data, dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--rollouts", nargs="+", required=True, help="name=file.npz")
    args = parser.parse_args()

    calib_data, dt = load(args.calibration)
    thresholds = stumble_metric.calibrate(calib_data, dt)
    print("thresholds: lurch {:.2f} rad/s, jolt {:.2f} m/s^2".format(thresholds["lurch"], thresholds["jolt"]))
    print("{:<28s} {:>9s} {:>6s} | {:>6s} {:>6s} {:>7s} {:>7s} | {:>7s} {:>7s} {:>9s}".format(
        "rollout", "stumb/min", "se", "lurch", "jolt", "misstep", "stutter", "step_s", "step_cv", "falls/min"))
    for rollout in args.rollouts:
        name, file = rollout.split("=")
        data, dt = load(file)
        res = stumble_metric.evaluate(data, dt, thresholds)
        falls = data["fail"].sum() / (data["first"].size * dt / 60.0)
        print("{:<28s} {:9.2f} {:6.2f} | {:6.2f} {:6.2f} {:7.2f} {:7.2f} | {:7.3f} {:7.3f} {:9.2f}".format(
            name, res["stumbles_per_min"], res["stumbles_per_min_se"], res["lurch_per_min"], res["jolt_per_min"],
            res["misstep_per_min"], res["stutter_per_min"], res["step_time_median"], res["step_time_cv"], falls))
    return


if __name__ == "__main__":
    main()
