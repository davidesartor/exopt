"""hold: run one profile until interrupted, saved as a trial of the experiment."""

import argparse
import uuid

import jax.numpy as jnp
import jax.random as jr
from bofus.rkhs import RBFMixture

from exopt import link
from exopt.optimizer import experiment
from exopt.optimizer.optimization_loop import POWER_ASSIST, fitted, posterior_means, stack, variance_range
from exopt.optimizer.run_profile import run_profile

NO_OFFSET = RBFMixture(jnp.ones((1, 1)), jnp.zeros((1, 1)), jnp.zeros(1))


def held_profile(exp_dir: str, choice: str, trial: int | None = None) -> tuple[RBFMixture, float, float, int | None]:
    """The profile a held run holds, its power assist peak and max torque, and the trial it repeats (if any)."""
    settings = experiment.load_settings(exp_dir)
    if choice == "off":
        return NO_OFFSET, 0.0, settings.max_torque, None
    if choice == "assist":
        return POWER_ASSIST, 0.0, settings.max_torque, None
    history = experiment.load(exp_dir)
    if choice == "best":
        # the trial whose profile has the lowest posterior mean loss
        history, key = fitted(history, settings), jr.key(settings.seed)
        stacked = stack(key, [t.profile for t in history], [t.loss for t in history], [t.se for t in history],
                        variance_range(settings))
        repeated = history[int(posterior_means(key, *stacked).argmin())]
    else:
        repeated = next(t for t in history if t.index == trial)
    return repeated.profile, repeated.power_assist, repeated.max_torque, repeated.index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost", help="controller host (tunnel endpoint)")
    parser.add_argument("--exp-dir", default="experiments/mock", help="the experiment's folder")
    parser.add_argument("--profile", choices=("off", "assist", "best", "trial"), required=True,
                        help="no torque, the power assist, the best trial's profile, or --trial's")
    parser.add_argument("--trial", type=int, help="the trial --profile trial repeats")
    parser.add_argument("--label", default="", help="note recorded with the trial")
    args = parser.parse_args()
    settings = experiment.load_settings(args.exp_dir)
    profile, power_assist, max_torque, repeats = held_profile(args.exp_dir, args.profile, args.trial)

    link.stop_on_interrupt()

    index = max((t.index for t in experiment.load(args.exp_dir)), default=0) + 1
    held = dict(choice=args.profile, repeats=repeats, label=args.label.strip())
    payload = link.encode_profile(profile) | held | dict(
        id=f"{index}-{uuid.uuid4().hex[:6]}", ramp_cycles=settings.ramp_cycles, power_assist=power_assist,
        max_torque=max_torque, stop_rule=None)
    experiment.save_current(args.exp_dir, payload)
    samples, profiles = link.driver(args.host)
    segment, _ = run_profile(samples, profiles, payload, settings)

    gaits = len(experiment.gait_slices(experiment.columns(segment), settings)) if segment else 0
    if gaits < 2:
        print(f"Not saved: {gaits} valid gaits, a trial needs 2.")
        return
    experiment.save(args.exp_dir, index, profile, segment, settings, power_assist, max_torque, held)
    print(f"Saved as trial {index} ({gaits} valid gaits).")


if __name__ == "__main__":
    main()
