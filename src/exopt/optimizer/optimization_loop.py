"""bo-loop: propose a torque profile, run it on the controller, record it, repeat."""

from functools import partial
from jaxtyping import Array, Float, Key

import jax
import jax.numpy as jnp
import jax.random as jr

import argparse
import threading
import uuid

import numpy as np

from einops import rearrange
from bofus import acquisition
from bofus.gp import GaussianProcess
from bofus.rkhs import LRange, RBFMixture, distance

from exopt import link
from exopt.controller.control_loop import MAX_TORQUE, PERIODIC, X_MAX, X_RANGE
from exopt.optimizer import experiment
from exopt.optimizer.run_profile import run_profile

MAX_CAPACITY = 1024  # largest history capacity compiled ahead
# torque in phase with the velocity: opposite atoms at the two velocity peaks, 1 rad wide (a sinusoid to 2 %)
POWER_ASSIST = RBFMixture(jnp.full((2, 1), (X_MAX / jnp.pi) ** 2), jnp.array([[0.5], [-0.5]]) * X_MAX,
                          jnp.array([3.0, -3.0]))


def variance_range(settings: experiment.Settings) -> LRange:
    """Atom variances on the profile domain for the settings' lengthscale range (rad of gait phase)."""
    return tuple((lengthscale * X_MAX / np.pi) ** 2 for lengthscale in (settings.min_lengthscale,
                                                                        settings.max_lengthscale))


def missing_seeds(history: list[experiment.Trial], settings: experiment.Settings) -> list[RBFMixture]:
    """The power assist intensities, evenly from 0 to 1, no trial has measured yet (held runs count)."""
    seeds = [POWER_ASSIST._replace(a=intensity * POWER_ASSIST.a) for intensity in np.linspace(0, 1, settings.seeds)]
    measured = lambda seed: any(distance(seed, t.profile, None, X_RANGE, PERIODIC) < 1e-2 for t in history)
    return [seed for seed in seeds if not measured(seed)]


def capacity(trials_count: int) -> int:
    """History length a proposal is padded to: a power of 2, at least 8."""
    return max(8, 1 << (trials_count - 1).bit_length())


def stack(
    key: Key, profiles: list[RBFMixture], losses: list[float], ses: list[float], l_range: LRange
) -> tuple[RBFMixture, Float[Array, "n"], Float[Array, "n"]]:
    """One batched history, nan-padded to a power-of-2 length so proposals recompile only when it doubles.

    Profiles with fewer atoms get prior atoms of zero amplitude, which the acquisition can grow."""
    m = max(p.a.shape[-1] for p in profiles)
    n = capacity(len(profiles))
    padded = [p if p.a.shape[-1] == m else p.pad_to(jr.fold_in(key, i), m, l_range, X_RANGE)
              for i, p in enumerate(profiles)]
    padded += [padded[0]] * (n - len(padded))
    ys = jnp.full(n, jnp.nan).at[: len(losses)].set(jnp.array(losses))
    # an undefined SE counts as noiseless, the fitted nugget still applies
    y_stds = jnp.zeros(n).at[: len(ses)].set(jnp.nan_to_num(jnp.array(ses), nan=0.0, posinf=0.0))
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *padded), ys, y_stds


def best_posterior(surrogate: GaussianProcess) -> dict[str, Float[Array, ""]]:
    """Posterior mean and sd of the observed profile the surrogate believes best, and the mean posterior sd over all."""
    mean, var = surrogate.predict_marginal(surrogate.f)
    sd = jnp.sqrt(var)
    observed = jnp.isfinite(surrogate.y)
    best = jnp.where(observed, mean, jnp.inf).argmin()
    return dict(best_mean=mean[best], best_sd=sd[best], mean_sd=jnp.average(sd, weights=observed))


@partial(jax.jit, static_argnames=("atoms", "raw_samples", "max_restarts", "max_amplitude"))
def propose_next(
    key: Key,
    history: RBFMixture,
    ys: Float[Array, "n"],
    y_stds: Float[Array, "n"],
    l_range: LRange,
    atoms: int = 2,
    raw_samples: int = 1024,
    max_restarts: int = 32,
    max_amplitude: float = 3.0,
) -> tuple[RBFMixture, dict[str, Float[Array, ""]]]:
    """Maximize log-EI over profiles of at least `atoms` atoms; also the posterior summary the stop rule reads."""
    key_pad, key_fit, key_acquisition = jr.split(key, 3)

    # one output per profile, padded so candidates get `atoms` atoms
    if history.a.shape[-1] < atoms:
        history = history.pad_to(key_pad, atoms, l_range, X_RANGE)
    f = jax.tree.map(lambda z: rearrange(z, "n ... -> n 1 ..."), history)
    surrogate = GaussianProcess.fit(key_fit, f, ys, y_std=y_stds, x_range=X_RANGE, periodic=PERIODIC)

    candidate = acquisition.optimize_expected_improvement(
        key_acquisition, surrogate, l_range, (-max_amplitude, max_amplitude), multi_starts=max_restarts, n_probes=raw_samples
    )
    return jax.tree.map(lambda z: z[0, 0], candidate), best_posterior(surrogate)


@jax.jit
def posterior_means(key: Key, history: RBFMixture, ys: Float[Array, "n"], y_stds: Float[Array, "n"]) -> Float[Array, "n"]:
    """Posterior mean loss at each profile of the history, infinite at the padding."""
    f = jax.tree.map(lambda z: rearrange(z, "n ... -> n 1 ..."), history)
    surrogate = GaussianProcess.fit(key, f, ys, y_std=y_stds, x_range=X_RANGE, periodic=PERIODIC)
    mean, _ = surrogate.predict_marginal(surrogate.f)
    return jnp.where(jnp.isfinite(ys), jnp.ravel(mean), jnp.inf)


def fitted(history: list[experiment.Trial], settings: experiment.Settings) -> list[experiment.Trial]:
    """The trials the surrogate learns from: those run on the experiment's power assist and max torque."""
    return [t for t in history if (t.power_assist, t.max_torque) == (settings.power_assist, settings.max_torque)]


def compile_ahead(history: list[experiment.Trial], settings: experiment.Settings) -> None:
    """Compile the proposal for each coming history capacity, so none stalls the session; jit reuses them."""
    profiles = [t.profile for t in history] or [POWER_ASSIST]
    l_range = variance_range(settings)
    size = capacity(max(len(history) + 1, settings.seeds))
    while size <= MAX_CAPACITY:
        propose_next.lower(
            jr.key(0), *stack(jr.key(0), (profiles * size)[:size], [0.0] * size, [0.0] * size, l_range), l_range,
            atoms=settings.atoms, raw_samples=settings.raw_samples, max_restarts=settings.max_restarts,
            max_amplitude=settings.max_amplitude,
        ).compile()
        size *= 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost", help="controller host (tunnel endpoint)")
    parser.add_argument("--exp-dir", default="experiments/mock", help="folder recording the session, its settings.json")
    args = parser.parse_args()
    # an SE needs 2 gaits; every trial of the folder is scored under the settings it last ran with
    settings = experiment.load_settings(args.exp_dir)
    settings = settings._replace(min_gaits=max(settings.min_gaits, 2))
    settings = settings._replace(max_gaits=max(settings.max_gaits, settings.min_gaits))
    settings = settings._replace(max_torque=min(settings.max_torque, MAX_TORQUE))
    if not abs(settings.power_assist) < settings.max_torque:
        parser.error(f"the power assist must be below the {settings.max_torque:g} Nm max torque")
    experiment.save_settings(args.exp_dir, settings)

    link.stop_on_interrupt()
    samples, profiles = link.driver(args.host)
    try:
        run_session(samples, profiles, args.exp_dir, settings)
    except KeyboardInterrupt:  # while proposing
        link.release(profiles)


def run_session(samples, profiles, exp_dir: str, settings: experiment.Settings) -> None:
    """Propose, run, record, until interrupted or the controller is gone; an unfinished trial isn't saved."""
    # compiled while the seeds run (they need no surrogate)
    threading.Thread(target=compile_ahead, args=(fitted(experiment.load(exp_dir), settings), settings), daemon=True).start()
    while True:
        everything = experiment.load(exp_dir)
        history = fitted(everything, settings)

        # the next unmeasured power assist seed, then the BO proposal with the best posterior
        if seeds := missing_seeds(history, settings):
            profile, best = seeds[0], {}
        else:
            key_pad, key_proposal = jr.split(jr.fold_in(jr.key(settings.seed), len(history)))
            l_range = variance_range(settings)
            profile, best = propose_next(
                key_proposal,
                *stack(key_pad, [t.profile for t in history], [t.loss for t in history], [t.se for t in history],
                       l_range),
                l_range, atoms=settings.atoms, raw_samples=settings.raw_samples, max_restarts=settings.max_restarts,
                max_amplitude=settings.max_amplitude,
            )
            best = {k: float(v) for k, v in best.items()}

        # a fresh id per publish, so the controller never mistakes it for a stale profile
        index = max((t.index for t in everything), default=0) + 1
        payload = link.encode_profile(profile) | dict(
            id=f"{index}-{uuid.uuid4().hex[:6]}", ramp_cycles=settings.ramp_cycles,
            power_assist=settings.power_assist, max_torque=settings.max_torque, stop_rule=best)
        experiment.save_current(exp_dir, payload)
        segment, reason = run_profile(samples, profiles, payload, settings)
        if reason is None:
            return
        trial = experiment.save(exp_dir, index, profile, segment, settings, settings.power_assist, settings.max_torque)
        best_loss = np.nanmin([t.loss for t in history] + [trial.loss])
        print(f"trial {index}: {trial.gaits} valid gaits ({reason}), "
              f"loss {trial.loss:.4f} ± {trial.se:.4f} (best {best_loss:.4f})")


if __name__ == "__main__":
    main()
