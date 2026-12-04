from typing import NamedTuple
from functools import lru_cache
from pathlib import Path
import json
import math
import time

import numpy as np
from bofus.rkhs import RBFMixture

from exopt.controller.drives_md80 import MAX_TORQUE
from exopt.link import decode_profile, encode_profile

STREAM = "stream.jsonl"  # every sample while the experiment is open: {"keys": [...]} headers, then value rows
STREAM_DECIMALS = 5  # of the recorded values
STREAM_FLUSH = 1.0  # [s] between writes of the recorded samples, so a crash loses little


class Settings(NamedTuple):
    """An experiment's settings, recorded in <exp_dir>/settings.json."""

    atoms: int = 4
    min_gaits: int = 10
    max_gaits: int = 20
    beta: float = 5.0
    stop_z: float = 1.96
    min_period: float = 0.5
    max_period: float = 3.0
    min_swing: float = 0.2
    warmup: int = 100
    ramp_cycles: float = 2.0
    min_lengthscale: float = round(float(np.pi * 0.1), 3)
    max_lengthscale: float = round(float(np.pi * np.sqrt(0.6)), 3)
    seed: int = 42
    raw_samples: int = 1024
    max_restarts: int = 32
    power_assist: float = 0.0
    max_torque: float = MAX_TORQUE
    max_amplitude: float = 3.0
    seeds: int = 3
    min_coverage: float = 0.95


DEFAULT = Settings()
SETTINGS_HELP = dict(  # (label, hint) per setting, for the dashboard form
    atoms=("Atoms per profile", "RBF bumps summed into one torque profile"),
    min_gaits=("Min valid gaits per profile", "at least 2, for a standard error"),
    max_gaits=("Max valid gaits per profile", None),
    beta=("Resistive power weight", "negative power counts this many times in the loss"),
    stop_z=("Stop rule z", "a profile stops once its loss - z SE is above the best's mean + z sd"),
    min_period=("Shortest valid gait (s)", None),
    max_period=("Longest valid gait (s)", None),
    min_swing=("Min leg swing (rad)", "position range both legs cover in a valid gait"),
    warmup=("Warm-up samples", "dropped after each ramp up, at 100 Hz"),
    ramp_cycles=("Torque ramp (gait cycles)", "ramp up and down between profiles"),
    min_lengthscale=("Narrowest atom (rad)", "atom lengthscale in gait phase, 2π a cycle"),
    max_lengthscale=("Widest atom (rad)", None),
    seed=("Seed", "search starts"),
    raw_samples=("Acquisition probes", "random candidates scored before refining"),
    max_restarts=("Acquisition restarts", "candidates refined by gradient ascent"),
    power_assist=("Power assist peak (Nm)", "profiles are offsets from torque in phase with the velocity, this peak"),
    max_torque=("Max torque (Nm)", f"profiles saturate here, at most the drives' {MAX_TORQUE:g}"),
    max_amplitude=("Max atom amplitude", "before the tanh: 3 saturates it"),
    seeds=("Power assist seeds", "intensities from 0 to 1 measured before optimizing"),
    min_coverage=("Min gait phase coverage", "fraction of a cycle a valid gait spans, so cut ones are left out"),
)


def save_settings(exp_dir: str, settings: Settings) -> None:
    path = Path(exp_dir) / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings._asdict(), indent=1))


def load_settings(exp_dir: str) -> Settings:
    """The folder's settings, the defaults if it has none yet."""
    path = Path(exp_dir) / "settings.json"
    return Settings(**json.loads(path.read_text())) if path.exists() else DEFAULT


def penalized_power(samples: dict, beta: float = DEFAULT.beta) -> np.ndarray:
    """Assistance power per sample, averaged over legs, negative power weighted by beta."""
    power = np.stack(
        [np.asarray(samples[f"torque_{leg}"]) * np.asarray(samples[f"velocity_{leg}"])
         for leg in (0, 1)]
    )
    return np.where(power < 0, beta * power, power).mean(0)


def columns(samples: list[dict]) -> dict[str, np.ndarray]:
    """Numeric sample fields as arrays, missing values as NaN."""
    if not samples:
        return {}
    keys = [k for k in samples[0] if k not in ("stage", "profile_id")]
    return {k: np.array([np.nan if s[k] is None else s[k] for s in samples], dtype=float) for k in keys}


def gait_slices(samples: dict, settings: Settings = DEFAULT) -> list[slice]:
    """The valid gaits: spans between wraps of leg 0's phase covering a full cycle in the period range, legs swinging,
    drives never faulted."""
    phase, time = np.asarray(samples["phase_0"], float), np.asarray(samples["time"], float)
    fault = np.asarray(samples.get("drive_fault", np.zeros_like(time)), float) > 0
    cuts = [0, *(np.flatnonzero(np.diff(phase) < -np.pi) + 1), len(phase)]

    def valid(gait: slice) -> bool:
        if gait.stop - gait.start < 2:
            return False
        swing = min(np.ptp(np.asarray(samples[f"position_{leg}"][gait], float)) for leg in (0, 1))
        period = time[gait.stop - 1] - time[gait.start]
        return bool(not fault[gait].any() and np.ptp(phase[gait]) >= settings.min_coverage * 2 * np.pi and settings.min_period <= period <= settings.max_period
                    and swing >= settings.min_swing)

    return [gait for gait in map(slice, cuts[:-1], cuts[1:]) if valid(gait)]


def gait_estimate(samples: dict, settings: Settings = DEFAULT) -> tuple[float, float, int]:
    """Loss over the valid gaits (minus their mean penalized power), its SE, and how many there are.

    The SE is the spread of the per-gait losses over sqrt(gaits): gaits are the independent units, samples within one
    are not. Both are NaN under 2 valid gaits."""
    power, gaits = penalized_power(samples, settings.beta), gait_slices(samples, settings)
    if len(gaits) < 2:
        return math.nan, math.nan, len(gaits)
    per_gait = np.array([-power[gait].mean() for gait in gaits])
    loss = -float(np.concatenate([power[gait] for gait in gaits]).mean())
    return loss, float(per_gait.std(ddof=1) / np.sqrt(len(gaits))), len(gaits)


def pessimistic_best(rule: dict, z: float) -> float:
    """Upper end of the best observed profile's posterior interval."""
    return rule["best_mean"] + z * rule["best_sd"]


def stop_reason(loss: float, se: float, gaits: int, rule: dict, settings: Settings) -> str | None:
    """Why a segment of `gaits` valid gaits, with this loss and SE, stops now, if it does.

    Between min_gaits and max_gaits it stops as a power assist seed (no surrogate posterior in the rule), once even its
    optimistic loss is worse than the best's pessimistic posterior mean, or once its SE is below the mean posterior sd
    at the observed profiles.
    """
    if gaits >= settings.max_gaits:
        return "max gaits"
    if gaits < settings.min_gaits:
        return None
    if "best_mean" not in rule:
        return "seed"
    if loss - settings.stop_z * se > pessimistic_best(rule, settings.stop_z):
        return "worse than best"
    if se < rule["mean_sd"]:
        return "precise enough"
    return None


class Trial(NamedTuple):
    """A recorded trial and its gait_estimate: loss, its SE from gait to gait, and the valid gaits.

    Profiles run as offsets from power_assist, saturating at max_torque. A held run's trial has held = {choice, repeats, label}."""

    index: int
    profile: RBFMixture
    samples: dict[str, np.ndarray]
    settings: Settings
    power_assist: float
    max_torque: float
    held: dict | None
    loss: float
    se: float
    gaits: int


def best_trial(history: list[Trial]) -> Trial | None:
    """The trial of lowest measured loss."""
    return min(history, key=lambda t: np.nan_to_num(t.loss, nan=np.inf), default=None)


def scored_segment(samples: list[dict], settings: Settings) -> list[dict]:
    """The part of a profile's samples a trial scores: after the warm-up, up to the last gait's end."""
    segment = samples[settings.warmup:]
    phases = [s["phase_0"] for s in segment]
    wraps = [k for k in range(1, len(phases))
             if None not in (phases[k - 1], phases[k]) and phases[k] - phases[k - 1] < -np.pi]
    return segment[:wraps[-1]] if wraps else []


def save(exp_dir: str, index: int, profile: RBFMixture, samples: list[dict], settings: Settings,
         power_assist: float, max_torque: float, held: dict | None = None) -> Trial:
    """Record a trial's profile, its power assist and max torque, and its samples, stored column-wise."""
    columns = {c: [s[c] for s in samples] for c in samples[0]}
    path = Path(exp_dir) / "data" / f"trial{index}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(encode_profile(profile) | dict(power_assist=power_assist, max_torque=max_torque, held=held, samples=columns)))
    arrays = {c: np.asarray(v) for c, v in columns.items()}
    return Trial(index, profile, arrays, settings, power_assist, max_torque, held, *gait_estimate(arrays, settings))


def save_current(exp_dir: str, payload: dict) -> None:
    """Record the profile being run right now (read by the dashboard)."""
    path = Path(exp_dir) / "data" / "current.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def load_current(exp_dir: str) -> dict | None:
    """The profile being run right now, if any."""
    path = Path(exp_dir) / "data" / "current.json"
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


@lru_cache(maxsize=1024)
def _read(path: Path, mtime: float, settings: Settings) -> Trial:
    record = json.loads(path.read_text())
    samples = {c: np.asarray(v) for c, v in record["samples"].items()}
    index = int(path.stem.removeprefix("trial"))
    return Trial(index, decode_profile(record), samples, settings, float(record["power_assist"]),
                 float(record.get("max_torque", MAX_TORQUE)), record.get("held"),
                 *gait_estimate(samples, settings))


class StreamLog:
    """Appends samples to an experiment's stream file, as value rows under a header of their keys."""

    def __init__(self):
        self.path, self.out, self.keys, self.flushed = None, None, None, 0.0

    def write(self, path: Path | None, sample: dict) -> None:
        # a new path (or none) closes the old file and starts a new header
        if path != self.path:
            if self.out is not None:
                self.out.close()
            self.path, self.keys, self.out = path, None, None
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                self.out = path.open("a")
        if self.out is None:
            return
        if list(sample) != self.keys:
            self.keys = list(sample)
            self.out.write(json.dumps(dict(keys=self.keys)) + "\n")
        self.out.write(json.dumps([round(v, STREAM_DECIMALS) if isinstance(v, float) else v
                                   for v in sample.values()]) + "\n")
        if time.monotonic() - self.flushed > STREAM_FLUSH:
            self.out.flush()
            self.flushed = time.monotonic()


def load_stream(exp_dir: str, max_rows: int) -> dict[str, np.ndarray]:
    """The experiment's samples, thinned to at most max_rows (stage and profile_id as object arrays)."""
    try:
        lines = (Path(exp_dir) / "data" / STREAM).read_text().splitlines()
    except OSError:
        return {}
    stride = max(1, math.ceil(len(lines) / max_rows))
    keys, rows = None, []
    for number, line in enumerate(lines):
        is_header = line.startswith("{")
        if not is_header and number % stride:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:  # a line cut short by a crash
            continue
        if is_header and "keys" in record:
            keys = record["keys"]
        elif not is_header and keys is not None:
            rows.append(dict(zip(keys, record)))
    if not rows:
        return {}
    objects = {k: np.array([r.get(k) for r in rows], dtype=object) for k in ("stage", "profile_id")}
    return columns(rows) | objects


def load(exp_dir: str) -> list[Trial]:
    """All trials in the folder, in index order, under its settings (cached until a file changes)."""
    paths, settings = (Path(exp_dir) / "data").glob("trial*.json"), load_settings(exp_dir)
    trials = [_read(p, p.stat().st_mtime, settings) for p in paths]
    return sorted(trials, key=lambda t: t.index)
