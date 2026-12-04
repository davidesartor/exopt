"""Run one torque profile on the controller and collect its samples."""

import time

import numpy as np
import zmq

from exopt import link
from exopt.optimizer import experiment


def run_profile(samples: zmq.Socket, profiles: zmq.Socket, payload: dict,
                settings: experiment.Settings) -> tuple[list[dict], str | None]:
    """Run the payload until its stop_rule fires (None: never), ctrl-c, or the controller is gone; then release it.

    Returns the scored segment (experiment.scored_segment) and the stop rule's reason, None if it didn't fire."""
    rule = payload["stop_rule"]
    collected, published_at, heard_at = [], -np.inf, time.monotonic()
    try:
        while True:
            # republished every second against slow-joiner losses: the controller ignores repeats
            if time.monotonic() - published_at > 1.0:
                profiles.send_json(payload)
                published_at = time.monotonic()
            if not samples.poll(100):
                if time.monotonic() - heard_at > link.STALL:
                    raise ConnectionError(f"no samples from the controller for {link.STALL:g} s")
                continue

            # keep only samples of this profile, once ramped up to full gain
            sample = samples.recv_json()
            heard_at = time.monotonic()
            if sample["profile_id"] != payload["id"] or sample["gain"] < 1.0:
                continue
            collected.append(sample)

            # a gait ends where leg 0's phase wraps: check the rule on the scored part up to it
            previous = collected[-2]["phase_0"] if len(collected) > settings.warmup + 1 else None
            if rule is None or None in (previous, sample["phase_0"]) or sample["phase_0"] - previous >= -np.pi:
                continue
            segment = experiment.scored_segment(collected, settings)
            estimate = experiment.gait_estimate(experiment.columns(segment), settings)
            if reason := experiment.stop_reason(*estimate, rule, settings):
                return segment, reason
    except KeyboardInterrupt:
        pass
    except ConnectionError as error:
        print(f"Stopped: {error}")
    finally:
        link.release(profiles)
    return experiment.scored_segment(collected, settings), None
