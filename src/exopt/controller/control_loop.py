"""Control loop script: estimate the gait phase, apply the published torque profile to the drives, stream samples."""

import signal
import time

import jax
import zmq
import zmq.utils.monitor
import numpy as np
from bofus.rkhs import RBFMixture
from einops import rearrange
from jaxtyping import Float

from exopt import link
from exopt.controller.drives_md80 import MAX_TORQUE, Drives
from exopt.controller.gait_estimation import PhaseEstimator

PERIODIC = (True,)  # a profile's one input, the gait phase, wraps
X_MAX = 1.0  # the profile domain [-X_MAX, X_MAX) spans one gait cycle
X_RANGE = (-X_MAX, X_MAX)
SAMPLING_STEP = 0.01  # [s] control loop period
STILL_SPEED = 0.15  # [rad/s] both legs slower than this count as standing still (velocity noise sd 0.03)
STILL_TIME = 1.0  # [s] standing still before the logged positions are re-zeroed on the standing pose
IDLE_TIMEOUT = 300.0  # [s] with nothing connected before the controller exits
GAIN_RAMP_CYCLES = 2.0  # [gait cycles] ramp of the profile gain between zero and full scale, unless requested
PROFILE_GRID = np.linspace(0.0, 2 * np.pi, 1025)  # [rad] phases a profile is tabulated at, interpolated per tick
MANUAL_FREQUENCY = 1.0  # [Hz] of the diagnosis sinusoid
MANUAL_TIMEOUT = 2.0  # [s] without a diagnosis message before its torque ramps to zero
MANUAL_SLEW = 2 * MAX_TORQUE  # [Nm/s] fastest change of the diagnosis amplitude and offset
LEG_MASKS = dict(left=np.array([1.0, 0.0]), right=np.array([0.0, 1.0]), both=np.array([1.0, 1.0]))


def unit_phase(phase: Float[np.ndarray, "..."]) -> Float[np.ndarray, "..."]:
    """Gait phase [rad] on [0, 2pi) to the profile domain [-X_MAX, X_MAX)."""
    return X_MAX * (np.asarray(phase) / np.pi - 1.0)


def power_assist_torque(peak: float, phase: Float[np.ndarray, "p"]) -> Float[np.ndarray, "p"]:
    """Torque [Nm] in phase with the velocity (position ~ cos(phase)), peaking at `peak` where the position is 0."""
    return -peak * np.sin(phase)


def profile_torque(
    profile: RBFMixture, phase: Float[np.ndarray, "p"], power_assist: float = 0.0, max_torque: float = MAX_TORQUE
) -> Float[np.ndarray, "p"]:
    """Torque [Nm] of a profile at gait phases [rad]: max_torque * tanh(base + mixture).

    The base is the power assist sinusoid of peak `power_assist` before the tanh, so a zero mixture applies it exactly."""
    values = jax.vmap(lambda x: profile(x, X_RANGE, PERIODIC))(rearrange(unit_phase(phase), "p -> p 1"))
    # a peak at max_torque puts the base at ±inf, where the tanh saturates exactly
    with np.errstate(divide="ignore"):
        base = np.arctanh(power_assist_torque(power_assist, phase) / max_torque)
    return max_torque * np.tanh(base + np.asarray(values))


def main() -> None:
    """Stream samples and apply the requested profiles until ctrl-c, or IDLE_TIMEOUT with nothing connected."""
    # a dropped ssh session ends the run like ctrl-c, so the drives are released
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.default_int_handler)
    link.stop_on_interrupt()

    with Drives() as drives:
        samples, profiles = link.controller()
        # connections open to the bound sockets (dashboards, bo-loops), counted from zmq monitors
        monitors = [s.get_monitor_socket(zmq.EVENT_ACCEPTED | zmq.EVENT_DISCONNECTED) for s in (samples, profiles)]
        peers = 0
        estimator = PhaseEstimator(SAMPLING_STEP)
        start = last_tick = next_tick = idle_since = still_since = time.monotonic()
        stage, standing_pose = None, None

        # the requested profile (id None: a release), applied behind a gain ramping between zero and full scale
        requested, applied_id, gain = dict(id=None), None, 0.0
        ramp_cycles, table = GAIN_RAMP_CYCLES, np.zeros_like(PROFILE_GRID)
        # diagnosis: amplitude * sin(2pi f t) + offset on the masked legs, slewed toward the request, zero without one
        manual, manual_at, amplitude, offset, legs_mask, clock = None, -np.inf, 0.0, 0.0, np.zeros(2), 0.0

        def diagnosing() -> bool:
            return manual is not None or amplitude != 0.0 or offset != 0.0

        while True:
            now = time.monotonic()
            for monitor in monitors:
                while monitor.poll(0):
                    event = zmq.utils.monitor.recv_monitor_message(monitor)["event"]
                    peers += 1 if event == zmq.EVENT_ACCEPTED else -1
            if peers:
                idle_since = now
            elif now - idle_since > IDLE_TIMEOUT:
                print(f"nothing connected for {IDLE_TIMEOUT / 60:g} min: exiting")
                break
            raw_position, velocity, measured_torque = drives.read(now - start)
            drives.watch()

            # logged positions are zeroed on the standing pose, re-taken whenever the subject stands still
            if np.any(np.abs(velocity) > STILL_SPEED):
                still_since = now
            if standing_pose is None or now - still_since >= STILL_TIME:
                standing_pose = raw_position

            # calibration starts by itself once strides show up
            estimator.update(now, raw_position, velocity)
            phase = estimator.phase
            previous_stage = stage
            stage = "standing" if not estimator.walking else "running" if phase is not None else "calibrating"
            if stage != previous_stage:
                print(f"running: gait period {2 * np.pi / estimator.omega:.3f} s" if stage == "running" else stage)

            # a diagnosis request releases the profile; a profile request or release ends the diagnosis
            message = None
            while profiles.poll(0):
                message = profiles.recv_json()
            if message is not None and message.get("manual"):
                if not diagnosing():
                    print("diagnosis")
                    clock, legs_mask = 0.0, LEG_MASKS[message["legs"]].copy()
                manual, manual_at, message = message, now, dict(id=None)
            elif message is not None:
                manual = None
            # republished ids are ignored
            if message is not None and message["id"] != requested["id"]:
                requested, ramp_cycles = message, message.get("ramp_cycles", ramp_cycles)
                print(f"profile {message['id']}" if message["id"] else "release")

            # profile torque: zero until calibrated, ramped up on the requested profile while walking, down otherwise
            step, torque = now - last_tick, np.zeros(2)
            if phase is not None:
                # profiles swap only at zero gain
                if gain == 0.0 and requested["id"] not in (None, applied_id):
                    applied_id = requested["id"]
                    table = profile_torque(link.decode_profile(requested), PROFILE_GRID, requested["power_assist"],
                                          min(requested.get("max_torque", MAX_TORQUE), MAX_TORQUE))
                target = float(requested["id"] is not None and requested["id"] == applied_id and stage == "running")
                gain_step = step * estimator.omega / (2 * np.pi) / ramp_cycles
                gain = min(gain + gain_step, target) if gain < target else max(gain - gain_step, target)
                smooth_gain = gain**2 * (3 - 2 * gain)  # smoothstep: torque starts and ends with zero slope
                torque = smooth_gain * np.interp(phase, PROFILE_GRID, table, period=2 * np.pi)

            # the diagnosis torque takes over once the profile is off; a leg switched on or off fades at the same pace
            if diagnosing() and (phase is None or gain == 0.0):
                gain = 0.0
                if manual is not None and now - manual_at > MANUAL_TIMEOUT:
                    print("diagnosis: no requests, ramping down")
                    manual = None
                wanted, limit = manual or dict(amplitude=0.0, offset=0.0), MANUAL_SLEW * step
                amplitude += float(np.clip(wanted["amplitude"] - amplitude, -limit, limit))
                offset += float(np.clip(wanted["offset"] - offset, -limit, limit))
                if manual is not None:
                    legs_mask += np.clip(LEG_MASKS[manual["legs"]] - legs_mask, -limit / MAX_TORQUE, limit / MAX_TORQUE)
                clock += step
                wave = amplitude * np.sin(2 * np.pi * MANUAL_FREQUENCY * clock) + offset
                torque = np.clip(wave * legs_mask, -MAX_TORQUE, MAX_TORQUE)
                if not diagnosing():
                    print("diagnosis off")

            # a fault zeroes the torque: the profile and the diagnosis ramp up again after the recovery
            if drives.faulted:
                gain, amplitude, offset, torque = 0.0, 0.0, 0.0, np.zeros(2)
            last_tick = now
            drives.apply(torque)

            columns = dict(phase=phase, position=raw_position - standing_pose, velocity=velocity, torque=torque,
                           measured_torque=measured_torque)
            samples.send_json(
                dict(time=now - start, stage=stage, profile_id="manual" if diagnosing() else applied_id,
                     gain=gain, drive_fault=drives.faulted)
                | {f"{name}_{leg}": None if values is None else float(values[leg])
                   for name, values in columns.items() for leg in (0, 1)}
            )
            next_tick = max(next_tick + SAMPLING_STEP, time.monotonic())
            time.sleep(max(next_tick - time.monotonic(), 0.0))


if __name__ == "__main__":
    main()
