"""The ZMQ link between the controller (Pi) and the laptop: samples one way, profile requests the other."""

import os
import signal

import jax.numpy as jnp
import zmq
from bofus.rkhs import RBFMixture

SAMPLE_PORT = 5555  # controller PUB -> laptop SUB, one JSON dict per control step
PROFILE_PORT = 5556  # laptop PUB -> controller SUB, one JSON dict per profile request or release
STALL = 10.0  # [s] without samples: the controller is gone


def stop_on_interrupt() -> None:
    """Make ctrl-c raise KeyboardInterrupt even if started ignoring it (a background job), and ctrl-break on Windows,
    which is how the dashboard stops its child processes there."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, signal.default_int_handler)


def heartbeat(socket: zmq.Socket) -> zmq.Socket:
    """Drop a peer that vanished without closing (wifi, a dead tunnel), so the link reconnects."""
    socket.setsockopt(zmq.HEARTBEAT_IVL, 1000)
    socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, 3000)
    return socket


def controller() -> tuple[zmq.Socket, zmq.Socket]:
    """Controller side: bind a PUB for samples out and a SUB for profile updates in."""
    ctx = zmq.Context.instance()
    samples, profiles = heartbeat(ctx.socket(zmq.PUB)), heartbeat(ctx.socket(zmq.SUB))
    samples.bind(f"tcp://*:{SAMPLE_PORT}")
    profiles.bind(f"tcp://*:{PROFILE_PORT}")
    profiles.setsockopt_string(zmq.SUBSCRIBE, "")
    return samples, profiles


def driver(host: str = "localhost") -> tuple[zmq.Socket, zmq.Socket]:
    """Laptop side: connect a SUB for samples in and a PUB for profiles out (the Pi's ports forwarded here)."""
    ctx = zmq.Context.instance()
    samples, profiles = heartbeat(ctx.socket(zmq.SUB)), heartbeat(ctx.socket(zmq.PUB))
    samples.connect(f"tcp://{host}:{SAMPLE_PORT}")
    samples.setsockopt_string(zmq.SUBSCRIBE, "")
    profiles.connect(f"tcp://{host}:{PROFILE_PORT}")
    return samples, profiles


def release(profiles: zmq.Socket) -> None:
    """Ask the controller to ramp the applied profile down to zero torque."""
    profiles.send_json(dict(id=None))


def encode_profile(profile: RBFMixture) -> dict:
    return {k: v.tolist() for k, v in profile._asdict().items()}


def decode_profile(payload: dict) -> RBFMixture:
    return RBFMixture(*(jnp.asarray(payload[k], dtype=float) for k in RBFMixture._fields))
