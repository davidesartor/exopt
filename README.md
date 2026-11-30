# exopt

Bayesian optimization of exoskeleton torque profiles: the controller on the Pi streams samples over ZMQ, `bo-loop` proposes profiles and records trials.

Double-click `start.command` (macOS) or `start.desktop` (linux; first time right-click → Allow Launching) for the dashboard, pick a connection and Connect. Connections are edited by hand in `~/.config/exopt/pi.json`, one per network or device: `{"connections": [{"name": ..., "address": ..., "password": ...}]}`. For example:

| connection | this computer | Pi address |
| --- | --- | --- |
| eduroam | on the lab wifi with the Pi | its IP there (`hostname -I` on the Pi; `.local` names don't resolve on eduroam) |
| exo-pi hotspot | joined to the Pi's own wifi `exo-pi` (it comes up when the lab wifi is out of range) | `10.42.0.1` |
| mock | anywhere: simulated legs run on this computer, no Pi | `mock` |

To move the Pi between the lab wifi and its hotspot, run `sudo nmcli con up exo-hotspot` (or `down`) on it, then connect with the other network's connection. On each connect the dashboard copies this computer's `src/`, `pyproject.toml` and `uv.lock` to the Pi as they are (committed or not; no git or internet involved) and runs the controller there.

Diagnose (under Start experiment) drives the legs by hand, calibrated gait or not: no torque, a 1 Hz sinusoid or a constant torque, one at a time with its slider (finer near zero), on the left, right or both legs, with the live signals and each leg's commanded against measured torque. It changes by at most 26 Nm/s and goes to zero on Stop, a drive fault, or 2 s without the dashboard.

```bash
scripts/pi-setup.sh <hotspot password>              # once on the Pi: hostname, hotspot
uv run --group optimizer start [<dir>]              # dashboard
uv run --group optimizer bo-loop --exp-dir <dir>    # optimization alone, against a running controller
uv run --group controller src/exopt/control_loop.py # on the Pi, by hand
```

| module | side | what |
| --- | --- | --- |
| `control_loop`, `gait_estimation`, `drives_md80` | Pi | control loop, gait phase estimator, MD80 drives |
| `drives_mock` | laptop | simulated drives swapped in for pyCandle when a connection's address is `mock` |
| `streams` | both | the ZMQ sample and profile streams |
| `raspberrypi` | laptop | saved connections and ssh tunnel to the Pi, this computer's code copied to it |
| `optimization_loop`, `experiment` | laptop | optimization and held runs, settings and trial files |
| `dashboard`, `figures`, `web/` | laptop | live page, plots |
