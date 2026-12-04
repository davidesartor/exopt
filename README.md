# exopt

Bayesian optimization of exoskeleton torque profiles. The **Pi** runs the controller; the **laptop** runs a dashboard
that tries profiles while the subject walks and learns which assists best.

## Getting started

1. **Launch** — double-click `start.command` (macOS), `start.bat` (Windows) or `start.desktop` (linux).
2. **Connect** — add a connection on the start page and hit Connect. The laptop's code is copied to the Pi and the
   controller starts there.
3. **Experiment** — name it, have the subject walk, then *Start optimization* (or *Run a profile* to hold one).
   Each profile is saved as a trial in `experiments/<date>-<name>/`.

| Pi address | when |
| --- | --- |
| lab IP (`hostname -I` on the Pi) | same wifi as the Pi |
| `10.42.0.1` | on the Pi's hotspot `exo-pi` |
| `10.43.0.1` | ethernet cable to the Pi |
| `mock` | no Pi: simulated legs |

New Pi: run `./pi-setup.sh <hotspot password>` once and reboot.

## Code map

```
Pi                         ZMQ (link.py)        laptop
controller/control_loop   ── samples ──▶   optimizer/  (bo-loop, hold)
                          ◀── profiles ──  dashboard/  (the page; starts the optimizer)
```

| | |
| --- | --- |
| `link.py` | ports and profile encoding, shared by both sides |
| **controller/** | |
| `control_loop.py` | 100 Hz loop: gait phase → torque from the profile → drives; streams samples |
| `gait_estimation.py` | gait phase per leg (adaptive oscillators) |
| `drives_md80.py` · `drives_mock.py` | the real drives · simulated legs |
| **optimizer/** | |
| `experiment.py` | settings, loss, gait slicing, stop rule, trial files |
| `optimization_loop.py` | GP model, acquisition, session loop (`bo-loop`) |
| `run_profile.py` · `hold.py` | run one profile · hold one until stopped (`hold`) |
| **dashboard/** | |
| `app.py` · `figures.py` | the page · its plots |
| `setup_connection.py` | saved connections, ssh tunnel, code copy, mock |

## Command line

```bash
uv run --group dashboard start                                     # dashboard
uv run bo-loop --exp-dir <dir>                                     # optimization
uv run hold --exp-dir <dir> --profile best                         # hold a profile
uv run --group controller python -m exopt.controller.control_loop  # controller (Pi)
```
