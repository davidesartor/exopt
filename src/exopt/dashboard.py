"""start: connect to the exo, run an experiment, review any experiment."""

from typing import NamedTuple, cast
from collections import deque
from datetime import datetime
from pathlib import Path
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser

import numpy as np
import plotly.graph_objects as go

from exopt import experiment, optimization_loop, raspberrypi, streams
from exopt.control_loop import MAX_TORQUE, STILL_SPEED
from exopt.figures import (CLICKABLE, LIGHT, LIVE_HEIGHT, LIVE_ROWS, LIVE_STRIDE, LIVE_WINDOW, PAGE_CSS, THEMES, TRIAL, WEB, Palette,
                           break_wraps, cycles, estimate_figure, experiment_figure, live_figure, loss_figure,
                           placeholder, portrait_figure, power_figure, profile_figure, profiles_figure)

BUFFER_SECONDS = 60.0  # [s] of samples kept at full rate
TORQUE_WINDOW = 4.0  # [s] of live torque overlaid on the applied profile
CONTROLLER = "src/exopt/control_loop.py"
REFRESH_MS = 1000  # live band refresh period (1 Hz)
FEED_MS = 1000 / 60  # live traces and segment estimate pulled and drawn at 60 Hz
FEED_POINTS = int((LIVE_WINDOW + 1.0) / 0.01 / LIVE_STRIDE)  # kept per trace by the page
STALE_AFTER = 2.0  # [s] without samples before the stream counts as lost
DIAGNOSIS_REPEAT = 0.25  # [s] between republished diagnosis signals (the controller drops it after 2 s without)
LEG_NAMES = ("left", "right")  # legs 0 and 1: the drives by CAN id
SLIDER_POWER = 3  # torque = MAX_TORQUE * position^3 on the diagnosis sliders: fine steps near zero, the whole range kept
SLIDER_MARKS = (0.5, 2.0, 5.0, MAX_TORQUE)  # [Nm] labelled on the diagnosis sliders


# the browser's setting, for the figures
THEME_JS = """
function(_, current) {
    const theme = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    return theme === current ? dash_clientside.no_update : theme;
}
"""
# the page polls /live-feed itself, one request at a time: a Dash interval drops a late response when the next tick fires
PHASE_TRACES = [2 * row + leg for row, (kind, _) in enumerate(LIVE_ROWS) if kind == "phase" for leg in (0, 1)]
FEED_JS = (WEB / "feed.js").read_text().replace("STRIDE", str(LIVE_STRIDE)).replace("POINTS", str(FEED_POINTS)) \
    .replace("WINDOW", str(LIVE_WINDOW)).replace("PERIOD", str(FEED_MS)).replace("PHASE", str(PHASE_TRACES))


BASIC_SETTINGS = ("seed", "atoms", "power_assist", "beta")  # shown, the rest under Advanced
STOP_WORDS = {"max gaits": "reached the maximum number of gaits", "seed": "power assist seed, minimum reached",
              "worse than best": "clearly worse than the best so far", "precise enough": "measured precisely enough"}


class Status(NamedTuple):
    """What the session is doing: its tone, headline, instruction and the action offered."""

    tone: str  # busy, action, ready, ok, error
    title: str
    detail: str = ""
    action: str | None = None  # id of the action button shown


def run_dashboard(exp_dir: str, port: int, atoms: int):
    from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

    # drain the controller's sample stream into a rolling buffer from a background thread
    stream, profiles = streams.driver_link()
    buffer: deque[dict] = deque(maxlen=int(BUFFER_SECONDS / 0.01))
    received = dict(at=-math.inf)
    # the held run now, if any, and its samples at full torque: tagged in the experiment's stream, saved as a trial
    recording: dict = dict(token=None, payload=None, started=None, samples=[])
    # every sample while an experiment is open, stamped with this computer's clock, to its stream file
    stream_log = experiment.StreamLog()
    stream_file = lambda: Path(run["exp_dir"]) / "data" / experiment.STREAM if run["opened"] else None

    def pump():
        while True:
            sample = cast(dict, stream.recv_json())
            stream_log.write(stream_file(), sample | dict(wall_time=time.time()))
            # a controller restart resets its clock: drop the previous run
            if buffer and sample["time"] < buffer[-1]["time"]:
                buffer.clear()
            buffer.append(sample)
            if recording["payload"] and sample["profile_id"] == recording["payload"]["id"] and sample["gain"] >= 1:
                recording["samples"].append(sample)
            received["at"] = time.monotonic()

    threading.Thread(target=pump, daemon=True).start()

    # the folder and surrogate shown, and the bo-loop launched from the page, if any
    experiments = os.path.dirname(exp_dir) or "."
    # opened: an experiment is open (its folder exp_dir); held: the last held run's outcome; reviewed: last shown
    run = dict(exp_dir=exp_dir, opened=False, process=None, held=None, reviewed=None)
    # the page shown: the landing page, review only, or a live session over a connection
    state: dict = dict(view="landing", tunnel=None, autostart=False, connection=None)
    folders = lambda: sorted((str(d) for d in Path(experiments).glob("*") if (d / "data").is_dir()), reverse=True)
    start_lock = threading.Lock()
    # the diagnosis signal on the legs, republished while on: amplitude of the 1 Hz sinusoid, offset, legs
    diagnosis: dict = dict(on=False, amplitude=0.0, offset=0.0, legs="both")

    tile = lambda label, value, sub: html.Div(className="tile", children=[
        html.Div(label, className="label"), html.Div(value, className="value"), html.Div(sub, className="sub"),
    ])
    graph = lambda id: html.Div(className="card", children=dcc.Graph(id=id, config=dict(displaylogo=False)))
    grid = lambda *ids: html.Div(className="grid", children=[graph(id) for id in ids])
    app = Dash(__name__, title="exopt", update_title=None)
    app.index_string = app.index_string.replace("{%css%}", "{%css%}<style>" + PAGE_CSS + "</style>")
    field = lambda label, control, help=None: html.Div(className="field", children=[
        html.Label(label), control, html.Div(help, className="help") if help is not None else None])
    number = lambda id, value, width, **kw: dcc.Input(id=id, type="number", value=value, style=dict(width=width), **kw)
    defaults = experiment.DEFAULT._replace(atoms=atoms)

    def setting_field(name: str):
        label, hint = experiment.SETTINGS_HELP[name]
        default = getattr(defaults, name)
        step = 1 if isinstance(default, int) else "any"
        return field(label, number(f"exp-{name}", default, "100%", min=0, step=step), hint)
    hide = dict(display="none")
    # rebuilt on each page load, so hand edits of the connections file show up
    landing = lambda saved: html.Div(id="landing", className="landing", children=html.Div(className="card", children=[
        html.H3("Connect to the exoskeleton"),
        html.P(f"Pick the connection for the network this computer is on (saved in {raspberrypi.SETTINGS_FILE})."),
        dcc.RadioItems(id="pi-connection", value=saved[0]["name"] if saved else None, options=[
            dict(label=f"{c['name']}  ({c['address']})", value=c["name"]) for c in saved]),
        html.Div(className="controls", children=[
            html.Button("Connect", id="connect", className="primary", disabled=not saved),
            html.Button("Review finished experiments", id="review-only"),
        ]),
    ]))
    config = html.Div(id="config", className="modal", style=hide, children=[
        html.Div(className="card", children=[
            html.H3("New experiment"),
            html.P("Each experiment gets a folder for its settings, optimization trials and everything the exo recorded. "
                   "An existing name continues that experiment. The defaults are fine for a normal session."),
            html.Div(className="form", children=[
                field("Name", dcc.Input(id="exp-name", list="exp-folders", placeholder="e.g. subject1",
                                        style=dict(width="100%")), html.Span(id="exp-folder")),
                html.Datalist(id="exp-folders"),
                *map(setting_field, BASIC_SETTINGS),
            ]),
            html.Details(className="advanced", children=[
                html.Summary("Advanced"),
                html.Div(className="form", children=[setting_field(name) for name in experiment.Settings._fields
                                                     if name not in BASIC_SETTINGS]),
            ]),
            html.Div(className="controls", style=dict(marginTop="20px"), children=[
                html.Button("Start experiment", id="start", className="primary"), html.Button("Cancel", id="cancel"),
                html.Span(id="exp-note", className="error-text"),
            ]),
        ]),
    ])
    held_config = html.Div(id="held-config", className="modal", style=hide, children=[
        html.Div(className="card", children=[
            html.H3("Run a profile"),
            html.P("The exo holds one profile until Stop (start a metabolic test together with Start here), then the "
                   "run is saved as the experiment's next trial and tagged in its recorded stream. Runs on the "
                   "experiment's power assist (exo off, when it is 0) also inform the optimization."),
            html.Div(className="form", children=[
                field("Profile", dcc.RadioItems(id="held-condition", value="off", options=[
                    dict(label=f" {label}", value=value) for value, label in optimization_loop.HELD_CHOICES.items()]),
                      html.Span(id="held-preview")),
                html.Div(id="held-trial-field", style=hide, children=field(
                    "Trial", dcc.Dropdown(id="held-trial", clearable=False, placeholder="pick a trial"))),
                field("Label", dcc.Input(id="held-label", placeholder="optional, e.g. metabolic pre",
                                         style=dict(width="100%")), "tags the run in the stream"),
            ]),
            html.Div(className="controls", style=dict(marginTop="20px"), children=[
                html.Button("Start", id="held-start", className="primary"),
                html.Button("Cancel", id="held-cancel"),
                html.Span(id="held-note", className="error-text"),
            ]),
        ]),
    ])
    # the controller's terminal, streamed live beside the status
    console = html.Div(className="console", children=[
        html.Div(id="console-summary", className="console-head"),
        html.Div(className="log-scroll", children=html.Pre(id="controller-log", className="log")),
        html.Div(className="controls", children=[
            html.Button("Stop controller", id="controller-stop"),
            html.Span("Sends ctrl-c: the drives are released.", className="hint"),
        ]),
    ])
    status_section = html.Div(id="status", className="status tone-busy", children=[
        html.Div(className="status-row", children=[html.Div(className="hero", children=[
            html.Div(className="hero-text", children=[
                html.Div(id="hero-title", className="title"), html.Div(id="hero-detail", className="detail"),
            ]),
            html.Div(className="actions", children=[
                html.Div(className="stack", children=[
                    html.Button("Start experiment", id="configure", className="primary", style=hide),
                    html.Button("Diagnose", id="diagnose", style=hide),
                ]),
                html.Div(className="stack", children=[
                    html.Button("Start optimization", id="optimize", className="primary", style=hide),
                    html.Button("Run a profile", id="held", className="primary", style=hide),
                    html.Button("Close experiment", id="close-experiment", style=hide),
                ]),
                html.Button("Restart controller", id="controller-start", className="primary", style=hide),
                html.Button("Reconnect", id="reconnect", className="primary", style=hide),
                html.Button("Stop optimization", id="stop", className="danger", style=hide),
            ]),
        ]), console]),
    ])
    # sliders by position, the torque cubic in it; marks and the value shown in Nm
    marks = lambda signs: {0: "0", **{round(sign * (t / MAX_TORQUE) ** (1 / SLIDER_POWER), 4): f"{sign * t:g}"
                                      for t in SLIDER_MARKS for sign in signs}}
    torque_slider = lambda id, low, signs: dcc.Slider(
        id=id, min=low, max=1, step=0.002, value=0, updatemode="drag", marks=marks(signs), allow_direct_input=False)
    diagnosis_panel = html.Div(id="diagnosis-panel", className="card diagnosis", style=hide, children=[
        html.Div(className="form", children=[
            field("Signal", dcc.RadioItems(id="diag-mode", value="off", inline=True, className="segmented", options=[
                dict(label="no torque", value="off"), dict(label="sinusoid 1 Hz", value="sine"),
                dict(label="constant", value="constant")])),
            field("Legs", dcc.RadioItems(id="diag-legs", value="both", inline=True, className="segmented", options=[
                *(dict(label=f"{name} only", value=name) for name in LEG_NAMES), dict(label="both", value="both")])),
        ]),
        html.Div(id="diag-amplitude-field", className="diag-slider", style=hide, children=field(
            ["Amplitude · ", html.B(id="diag-amplitude-nm", children="0.00 Nm")],
            torque_slider("diag-amplitude", 0, (1,)))),
        html.Div(id="diag-offset-field", className="diag-slider", style=hide, children=field(
            ["Torque · ", html.B(id="diag-offset-nm", children="+0.00 Nm")],
            torque_slider("diag-offset", -1, (-1, 1)))),
        html.Div(id="diag-readout", className="tiles"),
        html.Div(className="hint", children=f"At most {MAX_TORQUE:g} Nm, changing by at most {2 * MAX_TORQUE:g} Nm/s: "
                 "a switch of signal or legs fades over. Each signal starts from zero; Stop ramps it to zero."),
    ])
    live_section = html.Div(id="live-section", children=[
        diagnosis_panel,
        html.Div(id="experiment-live", children=[
            html.Div(id="tiles", className="tiles"),
            html.Div(className="grid", children=[html.Div(className="card", children=html.Div(id=id))
                                                 for id in ("now-profile", "segment")]),
        ]),
        html.Div(className="section-head", children=[
            html.H2(f"Leg signals · last {LIVE_WINDOW:g} s"), html.Span(id="live-hint", className="hint"),
        ]),
        # plain divs, plotted by FEED_JS alone: a dcc.Graph replots its own (empty) figure on every relayout
        html.Div(className="grid", children=html.Div(className="card", children=html.Div(id="live"))),
    ])
    review_section = html.Div(id="review", style=hide, children=[
        html.Div(className="section-head", children=[
            html.H2("Results"),
            dcc.Dropdown(id="review-dir", clearable=False, style=dict(width="300px")),
            html.Span(id="review-headline", className="hint"),
        ]),
        grid(*CLICKABLE),
        html.Div(className="section-head", children=[
            html.H2("Trial details"), html.Span(id="summary", className="hint"),
        ]),
        html.Div(className="hint", style=dict(margin="-4px 0 8px"),
                 children="Click a point in “loss per trial” or a line in “profiles tried” to inspect another trial."),
        grid(*(f"trial-{name}" for name in TRIAL)),
        html.Div(className="section-head", children=[
            html.H2("Whole experiment"),
            html.Span("leg signals, shaded by trial and by the transitions between them", className="hint"),
        ]),
        grid("experiment"),
    ])
    app.layout = lambda: html.Div(className="page", children=[
        html.Header(className="topbar", children=[
            html.Span("exopt", className="brand"),
            html.Span(id="session-pill", className="pill", style=hide),
            html.Span(id="experiment-pill", className="pill", style=hide),
            html.Span(className="spacer"),
            html.Button("Disconnect", id="disconnect", style=hide),
        ]),
        landing(raspberrypi.load_connections()),
        html.Div(id="session", style=hide, children=[status_section, live_section, review_section]),
        config, held_config,
        dcc.Store(id="selected"), dcc.Store(id="latest-trial"),
        dcc.Store(id="theme"),
        dcc.Store(id="live-loop"),
        dcc.Interval(id="fast", interval=REFRESH_MS),
        dcc.Interval(id="slow", interval=2500),
    ])

    app.clientside_callback(FEED_JS, Output("live-loop", "data"), Input("theme", "data"))

    as_dict = lambda figure: json.loads(figure.to_json()) if isinstance(figure, go.Figure) else figure

    def trace_update(data: list[dict], p: Palette, cursor: float | None, paused: bool) -> dict | None:
        """New samples for the page's traces; the whole figure when it has none, or the theme or controller changed."""
        full = cursor is None or bool(data and data[-1]["time"] < cursor)
        if paused and not full:
            return None
        if full:
            s = experiment.columns([x for x in data if x["time"] > data[-1]["time"] - LIVE_WINDOW] if data else [])
            fig = as_dict(live_figure(s, p))
            fig["layout"].pop("uirevision", None)  # the page holds a zoomed view itself
            latest = float(s["time"][-1]) if s else None
            if latest is not None:
                fig["layout"]["xaxis"]["range"] = [latest - LIVE_WINDOW, latest]
            return dict(figure=fig, latest=latest)
        fresh = experiment.columns([x for x in data if x["time"] > cursor])
        if not fresh:
            return None
        traces = [cycles(fresh[f"{kind}_{leg}"]) if kind == "phase" else fresh[f"{kind}_{leg}"]
                  for kind, _ in LIVE_ROWS for leg in (0, 1)]
        return dict(t=fresh["time"].tolist(), y=[y.tolist() for y in traces], latest=float(fresh["time"][-1]))

    profile_bases: dict[tuple, dict] = {}  # the applied profile's figure without samples, per profile and theme

    def panel_updates(data: list[dict], p: Palette, theme: str, shown: dict) -> dict:
        """The figures of the applied profile against the live torque, and of the segment estimate, that changed."""
        titles = {"now-profile": "torque profile now applied", "segment": "this trial's loss estimate"}
        if state["view"] != "live":
            return {id: dict(key="none", figure=as_dict(placeholder(p, "no controller", title)))
                    for id, title in titles.items() if shown.get(id) != "none"}
        current = experiment.load_current(run["exp_dir"])
        current_id = current and current["id"]
        latest = data[-1]["time"] if data else None
        figures = {}

        # the profile with the last TORQUE_WINDOW seconds of commanded torque over the gait phase
        key = f"{current_id}:{latest}" if current or data else "idle"
        if shown.get("now-profile") != key:
            recent = experiment.columns([x for x in data if x["time"] > latest - TORQUE_WINDOW]) if data else {}
            if not recent and current is None:
                figure = as_dict(placeholder(p, "no profile running", titles["now-profile"]))
            else:
                if (current_id, theme) not in profile_bases:
                    empty = {f"{kind}_{leg}": np.zeros(0) for kind in ("phase", "torque") for leg in (0, 1)}
                    profile = experiment.decode_profile(current) if current else None
                    profile_bases.clear()
                    profile_bases[current_id, theme] = as_dict(
                        profile_figure(titles["now-profile"], profile, empty, "torque",
                                       power_assist=(current or {}).get("power_assist", 0.0), p=p))
                base = profile_bases[current_id, theme]
                points = []
                for leg in (0, 1):
                    phase = cycles(recent[f"phase_{leg}"]) if recent else np.zeros(0)
                    x, y = break_wraps(phase, recent[f"torque_{leg}"] if recent else np.zeros(0), phase)
                    points.append(base["data"][leg] | dict(x=x.tolist(), y=y.tolist(), mode="lines", opacity=0.6,
                                                           line=dict(color=p.legs[leg], width=1.5)))
                figure = dict(data=points + base["data"][2:], layout=base["layout"])
            figures["now-profile"] = dict(key=key, figure=figure)

        # samples of the profile being collected, once at full gain, after the warmup
        settings = experiment.load_settings(run["exp_dir"])
        segment = [x for x in data if current and x["profile_id"] == current_id and x["gain"] >= 1][settings.warmup:]
        key = f"{current_id}:{len(segment)}"
        if shown.get("segment") != key:
            figure = estimate_figure(titles["segment"], experiment.columns(segment), settings, current and current.get("stop_rule"),
                                     p=p)
            figures["segment"] = dict(key=key, figure=as_dict(figure))
        return figures

    @app.server.route("/live-feed")
    def live_feed():
        from flask import request
        from plotly.io.json import to_json_plotly
        # plotly's encoder writes NaN (no phase yet, dropped samples) as null, which JSON can carry
        jsonify = lambda **reply: app.server.response_class(to_json_plotly(reply), mimetype="application/json")
        arg, data = request.args.get, list(buffer)
        theme = arg("theme", "light")
        p = THEMES.get(theme, LIGHT)
        panels = panel_updates(data, p, theme, {id: arg(id, "") for id in ("now-profile", "segment")})
        if state["view"] != "live":
            return jsonify(panels=panels, idle=True)
        cursor = float(arg("cursor")) if arg("cursor") else None
        return jsonify(traces=trace_update(data, p, cursor, arg("paused") == "1"),
                       panels=panels, idle=False)

    app.clientside_callback(
        THEME_JS, Output("theme", "data"),
        Input("fast", "n_intervals"), State("theme", "data"),
    )

    def experiment_running() -> bool:
        return run["process"] is not None and run["process"].poll() is None

    def recording_active() -> bool:
        return recording["token"] is not None

    def busy() -> bool:
        return experiment_running() or recording_active() or diagnosis["on"]

    def send_diagnosis():
        """Republish the diagnosis signal while it is on, then release the legs."""
        while diagnosis["on"]:
            profiles.send_json(dict(manual=True, amplitude=diagnosis["amplitude"], offset=diagnosis["offset"],
                                    legs=diagnosis["legs"]))
            time.sleep(DIAGNOSIS_REPEAT)
        streams.release(profiles)

    def hold(token: object, folder: str):
        """Hold the profile (republished each second, the controller ignores repeats), then release, save the run as
        a trial (from the warm-up to the last full gait) and tag the stop."""
        path = stream_file()
        while recording["token"] is token:
            profiles.send_json(recording["payload"])
            time.sleep(1.0)
        streams.release(profiles)
        payload, settings = recording["payload"], experiment.load_settings(folder)
        segment = experiment.held_segment(recording["samples"], settings)
        gaits = len(experiment.gait_slices(experiment.columns(segment), settings)) if segment else 0
        saved = None
        if gaits >= 2:
            experiment.save(folder, payload["index"], experiment.decode_profile(payload), segment, settings,
                        payload["power_assist"])
            saved = payload["index"]
        run.update(held=f"Saved as trial {saved} ({gaits} valid gaits)." if saved else
                   f"Not saved: {gaits} valid gaits, a trial needs 2.")
        stream_log.event(path, dict(held="stop", trial=saved, gaits=gaits,
                                    stopped_at=datetime.now().astimezone().isoformat()))

    def start_recording(folder: str, choice: str, trial: int | None, label: str):
        profile, power_assist, repeats = held_mode(choice, trial)[1]
        settings = experiment.load_settings(folder)
        index = max((t.index for t in experiment.load(folder)), default=0) + 1
        payload = experiment.encode_profile(profile) | dict(
            id=f"{index}-{uuid.uuid4().hex[:6]}", ramp_cycles=settings.ramp_cycles, power_assist=power_assist,
            stop_rule={}, index=index, choice=choice, repeats=repeats, label=label.strip())
        experiment.save_current(folder, payload)
        token = object()
        recording.update(token=token, payload=payload, started=time.monotonic(), samples=[])
        stream_log.event(stream_file(), dict(
            held="start", choice=choice, label=label.strip(), trial=index, repeats=repeats,
            profile=payload, started_at=datetime.now().astimezone().isoformat(),
        ))
        run.update(exp_dir=folder, held="")
        threading.Thread(target=hold, args=(token, folder), daemon=True).start()

    def open_session(connection: dict | None = None):
        """Open the session: the tunnel to the Pi over a saved connection, then its controller. Without a
        connection, the last one used."""
        connection = connection or state["connection"]
        buffer.clear()
        ports = (streams.SAMPLE_PORT, streams.PROFILE_PORT)
        state.update(view="live", tunnel=raspberrypi.connect(connection, ports), autostart=True, connection=connection)

    def close_session():
        diagnosis["on"] = False
        if state["tunnel"] is not None:
            state["tunnel"].close()  # ctrl-c to the controller first
        state.update(view="landing", tunnel=None, autostart=False)

    @app.callback(
        Output("landing", "style"), Output("session", "style"), Output("disconnect", "style"),
        Output("session-pill", "style"), Output("experiment-pill", "style"),
        Output("status", "style"), Output("live-section", "style"), Output("disconnect", "children"),
        Input("connect", "n_clicks"), Input("review-only", "n_clicks"), Input("disconnect", "n_clicks"),
        Input("fast", "n_intervals"), State("pi-connection", "value"),
    )
    def session(_connect, _review, _disconnect, _, chosen):
        """The landing page, or the session (a reloaded page returns to the open one)."""
        landing = state["view"] == "landing"
        if ctx.triggered_id == "connect" and landing:
            connection = next((c for c in raspberrypi.load_connections() if c["name"] == chosen), None)
            if connection is not None:
                open_session(connection)
        elif ctx.triggered_id == "review-only" and landing:
            state["view"] = "review"
        elif ctx.triggered_id == "disconnect" and not busy():
            close_session()
        if state["view"] == "landing":
            return dict(), hide, hide, hide, hide, no_update, no_update, no_update
        if state["view"] == "review":  # no controller, no live view
            return hide, dict(), dict(), hide, hide, hide, hide, "Back"
        return hide, dict(), dict(), dict(), dict(), dict(), dict(), "Disconnect"

    def named_folder(name: str) -> str:
        """An existing experiment folder of that name, else today's new one."""
        name = name.strip()
        existing = os.path.join(experiments, name)
        if name and os.path.isdir(existing):
            return existing
        return os.path.join(experiments, f"{time.strftime('%Y-%m-%d')}-{name.replace(' ', '-') or '<name>'}")

    @app.callback(
        Output("config", "style"), Output("exp-note", "children"), Output("exp-folders", "children"),
        Input("configure", "n_clicks"), Input("start", "n_clicks"), Input("cancel", "n_clicks"),
        State("exp-name", "value"), prevent_initial_call=True,
    )
    def config_window(_configure, _start, _cancel, name):
        if ctx.triggered_id == "configure":
            return dict(display="flex"), "", [html.Option(value=os.path.basename(f)) for f in folders()]
        if ctx.triggered_id == "start" and not (name and name.strip()):
            return no_update, "give the experiment a name", no_update
        return hide, "", no_update

    @app.callback(Output("exp-folder", "children"), *(Output(f"exp-{name}", "value") for name in experiment.Settings._fields),
                  Input("exp-name", "value"))
    def experiment_folder(name):
        folder = named_folder(name or "")
        if os.path.isdir(folder):
            return f"continues {folder} ({len(experiment.load(folder))} trials)", *experiment.load_settings(folder)
        return f"saved to {folder}", *(no_update for _ in experiment.Settings._fields)

    held_profiles: dict[tuple, tuple] = {}  # per folder, choice, trial and trial count: the best takes a fit

    def held_mode(choice: str, trial: int | None) -> tuple[str, tuple | None, str]:
        """The open experiment's folder and the profile a held run holds (optimization_loop.held_profile); else why not."""
        folder = run["exp_dir"]
        history = experiment.load(folder)
        if choice == "best" and not optimization_loop.fitted(history, experiment.load_settings(folder)):
            return folder, None, f"{os.path.basename(folder)} has no optimization trials to take the best from"
        if choice == "trial" and trial not in {t.index for t in history}:
            return folder, None, "pick a trial"
        key = (folder, choice, trial if choice == "trial" else None, len(history))
        if key not in held_profiles:
            held_profiles[key] = optimization_loop.held_profile(folder, choice, trial)
        return folder, held_profiles[key], ""

    @app.callback(
        Output("held-config", "style"), Output("held-note", "children"),
        Input("held", "n_clicks"), Input("held-start", "n_clicks"), Input("held-cancel", "n_clicks"),
        State("held-condition", "value"), State("held-trial", "value"), prevent_initial_call=True,
    )
    def held_window(_open, _start, _cancel, choice, trial):
        if ctx.triggered_id == "held":
            return dict(display="flex"), ""
        if ctx.triggered_id == "held-start" and (problem := held_mode(choice, trial)[2]):
            return no_update, problem
        return hide, ""

    @app.callback(
        Output("held-preview", "children"), Output("held-trial-field", "style"), Output("held-trial", "options"),
        Input("held", "n_clicks"), Input("held-condition", "value"), Input("held-trial", "value"),
        prevent_initial_call=True,
    )
    def held_preview(_open, choice, trial):
        """What Start will hold, worked out ahead (the best trial's fit takes seconds), so Start is instant."""
        folder, profile, problem = held_mode(choice, trial)
        history = experiment.load(folder)
        options = [dict(label=f"trial {t.index} · loss {t.loss:.3f}", value=t.index) for t in history]
        trial_style = dict() if choice == "trial" else hide
        if problem:
            return problem, trial_style, options
        _, power_assist, repeats = profile
        index = max((t.index for t in history), default=0) + 1
        repeated = f"repeats trial {repeats}, " if repeats is not None else ""
        fits = "" if power_assist == experiment.load_settings(folder).power_assist else ", kept out of the optimization"
        return f"{repeated}saved as trial {index}{fits}", trial_style, options

    def session_status(last: dict | None, current: dict | None, history: list[experiment.Trial], window: dict,
                       estimate: tuple[float, float, int], settings: experiment.Settings) -> Status:
        """Where the session is, from the tunnel, the controller, its stream and the experiment."""
        tunnel = state["tunnel"]
        name = state["connection"]["name"]
        command = tunnel.command if tunnel.alive() else None
        if not tunnel.alive():
            return Status("error", f"Can't reach {name}", tunnel.error or "The ssh connection dropped.", "reconnect")
        if not tunnel.connected:
            return Status("busy", f"Connecting to {name}…", tunnel.target)
        if last is None:
            if command is not None and command.running():
                if received["at"] > -math.inf:
                    return Status("error", "No data from the controller",
                                  "It stopped streaming. Check its output below.", "controller-start")
                return Status("busy", "Starting the controller…", "This takes a few seconds.")
            output = (command.output.strip().split("\n") or [""])[-1] if command is not None else ""
            return Status("error", "The controller stopped", output or "Restart it to continue.", "controller-start")
        if diagnosis["on"]:
            return Status("ok", "Diagnosis", "Torque set by hand below, applied whether or not the gait is "
                          "calibrated. Stop ramps it to zero.", "stop")
        if (recording_active() or experiment_running()) and last["stage"] != "running":
            return Status("action", "Walking stopped", "The torque is off. Start walking again to resume.", "stop")

        # a held run: holding since Start, once the torque reaches the held profile
        if recording_active():
            payload, elapsed = recording["payload"], time.monotonic() - recording["started"]
            clock = f"{int(elapsed // 60)}:{int(elapsed % 60):02d} held"
            if last["profile_id"] != payload["id"] or last["gain"] < 1:
                return Status("busy", "Ramping up the torque", f"{clock}. Keep walking.", "stop")
            held = dict(off="exo off", assist="power assist", best=f"best trial ({payload['repeats']})",
                        trial=f"trial {payload['repeats']}")[payload["choice"]]
            return Status("ok", f"Holding {held}", f"{clock}. Stop to save it as trial {payload['index']}.", "stop")

        # the optimization: preparing, ramping, measuring a trial, or choosing the next profile
        if experiment_running():
            if current is None:
                return Status("busy", "Starting the experiment", "Preparing the first profile. Keep walking.", "stop")
            index, rule = int(current["id"].split("-")[0]), current["stop_rule"]
            if history and history[-1].index == index:
                return Status("busy", "Choosing the next profile", f"Trial {index} saved: loss {history[-1].loss:.3f} "
                              f"± {history[-1].se:.3f}. Keep walking.", "stop")
            if last["profile_id"] != current["id"] or last["gain"] < 1:
                return Status("busy", "Ramping up the torque", "Keep walking. Measuring starts at full torque.", "stop")
            reason = experiment.stop_reason(*estimate, rule, settings)
            seed = " (power assist seed)" if "best_mean" not in rule else ""
            detail = f"Stopping at the end of this gait: {STOP_WORDS[reason]}." if reason else "Keep walking."
            return Status("ok", f"Measuring trial {index}{seed}", f"{estimate[2]} valid gaits, stops between "
                          f"{settings.min_gaits} and {settings.max_gaits}. {detail}", "stop")

        recent = window["time"] > window["time"][-1] - 2.0 if window else []
        moving = window and any(np.nanmax(np.abs(window[f"velocity_{leg}"][recent])) > STILL_SPEED for leg in (0, 1))
        # the experiment can be set up while the gait calibrates
        configure = None if run["opened"] else "configure"
        if last["stage"] == "calibrating" or (last["stage"] == "standing" and moving):
            return Status("busy", "Keep walking…", "Calibrating the gait: it takes a few strides. The torque "
                          "stays off until then.", configure)
        if last["stage"] == "standing":
            return Status("action", "Start walking", "The gait is calibrated after a few strides; the torque "
                          "stays off until then.", configure)
        if not run["opened"]:
            return Status("ready", "Ready", "Start an experiment: a folder for the subject's settings, "
                          "optimization trials and held runs.", "configure")
        ended = f" The optimization stopped after {len(history)} trials." if run["process"] is not None else ""
        if run["held"] is not None:
            ended = " " + (run["held"] or "Saving the held run…")
        return Status("ready", f"{os.path.basename(run['exp_dir'])} · {len(history)} trials", "Start the "
                      "optimization, where profiles are tried one after the other while the subject walks, or run a "
                      "chosen profile, held until Stop." + ended, "optimize")

    actions = ("configure", "diagnose", "optimize", "held", "close-experiment", "controller-start", "reconnect", "stop")

    @app.callback(
        Output("status", "className"), Output("hero-title", "children"), Output("hero-detail", "children"),
        *(Output(id, "style") for id in actions),
        Output("controller-log", "children"), Output("console-summary", "children"),
        Output("controller-stop", "disabled"), Output("tiles", "children"),
        Output("session-pill", "children"), Output("experiment-pill", "children"), Output("disconnect", "disabled"),
        Output("stop", "children"),
        Input("controller-start", "n_clicks"), Input("controller-stop", "n_clicks"),
        Input("start", "n_clicks"), Input("optimize", "n_clicks"), Input("close-experiment", "n_clicks"),
        Input("stop", "n_clicks"), Input("reconnect", "n_clicks"),
        Input("held-start", "n_clicks"), Input("diagnose", "n_clicks"), Input("fast", "n_intervals"),
        State("held-condition", "value"), State("held-trial", "value"), State("held-label", "value"),
        State("exp-name", "value"), *(State(f"exp-{name}", "value") for name in experiment.Settings._fields),
    )
    def status(*clicks_and_fields):
        """Act on a click, then render the session from server state (so a dropped response heals on the next tick)."""
        *_, choice, held_trial, label, name = clicks_and_fields[:-len(experiment.Settings._fields)]
        values = clicks_and_fields[-len(experiment.Settings._fields):]
        if state["view"] != "live":
            return (no_update,) * 19
        tunnel, trigger = state["tunnel"], ctx.triggered_id

        # clicks: reconnect, the controller, the experiment
        if trigger == "reconnect" and not busy():
            close_session()
            open_session()
            tunnel = state["tunnel"]
        connected = tunnel.connected and tunnel.alive()
        # ticks run concurrently: without the lock two of them autostart two controllers (racing clones)
        with start_lock:
            command = tunnel.command
            running = command is not None and command.running()
            if (trigger == "controller-start" or (state["autostart"] and command is None)) and connected:
                if running:
                    command.interrupt()
                command = tunnel.start(CONTROLLER)
                running, state["autostart"] = True, False
        if trigger == "controller-stop" and running:
            command.interrupt()
        elif trigger == "start" and not busy() and name and name.strip():
            # a cleared field keeps its default; bo-loop clamps the gait counts
            folder = named_folder(name)
            experiment.save_settings(folder, experiment.Settings(*(default if v is None else type(default)(v)
                                                           for default, v in zip(defaults, values))))
            run.update(exp_dir=folder, opened=True, process=None, held=None)
        elif trigger == "close-experiment" and not busy():
            run.update(opened=False, process=None, held=None)
        elif trigger == "optimize" and run["opened"] and not busy():
            # bo-loop in the background, logging to <exp_dir>/data/bo-loop.log
            folder = run["exp_dir"]
            flags = [arg for name, value in experiment.load_settings(folder)._asdict().items()
                     for arg in (f"--{name.replace('_', '-')}", str(value))]
            os.makedirs(os.path.join(folder, "data"), exist_ok=True)
            with open(os.path.join(folder, "data", "bo-loop.log"), "a") as log:
                process = subprocess.Popen([sys.executable, "-u", "-m", "exopt.optimization_loop", "--exp-dir", folder,
                                            *flags], stdout=log, stderr=subprocess.STDOUT)
            run.update(process=process, held=None)
        elif trigger == "held-start" and run["opened"] and not busy():
            folder, _, problem = held_mode(choice, held_trial)
            if not problem:
                start_recording(folder, choice, held_trial, label or "")
        elif trigger == "diagnose" and not busy() and connected and running:
            diagnosis.update(on=True, amplitude=0.0, offset=0.0)
            threading.Thread(target=send_diagnosis, daemon=True).start()
        elif trigger == "stop" and diagnosis["on"]:
            diagnosis["on"] = False
        elif trigger == "stop" and recording_active():
            # the holding thread releases the exo, saves the trial and tags the stop
            recording["token"] = None
        elif trigger == "stop" and experiment_running():
            # an interrupt, so bo-loop releases the profile and the torque ramps down
            run["process"].send_signal(signal.SIGINT)

        # what is going on
        data = list(buffer)
        last = data[-1] if data and time.monotonic() - received["at"] < STALE_AFTER else None
        window = experiment.columns([x for x in data if x["time"] > data[-1]["time"] - LIVE_WINDOW]) if data else {}
        current = experiment.load_current(run["exp_dir"]) if experiment_running() or recording_active() else None
        history, settings = experiment.load(run["exp_dir"]), experiment.load_settings(run["exp_dir"])
        segment = experiment.columns([x for x in data if current and x["profile_id"] == current["id"] and x["gain"] >= 1]
                                     [settings.warmup:])
        estimate = experiment.gait_estimate(segment, settings) if len(segment.get("time", [])) > 1 else (0.0, 0.0, 0)
        now = session_status(last, current, history, window, estimate, settings)

        # the headline and its one action
        offered = {now.action, *(("held", "close-experiment") if now.action == "optimize" else ()),
                   *(("stop",) if busy() else ()), *(("diagnose",) if last is not None and not busy() else ())}
        shown = lambda id: dict() if id in offered else hide

        # the controller's shell, folded away
        log = "\n".join(command.output.rstrip("\n").split("\n")[-200:]) if command is not None else ""
        if command is not None and not running:
            exit_status = command.exit_status()
            log += "\n· controller exited" + (f" ({exit_status})" if exit_status not in (None, -1) else "")
        summary = f"Controller terminal · live · {'running' if running else 'stopped'} · {CONTROLLER}"

        # the tiles: gait period (median time between phase wraps of leg 0), torque, this trial, the best
        wraps = window["time"][1:][np.diff(window["phase_0"]) < -math.pi] if window else []
        period = float(np.median(np.diff(wraps))) if len(wraps) >= 3 else None
        loss, se, gaits = estimate
        best = min(history, key=lambda t: np.nan_to_num(t.loss, nan=np.inf), default=None)
        tiles = [
            tile("gait period", f"{period:.2f} s", f"{60 / period:.0f} strides/min") if period
            else tile("gait period", "—", "not walking"),
            tile("torque", f"{100 * last['gain']:.0f}%", "full" if last["gain"] >= 1 else "ramping" if last["gain"] > 0
                 else "off") if last else tile("torque", "—", "no data"),
            tile("this trial", f"{loss:.3f}", f"± {se:.3f} · {gaits} valid gaits") if gaits >= 2
            else tile("this trial", "—", "waiting for 2 valid gaits"),
            tile("best so far", f"{best.loss:.3f}", f"trial {best.index} of {len(history)}") if best
            else tile("best so far", "—", "no trials yet"),
        ]

        dot = {"error": "error", "busy": "busy"}.get(now.tone, "ok")
        pill = [html.Span(className=f"dot {dot}"), html.B(state["connection"]["name"]), tunnel.target]
        experiment_tag = [html.Span("experiment"), html.B(os.path.basename(run["exp_dir"]))] if run["opened"] else []
        return (
            f"status tone-{now.tone}", now.title, now.detail,
            *(shown(id) for id in actions), log, summary, not running,
            tiles, pill, experiment_tag, busy(),
            "Stop diagnosis" if diagnosis["on"] else "Stop and save the trial" if recording_active() else "Stop optimization",
        )

    @app.callback(
        Output("diag-mode", "value"), Output("diag-amplitude", "value"), Output("diag-offset", "value"),
        Output("diag-amplitude-nm", "children"), Output("diag-offset-nm", "children"),
        Output("diag-amplitude-field", "style"), Output("diag-offset-field", "style"),
        Input("diagnose", "n_clicks"), Input("diag-mode", "value"), Input("diag-amplitude", "value"),
        Input("diag-offset", "value"), Input("diag-legs", "value"), prevent_initial_call=True,
    )
    def diagnosis_signal(_open, mode, amplitude, offset, legs):
        """One signal at a time, set live by its slider; a diagnosis starts with no torque, each signal from zero."""
        if ctx.triggered_id == "diagnose":
            mode = "off"
        if ctx.triggered_id in ("diagnose", "diag-mode"):
            amplitude = offset = 0
        # sliders by position, the torque cubic in it
        torque = lambda position: MAX_TORQUE * math.copysign(abs(position or 0) ** SLIDER_POWER, position or 0)
        amplitude_nm = torque(amplitude) if mode == "sine" else 0.0
        offset_nm = torque(offset) if mode == "constant" else 0.0
        diagnosis.update(amplitude=amplitude_nm, offset=offset_nm, legs=legs)
        reset = ctx.triggered_id in ("diagnose", "diag-mode")
        return ("off" if ctx.triggered_id == "diagnose" else no_update, 0 if reset else no_update,
                0 if reset else no_update, f"{amplitude_nm:.2f} Nm", f"{offset_nm:+.2f} Nm",
                dict() if mode == "sine" else hide, dict() if mode == "constant" else hide)

    @app.callback(
        Output("diagnosis-panel", "style"), Output("experiment-live", "style"), Output("diag-readout", "children"),
        Input("fast", "n_intervals"), Input("diagnose", "n_clicks"), Input("stop", "n_clicks"),
    )
    def diagnosis_view(*_):
        """In a diagnosis, its controls and each leg's commanded against measured torque, over the last 2 s."""
        if not diagnosis["on"]:
            return hide, dict(), no_update
        data = list(buffer)
        recent = experiment.columns([x for x in data if x["time"] > data[-1]["time"] - 2.0]) if data else {}
        tiles = []
        for leg, name in enumerate(LEG_NAMES):
            if not recent:
                tiles.append(tile(f"{name} torque", "—", "no samples"))
                continue
            command, measured = recent[f"torque_{leg}"], recent[f"measured_torque_{leg}"]
            # tracking: the measured torque following the command (a passive, braking drive anti-correlates)
            varies = np.nanstd(command) > 0.05 and np.nanstd(measured) > 0
            tracking = f"tracking r = {np.corrcoef(command, measured)[0, 1]:.2f}" if varies else "command steady"
            tiles.append(tile(f"{name} torque", f"{command[-1]:+.1f} Nm", f"measured {measured[-1]:+.1f} Nm · {tracking}"))
        return dict(), hide, tiles

    @app.callback(
        Output("review-dir", "options"), Output("review-dir", "value"), Output("review-headline", "children"),
        Output("review", "style"), Input("slow", "n_intervals"), Input("review-dir", "value"),
    )
    def review_folder(_, folder):
        # a run launched from here takes over the review, as does the first folder on opening
        if run["exp_dir"] != run["reviewed"] and os.path.isdir(run["exp_dir"]):
            folder = run["reviewed"] = run["exp_dir"]
        elif folder is None:
            folder = next(iter(folders()), None)
        options = [dict(label=os.path.basename(f), value=f) for f in sorted({*folders(), *([folder] if folder else [])},
                                                                           reverse=True)]
        history = experiment.load(folder) if folder else []
        best = min(history, key=lambda t: np.nan_to_num(t.loss, nan=np.inf), default=None)
        headline = f"{len(history)} trials · best trial {best.index}, loss {best.loss:.3f}" if best \
            else "no trials" if folder else ""
        return options, no_update if ctx.triggered_id == "review-dir" else folder, headline, \
            dict() if history or state["view"] == "review" else hide

    @app.callback(
        Output("selected", "data"), Output("latest-trial", "data"),
        Input("slow", "n_intervals"), Input("review-dir", "value"), *(Input(id, "clickData") for id in CLICKABLE),
        State("selected", "data"), State("latest-trial", "data"),
    )
    def select(_, folder, *clicks_and_state):
        *clicks, selected, shown_latest = clicks_and_state
        index = [t.index for t in experiment.load(folder)] if folder else []
        latest = index[-1] if index else None
        trigger, choice = ctx.triggered_id, selected

        # a click on any trial marker or line
        if trigger in CLICKABLE:
            data = ((clicks[CLICKABLE.index(trigger)] or {}).get("points") or [{}])[0].get("customdata")
            choice = int(data[0] if isinstance(data, list) else data) if data is not None else selected
        # on the latest trial, the selection moves on with each new one
        elif trigger == "review-dir" or selected not in index or selected == shown_latest:
            choice = latest

        return no_update if choice == selected else choice, no_update if latest == shown_latest else latest

    @app.callback(
        *(Output(id, "figure") for id in CLICKABLE),
        Input("slow", "n_intervals"), Input("selected", "data"), Input("theme", "data"), State("review-dir", "value"),
    )
    def refresh_optimization(_, selected, theme, folder):
        history, p = experiment.load(folder) if folder else [], THEMES.get(theme, LIGHT)
        return loss_figure(history, selected, p=p), profiles_figure(history, selected, p=p)

    @app.callback(
        *(Output(f"trial-{name}", "figure") for name in TRIAL), Output("summary", "children"),
        Input("selected", "data"), Input("slow", "n_intervals"), Input("theme", "data"), State("review-dir", "value"),
    )
    def refresh_trial(selected, _, theme, folder):
        trial = next((t for t in (experiment.load(folder) if folder else []) if t.index == selected), None)
        p = THEMES.get(theme, LIGHT)
        if trial is None:
            return (placeholder(p, "click a trial above"),) * 4 + ("",)
        return (
            profile_figure("profile and its atoms", trial.profile, trial.samples, "measured_torque", atoms=True,
                           power_assist=trial.power_assist, p=p),
            power_figure(trial, p=p),
            estimate_figure("convergence of the estimate", trial.samples, trial.settings, p=p),
            portrait_figure(trial, p=p),
            f"trial {trial.index} · loss {trial.loss:.3f} ± {trial.se:.3f} · "
            f"{len(experiment.gait_slices(trial.samples, trial.settings))} valid gaits, "
            f"{trial.samples['time'][-1] - trial.samples['time'][0]:.1f} s · {trial.profile.a.shape[-1]} atoms",
        )

    shown_experiment: dict = dict(key=None)  # what the whole experiment figure shows: redrawn with each new trial

    @app.callback(
        Output("experiment", "figure"),
        Input("review-dir", "value"), Input("slow", "n_intervals"), Input("theme", "data"),
    )
    def refresh_experiment(folder, _, theme):
        history, p = experiment.load(folder) if folder else [], THEMES.get(theme, LIGHT)
        key = (folder, theme, tuple(t.index for t in history))
        if key == shown_experiment["key"] and ctx.triggered_id == "slow":
            return no_update
        shown_experiment["key"] = key
        return experiment_figure(folder, history, p) if folder else placeholder(p, "no experiment", height=LIVE_HEIGHT)

    webbrowser.open(f"http://127.0.0.1:{port}")
    app.run(debug=False, port=port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp_dir", nargs="?", default="experiments/mock", help="experiment folder")
    parser.add_argument("--port", type=int, default=8050, help="dashboard port")
    parser.add_argument("--atoms", type=int, default=experiment.DEFAULT.atoms, help="new experiment default (as bo-loop)")
    args = parser.parse_args()

    run_dashboard(args.exp_dir, args.port, args.atoms)


if __name__ == "__main__":
    main()
