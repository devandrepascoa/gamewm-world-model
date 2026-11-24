#!/usr/bin/env python3
"""Run one instrumented SuperTux session: Xvfb + bot + game (+ optional capture).

    python supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
        --duration 45 --capture out/welcome.mp4 --logdir out/logs/welcome

Everything is cleaned up on exit. Exit code is 0 if the bot reached READY.
"""

import argparse
import numpy as np
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAME = ROOT / "vendor/supertux/build/supertux2"
DATA = ROOT / "vendor/supertux/data"


def display_for(port):
    # Ports are unique per session, so this avoids display-name races between
    # sessions that start at the same instant.
    return f":{1000 + (port % 8000)}"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_for(path, needle, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if needle in Path(path).read_text(errors="ignore"):
                return True
        except FileNotFoundError:
            pass
        time.sleep(0.05)
    return False


def stop(proc, sig=signal.SIGTERM):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--duration", type=float, default=45.0)
    ap.add_argument("--display", default=None)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--capture", default=None, help="mp4 output path")
    ap.add_argument("--frames-npy", default="",
                    help="write raw captured frames to this .npy (uint8 T,H,W,3); avoids the ffmpeg path")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--logdir", default=None)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--offscreen", action="store_true",
                    help="render headless on the GPU (no Xvfb, no X server)")
    ap.add_argument("--turbo-hz", type=int, default=0,
                    help="fixed physics steps per second instead of real-time pacing")
    ap.add_argument("--explore", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal", default="none")
    ap.add_argument("--probe", default="")
    ap.add_argument("--probe-hold", type=int, default=24)
    ap.add_argument("--probe-period", type=int, default=90)
    ap.add_argument("--spawn-pos", default="")
    ap.add_argument("--pattern", default="")
    ap.add_argument("--pattern-period", type=int, default=30)
    ap.add_argument("--pattern-frames", type=int, default=600)
    ap.add_argument("--passive", action="store_true")
    ap.add_argument("--script-file", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logdir = Path(args.logdir) if args.logdir else ROOT / "supertux_bot" / "runs" / Path(args.level).stem
    logdir.mkdir(parents=True, exist_ok=True)
    bot_log = logdir / "bot.log"
    game_log = logdir / "game.log"

    port = args.port or free_port()
    display = args.display or display_for(port)
    disp_num = display.lstrip(":")
    xvfb = bot = game = ffmpeg = None
    fifo = None
    ok = False

    try:
        if not args.offscreen:
            xvfb = subprocess.Popen(
                ["Xvfb", display, "-screen", "0", f"{args.width}x{args.height}x24"],
                stdout=open(logdir / "xvfb.log", "w"), stderr=subprocess.STDOUT,
            )
            time.sleep(1.0)

        env = dict(os.environ)
        if args.offscreen:
            env.pop("DISPLAY", None)
            env["SDL_VIDEODRIVER"] = "offscreen"
            env["SUPERTUX_BOT_PORT"] = str(port)
            env["SUPERTUX_SKIP_INTRO"] = "1"
            if args.turbo_hz:
                env["SUPERTUX_TURBO_HZ"] = str(args.turbo_hz)
            # land on the dataset's 16 Hz: the engine drives SUPERTUX_TURBO_HZ ticks per second,
            # so capture every (turbo/16)-th logical tick
            cap_every = int(os.environ.get("SUPERTUX_CAPTURE_EVERY", "0") or 0)
            if cap_every <= 0:
                # the native corpus is FOUR physics steps per frame; turbo only changes wall-clock
                # throughput, so the stride must be 4 (codex review 4)
                cap_every = 4
            if args.frames_npy:
                env["SUPERTUX_CAPTURE_EVERY"] = str(cap_every)
                env["SUPERTUX_CAPTURE_TICKS"] = str(logdir / "capture_ticks.txt")
                (logdir / "capture_meta.json").write_text(
                    '{"capture_every_ticks": %d, "width": %d, "height": %d}\n'
                    % (cap_every, int(args.width), int(args.height)))
            if args.frames_npy or args.capture:
                fifo = logdir / "frames.fifo"
                if fifo.exists():
                    fifo.unlink()
                os.mkfifo(fifo)
                env["SUPERTUX_CAPTURE_FIFO"] = str(fifo)
                if args.frames_npy:
                    # read the fifo ourselves: exactly W*H*3 bytes per frame, no encoder
                    import threading
                    frame_size = int(args.width) * int(args.height) * 3
                    frames_buf = []

                    import cv2
                    stride = max(1, int(os.environ.get("SUPERTUX_CAPTURE_STRIDE", "12")))

                    frame_times = []

                    stop_flag = threading.Event()

                    def _reader(path=str(fifo), n=frame_size, buf=frames_buf, stop=stop_flag):
                        i = 0
                        with open(path, "rb") as fh:
                            while not stop.is_set():
                                b = fh.read(n)
                                if len(b) < n:
                                    break
                                i += 1
                                f = np.frombuffer(b, dtype=np.uint8).reshape(
                                    int(args.height), int(args.width), 3)
                                buf.append(cv2.resize(f, (96, 64), interpolation=cv2.INTER_AREA))
                                frame_times.append(time.monotonic())
                    reader = threading.Thread(target=_reader, daemon=True)
                    reader.start()
                    ffmpeg = None
                else:
                    out = Path(args.capture)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ffmpeg = subprocess.Popen(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-video_size", f"{args.width}x{args.height}",
                        "-framerate", str(args.fps), "-i", str(fifo),
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
                    ],
                        stdout=open(logdir / "ffmpeg.log", "w"), stderr=subprocess.STDOUT,
                    )
        else:
            env.update(
                DISPLAY=display,
                LIBGL_ALWAYS_SOFTWARE="1",
                SUPERTUX_BOT_PORT=str(port),
                SUPERTUX_SKIP_INTRO="1",
            )

        bot = subprocess.Popen(
            [sys.executable, str(ROOT / "supertux_bot" / "bot.py"), "--port", str(port),
             "--csv", str(logdir / "actions.csv"),
             "--explore", str(args.explore), "--seed", str(args.seed),
             "--goal", args.goal, "--probe", args.probe,
             "--probe-hold", str(args.probe_hold),
             "--probe-period", str(args.probe_period),
             "--pattern", args.pattern,
             "--pattern-period", str(args.pattern_period),
             "--pattern-frames", str(args.pattern_frames)]
            + (["--passive"] if args.passive else [])
            + (["--script-file", args.script_file] if args.script_file else []),
            stdout=open(bot_log, "w"), stderr=subprocess.STDOUT,
        )
        time.sleep(0.5)

        game_args = [
            str(GAME), "-w", "-g", f"{args.width}x{args.height}",
        ]
        if args.verbose:
            game_args.append("--verbose")
        game_args += [
            "--datadir", str(DATA), "--userdir", str(logdir / "userdir"),
            "--disable-sound", "--disable-music",
        ]
        if args.spawn_pos:
            game_args += ["--spawn-pos", args.spawn_pos]
        game_args.append(str(ROOT / "vendor" / "supertux" / args.level))
        game = subprocess.Popen(
            game_args,
            env=env, stdout=open(game_log, "w"), stderr=subprocess.STDOUT,
        )

        # Wait until gameplay actually starts (bot sees sustained ground contact).
        if not wait_for(bot_log, "READY", timeout=30.0):
            print(f"no READY for {args.level}", file=sys.stderr)
            return 2

        if args.capture and not args.offscreen:
            out = Path(args.capture)
            out.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "x11grab", "-framerate", str(args.fps),
                    "-video_size", f"{args.width}x{args.height}",
                    "-i", f"{display}.0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
                ],
                stdout=open(logdir / "ffmpeg.log", "w"), stderr=subprocess.STDOUT,
            )

        deadline = time.time() + args.duration
        while time.time() < deadline:
            try:
                if "FINISHED" in Path(bot_log).read_text(errors="ignore"):
                    break
            except FileNotFoundError:
                pass
            time.sleep(0.2)
        ok = True
        return 0
    finally:
        if args.frames_npy:
            try:
                # stop the writer, drain and join the reader before touching the bundle
                try:
                    stop_flag.set()
                except NameError:
                    pass
                if 'reader' in dir() and reader.is_alive():
                    reader.join(timeout=10.0)
                import numpy as _np
                _frames = _np.stack(frames_buf) if frames_buf else _np.zeros(
                    (0, int(args.height), int(args.width), 3), _np.uint8)
                Path(args.frames_npy).parent.mkdir(parents=True, exist_ok=True)
                if len(_frames) == 0:
                    raise RuntimeError("capture produced no frames")
                _np.save(args.frames_npy, _frames)
                _np.save(str(Path(args.frames_npy).with_name("frame_times.npy")),
                         _np.asarray(frame_times, _np.float64))
                print("[session] frames %s %s" % (_frames.shape, args.frames_npy), flush=True)
            except Exception as _exc:
                print("[session] frames save failed: %s" % _exc, flush=True)
        stop(ffmpeg)
        stop(game)
        stop(bot)
        stop(xvfb)
        for p in (f"/tmp/.X{disp_num}-lock", f"/tmp/.X11-unix/X{disp_num}"):
            try:
                Path(p).unlink()
            except OSError:
                pass
        if fifo is not None:
            try:
                fifo.unlink()
            except OSError:
                pass
        if not ok:
            print(f"session failed: {args.level}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
