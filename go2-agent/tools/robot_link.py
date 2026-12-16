#!/usr/bin/env python3
"""Robot link: one local page from which the laptop is connected to the Go2, the server is
installed on it, started and, at the end, removed again. It wraps the steps that were typed
by hand before (scripts/robot-setup.sh, robot-server.sh, robot-serve.sh).

  scripts/run-tool.sh tools/robot_link.py            then open http://127.0.0.1:8090

  Connect   one SSH connection to the robot, by password or by the key ~/.ssh/go2_robot.
            The password is used once, to open a shared connection; later steps reuse that
            connection and the password is not kept.
  Install   copies the code and runs scripts/robot-setup.sh on the robot.
  Start     starts go2-mcp on the robot with the tunnels, the visual memory here if Qdrant
            is up, and the operator console (tools/web_ui.py) on http://127.0.0.1:8080.
  Finish    stops everything, copies the journals here, removes /root/go2-agent from the
            robot and checks that nothing is left.

The page listens on 127.0.0.1 only, runs fixed commands (never text from the page) and wants
a token that only the page itself holds. The Jev key goes to the robot on stdin, as before,
and is written neither to disk nor to the log.
"""
import argparse
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/go2-agent"
SDK = Path(os.environ.get("UNITREE_SDK", ROOT.parent / "go2-mujoco-sim" / "vendor" / "unitree_sdk2_python"))
if not SDK.exists():                                   # the robot worktree links the simulator's checkout
    SDK = ROOT.parents[1] / "TSI-thesis" / "go2-mujoco-sim" / "vendor" / "unitree_sdk2_python"
TOKEN = secrets.token_urlsafe(24)
SAFE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MARK = f"{REMOTE}/.go2-link"                           # what this page installed, for Finish


class Link:
    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="go2l-", dir="/tmp"))   # short: a socket path is limited
        os.chmod(self.dir, 0o700)
        self.ctl = self.dir / "c"
        self.target = None                              # user@host once connected
        self.stage = "disconnected"                     # disconnected, connected, installed, running
        self.busy = None                                # name of the step in progress
        self.info = {}
        self.lines, self.n = [], 0
        self.lock = threading.Lock()
        self.serve = self.console = self.visual = self.ears = None
        self.console_url = None

    # ------------------------------------------------------------ log
    def log(self, text: str, kind: str = "") -> None:
        with self.lock:
            for ln in str(text).splitlines() or [""]:
                self.n += 1
                self.lines.append({"n": self.n, "t": time.strftime("%H:%M:%S"), "kind": kind, "text": ln[:400]})
            del self.lines[:-600]

    # ------------------------------------------------------------ ssh
    def ssh_opts(self) -> list[str]:
        return ["-o", f"ControlPath={self.ctl}", "-o", "ControlMaster=auto", "-o", "ControlPersist=900",
                "-o", "ServerAliveInterval=10", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=accept-new"]

    def ssh(self, command: str, extra: list[str] | None = None) -> list[str]:
        return ["ssh", *self.ssh_opts(), *(extra or []), "-o", "BatchMode=yes", self.target, command]

    def rsh(self) -> str:
        return "ssh " + " ".join(self.ssh_opts()) + " -o BatchMode=yes"

    def run(self, argv: list[str], timeout: float = 60, quiet: bool = False) -> tuple[int, str]:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        if out and not quiet:
            self.log(out, "err" if p.returncode else "")
        return p.returncode, out

    def stream(self, argv: list[str], stdin: str | None = None) -> int:
        p = subprocess.Popen(argv, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if stdin is not None:
            p.stdin.write(stdin); p.stdin.close()
        for ln in p.stdout:
            self.log(ln.rstrip())
        return p.wait()

    def alive(self) -> bool:
        if not self.target:
            return False
        return subprocess.run(["ssh", "-o", f"ControlPath={self.ctl}", "-O", "check", self.target],
                              capture_output=True).returncode == 0

    # ------------------------------------------------------------ steps
    def connect(self, host: str, user: str, password: str) -> None:
        if not SAFE.match(host) or not SAFE.match(user):
            raise ValueError("host and user may hold letters, digits, dots, dashes and underscores only")
        self.disconnect(quiet=True)
        self.target = f"{user}@{host}"
        self.log(f"connecting to {self.target}", "step")
        argv = ["ssh", *self.ssh_opts(), "-M", "-N", "-f"]
        env = dict(os.environ)
        secret = None
        if password:
            secret = self.dir / "p"                     # read once by the helper, which removes it
            secret.touch(mode=0o600); secret.write_text(password + "\n")
            helper = self.dir / "askpass"
            helper.write_text(f'#!/bin/sh\ncat "{secret}"\nrm -f "{secret}"\n'); os.chmod(helper, 0o700)
            env.update(SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE="force", DISPLAY=env.get("DISPLAY", ":0"))
            argv += ["-o", "PreferredAuthentications=password,keyboard-interactive", "-o", "PubkeyAuthentication=no",
                     "-o", "NumberOfPasswordPrompts=1"]
        else:
            key = Path.home() / ".ssh" / "go2_robot"
            if key.exists():
                argv += ["-i", str(key), "-o", "IdentitiesOnly=yes"]
            argv += ["-o", "BatchMode=yes"]
        try:
            p = subprocess.run([*argv, self.target], env=env, capture_output=True, text=True, timeout=25,
                               stdin=subprocess.DEVNULL, start_new_session=True)
        finally:
            if secret is not None and secret.exists():
                secret.unlink()
        if p.returncode != 0 or not self.alive():
            self.target = None
            raise RuntimeError("no connection: " + (p.stderr.strip().splitlines() or ["ssh failed"])[-1])
        self.stage = "connected"
        self.log("connected", "ok")
        self.inspect()

    def inspect(self) -> None:
        code, out = self.run(self.ssh(
            "echo arch=$(uname -m); echo host=$(hostname); "
            f"test -x {REMOTE}/.venv/bin/python && test -f {REMOTE}/cyclonedds/lib/libddsc.so && echo installed=1; "
            'pgrep -f "[g]o2agent.server --config" >/dev/null && echo server=1; '
            f"test -d {REMOTE} && echo dir=1; echo free=$(df -h /root | tail -1 | awk '{{print $4}}'); "
            "ping -c1 -W2 1.1.1.1 >/dev/null 2>&1 && echo internet=1; true"), quiet=True)
        self.info = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
        self.log("robot: " + ", ".join(f"{k} {v}" for k, v in self.info.items()))
        if self.stage in ("connected", "installed"):
            self.stage = "installed" if self.info.get("installed") else "connected"

    def sync(self) -> None:
        self.run(self.ssh(f"mkdir -p {REMOTE}/vendor"))
        code, _ = self.run(["rsync", "-az", "--exclude", "__pycache__", "-e", self.rsh(),
                            str(ROOT / "go2agent"), str(ROOT / "config"), str(ROOT / "scripts"),
                            str(ROOT / "requirements-robot.txt"), f"{self.target}:{REMOTE}/"], timeout=180)
        if code:
            raise RuntimeError("copying the code failed")

    def install(self) -> None:
        self.log("installing on the robot", "step")
        if not self.info.get("internet"):
            self.log("the robot does not reach the internet: the downloads of the setup will fail", "err")
        code, out = self.run(self.ssh("command -v uv >/dev/null || test -x /root/.local/bin/uv; echo had_uv=$?"), quiet=True)
        had_uv = "had_uv=0" in out
        self.sync()
        self.run(["rsync", "-az", "--exclude", "__pycache__", "--exclude", "*.egg-info", "-e", self.rsh(),
                  str(SDK), f"{self.target}:{REMOTE}/vendor/"], timeout=300)
        self.run(self.ssh(f"test -f {MARK} || echo uv_by_us={0 if had_uv else 1} > {MARK}"))
        code = self.stream(self.ssh(f"bash {REMOTE}/scripts/robot-setup.sh"))
        if code:
            raise RuntimeError(f"robot-setup.sh ended with code {code}")
        self.log("installed", "ok")
        self.inspect()

    def start(self, mode: str, model: str, jev_key: str, voice: bool = True, ears: bool = False) -> None:
        if mode not in ("explore", "map") or not SAFE.match(model):
            raise ValueError("unknown mode or model")
        self.stop(quiet=True)
        self.log(f"starting the server on the robot ({mode})", "step")
        self.sync()
        key = jev_key or os.environ.get("TYPESAFE_API_KEY", "")
        if not key:
            self.log("no Jev key: perception and screening will be unavailable", "err")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if port_open(6333):
            coll, vdir = (f"explore_{stamp.replace('-', '_')}", ROOT / "runs" / "visual" / f"explore-{stamp}") \
                if mode == "explore" else ("go2_robot_frames", ROOT / "runs" / "visual" / "robot")
            self.visual = subprocess.Popen([str(ROOT / "scripts" / "run-tool.sh"), "tools/visual_service.py",
                                            "--collection", coll, "--dir", str(vdir)],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.log(f"visual memory here, collection {coll}")
        else:
            self.log("Qdrant is not running here (docker compose up -d qdrant): no visual memory", "err")
        argv = self.ssh(f"bash {REMOTE}/scripts/robot-serve.sh {mode}",
                        ["-L", "8765:127.0.0.1:8765", "-L", "8766:127.0.0.1:8766", "-R", "6334:127.0.0.1:6334"])
        self.serve = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.serve.stdin.write(key + "\n"); self.serve.stdin.close()
        threading.Thread(target=self._pump, args=(self.serve, "robot"), daemon=True).start()
        for _ in range(60):
            if self.serve.poll() is not None:
                raise RuntimeError("the server on the robot stopped; see the log")
            if port_open(8765):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("the server did not open port 8765 within 30 s")
        env = dict(os.environ, GO2_SSH_CMD=self.rsh())
        self.console = subprocess.Popen(
            [str(ROOT / "scripts" / "run-tool.sh"), "tools/web_ui.py", "--server", "http://127.0.0.1:8765/mcp",
             "--model", model, "--robot", self.target, *(["--explore"] if mode == "explore" else []),
             *(["--robot-voice", "Milena"] if voice else [])],          # else the page speaks, on the laptop
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._pump, args=(self.console, "console"), daemon=True).start()
        for _ in range(40):
            if port_open(8080):
                break
            time.sleep(0.5)
        self.console_url = "http://127.0.0.1:8080"
        if ears:                                        # the robot's own microphone, recognised here
            self.ears = subprocess.Popen([str(ROOT / "scripts" / "run-tool.sh"), "tools/robot_ears.py",
                                          "--robot", self.target], env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)
            threading.Thread(target=self._pump, args=(self.ears, "ears"), daemon=True).start()
        self.stage = "running"
        self.log(f"running; the console is at {self.console_url}", "ok")

    def _pump(self, proc, name: str) -> None:
        for ln in proc.stdout:
            if name == "ears" and "[ears]" not in ln:   # warnings of the speech library
                continue
            if '"POST /mcp HTTP' in ln or "transport.py" in ln or "api.typesafe.ai" in ln:
                continue                                # one line per tool call and per judge call: noise here
            self.log(ln.rstrip() if name == "ears" else f"[{name}] {ln.rstrip()}", "ok" if name == "ears" else "")
        self.log(f"[{name}] ended with code {proc.wait()}", "err" if proc.returncode else "")

    def stop(self, quiet: bool = False) -> None:
        if not quiet:
            self.log("stopping", "step")
        for name in ("ears", "console", "serve", "visual"):
            p = getattr(self, name)
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
            setattr(self, name, None)
        if self.alive():
            self.run(self.ssh('pkill -f "[g]o2agent.server --config"; true'), quiet=True)
            for fwd in (["-L", "8765:127.0.0.1:8765"], ["-L", "8766:127.0.0.1:8766"], ["-R", "6334:127.0.0.1:6334"]):
                subprocess.run(["ssh", "-o", f"ControlPath={self.ctl}", "-O", "cancel", *fwd, self.target],
                               capture_output=True)
        self.console_url = None
        if self.stage == "running":
            self.stage = "installed"
        if not quiet:
            self.log("stopped", "ok")

    def finish(self) -> None:
        self.stop(quiet=True)
        self.log("finishing: journals here, then the robot is cleaned", "step")
        dest = ROOT / "runs" / "onboard"
        dest.mkdir(parents=True, exist_ok=True)
        code, out = self.run(self.ssh(f"test -d {REMOTE}/runs && echo yes || echo no"), quiet=True)
        if "yes" in out:
            code, _ = self.run(["rsync", "-az", "--exclude", "live-current", "-e", self.rsh(),
                                f"{self.target}:{REMOTE}/runs/", f"{dest}/"], timeout=600)
            if code:
                raise RuntimeError("the journals were not copied: nothing was removed from the robot")
            self.log(f"journals copied to {dest}", "ok")
        code, mark = self.run(self.ssh(f"cat {MARK} 2>/dev/null; true"), quiet=True)
        remove = f"rm -rf {REMOTE}"
        if "uv_by_us=1" in mark:
            remove += " /root/.local/bin/uv /root/.local/bin/uvx /root/.local/share/uv /root/.cache/uv"
        else:
            self.log("uv is left on the robot: this page did not install it")
        self.run(self.ssh(remove), timeout=120)
        code, out = self.run(self.ssh(
            f'test -e {REMOTE} && echo LEFT_DIR; pgrep -f "[g]o2agent.server" >/dev/null && echo LEFT_SERVER; echo checked'),
            quiet=True)
        if "LEFT_" in out:
            raise RuntimeError("not clean: " + out.replace("\n", " "))
        self.log("the robot is clean: no /root/go2-agent, no server running", "ok")
        self.disconnect()

    def disconnect(self, quiet: bool = False) -> None:
        if self.target:
            subprocess.run(["ssh", "-o", f"ControlPath={self.ctl}", "-O", "exit", self.target], capture_output=True)
            if not quiet:
                self.log("disconnected", "ok")
        self.target, self.stage, self.info = None, "disconnected", {}

    def close(self) -> None:
        self.stop(quiet=True)
        self.disconnect(quiet=True)
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------ one step at a time, in a thread
    def do(self, name: str, fn, *args) -> bool:
        if self.busy:
            return False
        self.busy = name

        def work():
            try:
                fn(*args)
            except Exception as e:                       # the page shows the reason
                self.log(f"{name} failed: {e}", "err")
            finally:
                self.busy = None
        threading.Thread(target=work, name=name, daemon=True).start()
        return True

    def state(self, after: int) -> dict:
        if self.stage != "disconnected" and not self.busy and not self.alive():
            self.log("the connection to the robot was lost", "err")
            self.target, self.stage, self.info = None, "disconnected", {}
        with self.lock:
            lines = [l for l in self.lines if l["n"] > after]
        return {"stage": self.stage, "busy": self.busy, "target": self.target, "info": self.info,
                "console": self.console_url, "jev_env": bool(os.environ.get("TYPESAFE_API_KEY")),
                "key_file": (Path.home() / ".ssh" / "go2_robot").exists(), "lines": lines}


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def handler(link: Link, port: int):
    page = (Path(__file__).parent / "web_ui" / "robot_link.html").read_text().replace("__TOKEN__", TOKEN)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def _local(self) -> bool:                        # this page only: its host, and its token for changes
            return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self._local():
                return self._json({"error": "forbidden"}, 403)
            if self.path == "/":
                body = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers(); self.wfile.write(body)
            elif self.path.startswith("/api/state"):
                m = re.search(r"after=(\d+)", self.path)
                self._json(link.state(int(m.group(1)) if m else 0))
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._local() or self.headers.get("X-Link-Token") != TOKEN:
                return self._json({"error": "forbidden"}, 403)
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            step = self.path.rsplit("/", 1)[-1]
            if step == "connect":
                ok = link.do("connect", link.connect, str(req.get("host", "")).strip(), str(req.get("user", "root")).strip(),
                             str(req.get("password", "")))
            elif link.stage == "disconnected":
                return self._json({"error": "connect first"}, 409)
            elif step == "install":
                ok = link.do("install", link.install)
            elif step == "start":
                ok = link.do("start", link.start, str(req.get("mode", "explore")), str(req.get("model", "sonnet")),
                             str(req.get("jev_key", "")).strip(), bool(req.get("voice", True)),
                             bool(req.get("ears", False)))
            elif step == "stop":
                ok = link.do("stop", link.stop)
            elif step == "finish":
                ok = link.do("finish", link.finish)
            elif step == "disconnect":
                ok = link.do("disconnect", lambda: (link.stop(quiet=True), link.disconnect()))
            else:
                return self._json({"error": "unknown step"}, 404)
            self._json({"ok": ok, "busy": link.busy})

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    link = Link()

    def leave(*_):                                     # a plain kill also stops the server and disconnects
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    signal.signal(signal.SIGINT, leave)                # started in the background, SIGINT would be ignored
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), handler(link, a.port))
    print(f"robot link: http://127.0.0.1:{a.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print("bye")


if __name__ == "__main__":
    main()
