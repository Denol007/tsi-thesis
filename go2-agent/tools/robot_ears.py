#!/usr/bin/env python3
"""The robot's ears: speech heard by the Go2's own microphone becomes requests to the agent.

  scripts/run-tool.sh tools/robot_ears.py            (tools/robot_link.py starts it by itself)

The sound comes from the robot over SSH (arecord, 16 kHz mono) and is recognised here, on the
laptop, by a local Whisper model; nothing is stored on the robot. What is heard goes to the
operator console (tools/web_ui.py) over its local HTTP interface:

  "stop", "стоп", "стой"          at any moment: the robot is stopped and the agent interrupted
  "yes" / "no", "да" / "нет"      only while the safety layer waits for the operator: the answer
  "robot, ...", "робот, ..."      a request to the agent; speech without the call word is ignored

While the robot itself speaks the ears are closed (runs/voice-speaking, written by the console),
so it does not answer its own voice. A spoken "yes" is weaker than a click: anyone in the room
can say it. The questions of the safety layer are still asked and still time out.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATE, FRAME = 16000, 1600                       # 0.1 s frames
SPEAKING = ROOT / "runs" / "voice-speaking"     # holds the time until which the robot talks
STOP = re.compile(r"\b(stop|halt|стоп|стой|стоять|остановись|хватит)\b", re.I)
YES = re.compile(r"^\W*(yes|yeah|ok|okay|allow|go ahead|да|ага|разрешаю|можно|давай|иди)\b", re.I)
NO = re.compile(r"^\W*(no|nope|deny|cancel|нет|не надо|нельзя|запрещаю|отмена)\b", re.I)
CALL = re.compile(r"^\W*(?:hey\s+|эй\s+|ok\s+|so\s+)?(robot|robots|robert|ro-bot|робот|рубот|робо|роберт)\b[\s,.:!-]*", re.I)


def post(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read() or b"{}")
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def pending(base: str) -> list[dict]:
    try:
        with urllib.request.urlopen(base + "/api/state?after=99999999", timeout=4) as r:
            return json.loads(r.read()).get("pending") or []
    except Exception:
        return []


def robot_talks() -> bool:
    try:
        return time.time() < float(SPEAKING.read_text())
    except (OSError, ValueError):
        return False


def route(text: str, base: str, sure: bool = True) -> str:
    if STOP.search(text):
        return f"STOP -> {post(base, '/api/stop', {}).get('how', 'sent')}"
    tokens = re.findall(r"\w+", text.lower())
    qs = pending(base)
    if YES.search(text) or NO.search(text):
        # an answer to the safety layer is taken only from one or two clear words: noise makes
        # the model repeat itself ("No. No. No."), and a "yes" must never come from noise
        if not qs:
            return "ignored (no question is waiting)"
        if len(tokens) > 3 or len(set(tokens)) < len(tokens) or not sure:
            return "ignored (not a clear yes or no)"
        yes = bool(YES.search(text))
        r = post(base, "/api/answer", {"id": qs[0]["id"], "approve": yes})
        return f"answer {'yes' if yes else 'no'} to \"{qs[0].get('message', '')[:60]}\" -> {r}"
    m = CALL.match(text)
    if m and text[m.end():].strip():
        said = text[m.end():].strip()
        r = post(base, "/api/say", {"text": said})
        if not r.get("ok") and "409" in str(r.get("error")):          # the agent is busy: a new request cuts in
            post(base, "/api/interrupt", {})
            time.sleep(1.5)
            r = post(base, "/api/say", {"text": said})
            return f"request (interrupted the previous one) -> {'sent' if r.get('ok') else r.get('error')}"
        return f"request -> {'sent' if r.get('ok') else r.get('error')}"
    return "ignored (no call word)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--console", default="http://127.0.0.1:8080")
    ap.add_argument("--robot", default="root@192.168.88.55")
    ap.add_argument("--model", default=os.environ.get("GO2_WHISPER", "base"), help="base (145 MB) or small (480 MB, more exact)")
    a = ap.parse_args()

    from faster_whisper import WhisperModel
    print(f"[ears] loading the speech model '{a.model}'", flush=True)
    model = WhisperModel(a.model, device="cpu", compute_type="int8")

    ssh = shlex.split(os.environ["GO2_SSH_CMD"]) if os.environ.get("GO2_SSH_CMD") else None
    if ssh is None:
        ctl = sorted(Path("/tmp").glob("go2l-*/c"))
        ssh = ["ssh", "-o", f"ControlPath={ctl[-1]}", "-o", "BatchMode=yes"] if ctl else \
              ["ssh", "-i", str(Path.home() / ".ssh" / "go2_robot"), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes"]
    mic = subprocess.Popen(ssh + [a.robot, f"arecord -q -f S16_LE -r {RATE} -c 1 -t raw -"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    print("[ears] listening: say 'robot, ...' for a request, 'stop' to stop, 'yes' or 'no' to a question", flush=True)

    recent, pre, speech, quiet, loud = [], [], [], 0, 0
    while True:
        raw = mic.stdout.read(FRAME * 2)
        if len(raw) < FRAME * 2:
            sys.exit("[ears] the microphone stream ended")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        rms = float(np.sqrt((x ** 2).mean()))
        if robot_talks():                               # its own voice is not a request
            pre, speech, quiet, loud = [], [], 0, 0
            continue
        recent = (recent + [rms])[-80:]                 # the floor: the quiet tenth of the last 8 s
        floor = float(np.percentile(recent, 10)) if len(recent) >= 10 else rms
        is_loud = rms > max(floor * 2.5, 200.0)
        if not speech:
            pre = (pre + [x])[-4:]
            loud = loud + 1 if is_loud else 0
            if loud >= 2:
                speech, quiet = list(pre), 0
            continue
        speech.append(x)
        quiet = 0 if is_loud else quiet + 1
        if quiet < 8 and len(speech) < 120:             # 0.8 s of silence ends a phrase; 12 s at most
            continue
        audio = np.concatenate(speech) / 32768.0
        pre, speech, quiet, loud = [], [], 0, 0
        if len(audio) < RATE * 0.5:
            continue
        audio = audio * min(20.0, 0.7 / max(float(np.abs(audio).max()), 1e-4))     # the microphone is quiet
        t = time.time()
        _, info = model.transcribe(audio[: RATE * 4], beam_size=1, language=None)
        probs = dict(info.all_language_probs or [])
        lang = "ru" if probs.get("ru", 0) >= probs.get("en", 0) else "en"          # the operator speaks one of two
        # the call word is short and easy to mishear: the model is told what to expect
        # (no "yes" or "no" in it: on motor noise the model repeats its hint, and that would be an answer)
        hint = "Робот, встань. Робот, найди рюкзак." if lang == "ru" else "Robot, stand up. Robot, find the backpack."
        segs, _ = model.transcribe(audio, language=lang, beam_size=5, vad_filter=True, initial_prompt=hint,
                                   hotwords="Робот" if lang == "ru" else "Robot",
                                   condition_on_previous_text=False)
        segs = [s for s in segs if s.no_speech_prob < 0.5 and s.avg_logprob > -1.0]
        text = " ".join(s.text.strip() for s in segs).strip()
        if not text:
            continue
        sure = min(s.avg_logprob for s in segs) > -0.6                 # how sure the model is of its words
        print(f"[ears] heard ({lang}, {time.time() - t:.1f} s): {text!r} -> {route(text, a.console, sure)}", flush=True)


if __name__ == "__main__":
    main()
