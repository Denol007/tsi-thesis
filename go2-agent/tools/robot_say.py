#!/usr/bin/env python3
"""Say something through the robot's own speaker.

  tools/robot_say.py "Привет, я готов"            # macOS voice Milena
  tools/robot_say.py --voice Yuri "..."            # another installed voice (say -v '?')
  tools/robot_say.py --wav file.wav                # a ready recording

The laptop makes the speech (macOS `say`), the robot only plays it: the WAV goes over SSH
and go2agent/voice.py hands it to Unitree's audiohub megaphone. Needs the server installed
on the robot (scripts/robot-setup.sh) and SSH key access.
"""
import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REMOTE = "/root/go2-agent"
VOLUME = 0.45        # 0..1: how loud the speech is made here; the robot's own mixer is left alone


def synth(text: str, voice: str, rate: int, out: Path) -> None:
    aiff = out.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(aiff), text], check=True)
    # 22.05 kHz mono 16-bit: small enough to send in a few blocks, plenty for speech.
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", str(aiff), str(out)], check=True)
    aiff.unlink()


def quieter(wav: Path, volume: float) -> None:
    """Scale the samples of a 16-bit WAV in place."""
    import wave
    import numpy as np
    with wave.open(str(wav), "rb") as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    x = (np.frombuffer(frames, dtype="<i2").astype(np.float32) * max(0.0, min(1.0, volume))).astype("<i2")
    with wave.open(str(wav), "wb") as w:
        w.setparams(params)
        w.writeframes(x.tobytes())


def say(text: str | None = None, wav: Path | None = None, voice: str = "Milena", rate: int = 175,
        volume: float = VOLUME, robot: str = "root@192.168.88.55", key: Path = Path.home() / ".ssh" / "go2_robot") -> str:
    ssh = ["ssh", "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
    if os.environ.get("GO2_SSH_CMD"):               # tools/robot_link.py: its shared connection
        ssh = shlex.split(os.environ["GO2_SSH_CMD"])
    with tempfile.TemporaryDirectory() as d:
        if wav is None:
            wav = Path(d) / "say.wav"
            synth(text, voice, rate, wav)
            quieter(wav, volume)
        data = wav.read_bytes()
    r = subprocess.run(ssh + [robot,
                              f"mkdir -p {REMOTE}/runs && cat > {REMOTE}/runs/say.wav && cd {REMOTE} && "
                              f"CYCLONEDDS_HOME={REMOTE}/cyclonedds LD_LIBRARY_PATH={REMOTE}/cyclonedds/lib "
                              f"PYTHONPATH={REMOTE} .venv/bin/python -m go2agent.voice runs/say.wav"],
                       input=data, capture_output=True)
    out = r.stdout.decode().strip().splitlines()
    if r.returncode != 0 or not out:
        raise RuntimeError(r.stderr.decode()[-400:] or "no answer from the robot")
    return out[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--voice", default="Milena")
    ap.add_argument("--rate", type=int, default=175)
    ap.add_argument("--volume", type=float, default=VOLUME, help="0..1")
    ap.add_argument("--robot", default="root@192.168.88.55")
    a = ap.parse_args()
    if not a.text and not a.wav:
        sys.exit("give a text or --wav")
    print(say(a.text, a.wav, a.voice, a.rate, a.volume, a.robot))


if __name__ == "__main__":
    main()
