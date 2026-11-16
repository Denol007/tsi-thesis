"""The robot's own speaker: play a WAV through Unitree's audiohub "megaphone" (the app's
walkie-talkie). Runs ON the robot.

The audio player service listens on rt/api/audiohub/request: 4001 enters megaphone mode,
4003 uploads a WAV as base64 blocks ({current_block_index, total_block_number,
block_content}) and plays it when the last block arrives, 4002 leaves the mode (which also
cuts the playback, so it is sent after the sound is over). There is no speech synthesis on
the robot: the WAV comes from the laptop (tools/robot_say.py).

  python -m go2agent.voice file.wav [--interface eth0]
"""
import argparse
import base64
import json
import time
import wave

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.rpc.client import Client

ENTER, EXIT, UPLOAD = 4001, 4002, 4003
BLOCK = 16 * 1024            # base64 characters per block


class Megaphone(Client):
    def __init__(self):
        super().__init__("audiohub", False)

    def Init(self):
        self._SetApiVerson("1.0.0.1")
        for api in (ENTER, EXIT, UPLOAD):
            self._RegistApi(api, 0)

    def play(self, wav_path: str, wait: bool = True) -> dict:
        with wave.open(wav_path, "rb") as w:
            seconds = w.getnframes() / w.getframerate()
        b64 = base64.b64encode(open(wav_path, "rb").read()).decode()
        blocks = [b64[i:i + BLOCK] for i in range(0, len(b64), BLOCK)]
        codes = [self._Call(ENTER, "{}")[0]]
        for i, blk in enumerate(blocks, 1):
            codes.append(self._Call(UPLOAD, json.dumps({"current_block_index": i,
                                                        "total_block_number": len(blocks),
                                                        "block_content": blk}))[0])
        if wait:
            time.sleep(seconds + 0.6)
            codes.append(self._Call(EXIT, "{}")[0])
        return {"seconds": round(seconds, 2), "blocks": len(blocks), "codes": sorted(set(codes))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--interface", default="eth0")
    a = ap.parse_args()
    ChannelFactoryInitialize(0, a.interface)
    m = Megaphone()
    m.SetTimeout(5.0)
    m.Init()
    print(json.dumps(m.play(a.wav)))


if __name__ == "__main__":
    main()
