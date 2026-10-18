"""The map the agent is allowed to know: named places and room bounds.

Loaded from the waypoints JSON contract (go2-mujoco-sim generates one for the
apartment; on the real robot the same format is recorded on site). Object
positions are deliberately NOT part of it -- the ground-truth file is for the
grader only and nothing here reads it.
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Place:
    name: str
    x: float
    y: float
    yaw: float          # degrees, heading to arrive with
    room: str
    description: str


class World:
    def __init__(self, places: list[Place], rooms: dict[str, dict], frame: str = ""):
        self.places = {p.name: p for p in places}
        self.rooms = rooms
        self.frame = frame

    @classmethod
    def load(cls, path: str | Path) -> "World":
        meta = json.loads(Path(path).read_text())
        if "objects" in meta:
            raise ValueError(f"{path} carries object positions; the agent must not get ground truth")
        return cls([Place(**w) for w in meta["waypoints"]], meta["rooms"], meta.get("frame", ""))

    def room_of(self, x: float, y: float) -> str | None:
        for name, b in self.rooms.items():
            if b["x"][0] <= x <= b["x"][1] and b["y"][0] <= y <= b["y"][1]:
                return name
        return None

    def to_json(self) -> dict:
        return {"frame": self.frame,
                "places": [vars(p) for p in self.places.values()],
                "rooms": self.rooms}
