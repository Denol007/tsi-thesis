"""What the robot has seen, and where: the first, simple semantic memory.

Every time find_object, look_around or approach sees something (Jev's P at
least the search threshold, with a place on the floor), a sighting is kept:

  symbolic  what was asked for, in the agent's words ("white sneaker")
  explicit  where on the map (x, y), how sure Jev was, the frame it was in
  implicit  the room, and the nearest named place ("by the shoe_rack")

-- the three models of the TOSM ontology (Joo et al., 2020), without the
ontology. Sightings are appended to a JSONL file and read back on start, so
the memory outlives a mission and a server restart: "where did you see my
boot?" works the next day.

recall() matches words for now. The planned memory (vector search for
recall, then Jev to rerank and to say whether the answer is there at all)
replaces it behind the same call.
"""
import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ..world import World

NEAR = 1.5            # m: within this a named place describes where a thing is
SAME_SPOT = 0.5       # m: a new sighting this close to an old one of the same thing replaces it
STOP = {"a", "an", "the", "my", "your", "of", "and", "or", "with", "on", "in", "at", "to", "is", "are",
        "was", "were", "it", "they", "them", "where", "what", "did", "do", "you", "i", "me", "see", "seen",
        "saw", "find", "found", "last", "pair", "some", "any", "please"}


def words(text: str) -> set[str]:
    """Content words, singular: 'Where are my sneakers?' -> {'sneaker'}."""
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        out.add(w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w)
    return out


@dataclass
class Sighting:
    what: str
    x: float
    y: float
    room: str | None
    near: str | None            # the nearest named place within NEAR
    p: float
    frame_id: str
    t: float                    # unix time
    mission: str | None = None

    def to_json(self) -> dict:
        return asdict(self)


class SightingMemory:
    def __init__(self, world: World, path: str | Path | None = None):
        self.world = world
        self.path = Path(path) if path else None
        self._items: list[Sighting] = []
        self._photos: dict[str, bytes] = {}       # without a path: in memory only
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self._items.append(Sighting(**json.loads(line)))
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def save_photo(self, frame_id: str, jpeg: bytes) -> None:
        """Keep the frame a sighting was made in: the camera's frame store only
        holds the last 64, the memory's photos stay."""
        if self.path:
            d = self.path.parent / "photos"
            d.mkdir(exist_ok=True)
            f = d / f"{frame_id}.jpg"
            if not f.exists():
                f.write_bytes(jpeg)
        else:
            self._photos[frame_id] = jpeg

    def photo(self, frame_id: str) -> bytes | None:
        if self.path:
            f = self.path.parent / "photos" / f"{frame_id}.jpg"
            return f.read_bytes() if f.exists() else None
        return self._photos.get(frame_id)

    def near_place(self, x: float, y: float) -> str | None:
        best = min(self.world.places.values(), key=lambda p: math.hypot(p.x - x, p.y - y), default=None)
        if best and math.hypot(best.x - x, best.y - y) <= NEAR and not best.name.startswith("door_"):
            return best.name
        return None

    def add(self, what: str, x: float, y: float, p: float, frame_id: str, mission: str | None = None,
            t: float | None = None) -> Sighting:
        """t: when it was seen (the frame's time); now by default."""
        s = Sighting(what, round(x, 2), round(y, 2), self.world.room_of(x, y), self.near_place(x, y),
                     round(p, 3), frame_id, round(t if t is not None else time.time(), 1), mission)
        with self._lock:
            # The same thing seen again at the same spot: keep the newest only.
            self._items = [o for o in self._items
                           if not (words(o.what) == words(what) and math.hypot(o.x - x, o.y - y) < SAME_SPOT)]
            self._items.append(s)
            if self.path:
                with self.path.open("a") as f:
                    f.write(json.dumps(s.to_json()) + "\n")
        return s

    def all(self) -> list[Sighting]:
        with self._lock:
            return list(self._items)

    def recall(self, query: str, limit: int = 3) -> list[tuple[float, Sighting]]:
        """Sightings whose description shares words with the query, best first:
        more shared words, then surer, then more recent."""
        q = words(query)
        scored = []
        for s in self.all():
            overlap = len(q & words(s.what)) / max(len(q), 1)
            if overlap > 0:
                scored.append((overlap, s))
        scored.sort(key=lambda r: (r[0], r[1].p, r[1].t), reverse=True)
        return scored[:limit]


class JevRecall:
    """Jev picks the sighting a question is about: a Choice among what has been
    seen (each described as what, room and nearby place) plus "none", and a
    Noul for whether the answer is there at all. It knows that a 'bag' may be
    the 'blue backpack' that word matching misses. Up to 254 distinct things;
    beyond that, a vector search narrows them down first (planned)."""
    name = "jev"

    def __init__(self, model: str = "jev-1.14.0", timeout: float = 5.0):
        self.model, self.timeout = model, timeout
        self._clients: dict[int, object] = {}

    def _client(self):
        import asyncio
        from typesafe_sdk import AsyncTypeSafeClient
        loop = id(asyncio.get_running_loop())
        if loop not in self._clients:
            self._clients[loop] = AsyncTypeSafeClient(timeout=self.timeout)
        return self._clients[loop]

    async def pick(self, query: str, sightings: list[Sighting]) -> tuple[int | None, float, float, dict]:
        """-> (index into sightings or None, P(answer is there), choice confidence, raw probabilities)."""
        from typesafe_sdk import Choice, Noul
        cands = sightings[-254:]
        crit = {f"s{i}": f"{s.what}, seen in the {s.room or 'apartment'}"
                         + (f" near the {s.near.replace('_', ' ')}" if s.near else "")
                for i, s in enumerate(cands)}
        crit["none"] = "None of these is what `query` asks about."
        listing = "\n".join(f"- {v}" for k, v in crit.items() if k != "none")
        r = await self._client().system_one(
            state={"query": query, "seen": listing},
            questions={"which": Choice(instructions="Which of the things in `seen` does `query` ask about?",
                                       criteria=crit),
                       "exists": Noul(instructions="One of the things in `seen` is what `query` asks about.")},
            model=self.model)
        a = r.answers
        pick = a["which"].choice
        idx = None if pick == "none" else int(pick[1:]) + len(sightings) - len(cands)
        return idx, float(a["exists"].noul), float(a["which"].confidence), dict(a["which"].probabilities)
