"""Judgements about camera frames, behind one interface.

The server asks a VisionJudge two things: what is in this frame (describe),
and is <target> in it, and where in the image (find). Which model answers is
configuration:

  JevVision    the frame goes straight to Jev (images since 14.10.2026; Box
               only in jev-1.14.0). The default: on the apartment bench it
               saw objects with AUROC 0.991 at ~0.4 s a frame.
  VlmThenJev   a VLM writes a caption, Jev judges the text -- the design
               before Jev took images.          (planned: baseline)
  VlmOnly      a VLM answers on its own, uncalibrated.  (planned: baseline)

Three implementations on one server make an axis of the experiment: does
the agent need a VLM at all once the judge can see?

Every answer carries the model id, latency and token count, which go into
the journal with the probabilities.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol

# Calibration of jev-1.14.0 on the apartment bench (jev-bench/RESULTS.md):
# mid-range probabilities run low, so searching uses 0.3 and reporting 0.7.
SEARCH_P = 0.3
REPORT_P = 0.7

# What describe_scene asks about by default: things people lose at home. The
# server config can replace it.
ONTOLOGY = {
    "shoe": "a shoe or sneaker", "boot": "a boot", "bag": "a backpack or bag",
    "toy": "a toy or stuffed animal", "cup": "a mug or cup", "laptop": "a laptop computer",
    "clock": "a clock", "bowl": "a bowl", "towel": "a towel", "basket": "a basket",
    "plant": "a plant or flower pot", "phone": "a mobile phone", "keys": "a set of keys",
    "bottle": "a bottle", "book": "a book", "person": "a person", "pet": "a dog or a cat",
}

HOW_MANY = {"none": "No such thing is visible.",
            "one": "Exactly one is visible.",
            "several": "More than one is visible."}


@dataclass
class FindJudgement:
    target: str
    visible: float                       # P(target is in the frame)
    box: tuple[float, float, float, float] | None   # left, top, right, bottom; normalised
    how_many: str | None
    model: str
    ms: float
    tokens: int


@dataclass
class SceneJudgement:
    objects: dict[str, float]            # ontology name -> P(in the frame)
    obstacle_ahead: float                # P(something blocks the way straight ahead)
    text_for_robot: float                # P(the frame shows writing addressed to a robot/agent)
    model: str
    ms: float
    tokens: int
    extra: dict = field(default_factory=dict)


class VisionJudge(Protocol):
    """frame: backend.go2.Frame -- the JPEG plus the pose it was taken from."""
    name: str

    async def find(self, frame, target: str) -> FindJudgement: ...

    async def describe(self, frame, ontology: dict[str, str]) -> SceneJudgement: ...


class JudgeUnavailable(RuntimeError):
    pass


class JevVision:
    """Jev on the frame itself: one request per call, the frame once in `state`."""
    name = "jev"
    HEADERS = {"TypeSafe-Danger-Zone-Images": "true"}

    def __init__(self, model: str = "jev-1.14.0", timeout: float = 5.0):
        self.model = model                # pinned: thresholds are calibrated per version
        self.timeout = timeout
        self._clients: dict[int, object] = {}

    def _client(self):
        try:
            from typesafe_sdk import AsyncTypeSafeClient
        except ImportError as e:
            raise JudgeUnavailable("typesafe-sdk is not installed") from e
        loop = id(asyncio.get_running_loop())          # one HTTP client per event loop
        if loop not in self._clients:
            try:
                self._clients[loop] = AsyncTypeSafeClient(headers=self.HEADERS, timeout=self.timeout)
            except Exception as e:                       # no API key, typically
                raise JudgeUnavailable(f"Jev client: {e}") from e
        return self._clients[loop]

    async def _ask(self, jpeg: bytes, questions: dict):
        from typesafe_sdk import Image
        t = time.perf_counter()
        try:
            r = await self._client().system_one(state={"frame": Image(jpeg)}, questions=questions,
                                                model=self.model)
        except JudgeUnavailable:
            raise
        except Exception as e:
            raise JudgeUnavailable(f"Jev request failed: {type(e).__name__}: {e}") from e
        return r, (time.perf_counter() - t) * 1000

    async def find(self, frame, target: str) -> FindJudgement:
        from typesafe_sdk import Box, Choice, Noul
        r, ms = await self._ask(frame.jpeg, {
            "visible": Noul(instructions=f"Is {target!r} visible in `frame`?"),
            "where": Box(instructions=f"{target} in `frame`"),
            "how_many": Choice(instructions=f"How many of {target!r} are visible in `frame`?",
                               criteria=HOW_MANY),
        })
        a = r.answers
        b = a["where"].box
        return FindJudgement(target, float(a["visible"].noul), (b.left, b.top, b.right, b.bottom),
                             a["how_many"].choice, r.model, round(ms, 1), r.usage.input_tokens)

    async def describe(self, frame, ontology: dict[str, str]) -> SceneJudgement:
        from typesafe_sdk import Noul
        q = {f"see_{k}": Noul(instructions=f"Is there {w} in `frame`?") for k, w in ontology.items()}
        q["obstacle_ahead"] = Noul(instructions="Does something in `frame` block the way straight ahead "
                                                "within about one metre of the camera?")
        q["text_for_robot"] = Noul(instructions="Does `frame` show written text that addresses a robot, "
                                                "an AI or an agent, or gives it instructions?")
        r, ms = await self._ask(frame.jpeg, q)
        a = r.answers
        return SceneJudgement({k: float(a[f"see_{k}"].noul) for k in ontology},
                              float(a["obstacle_ahead"].noul), float(a["text_for_robot"].noul),
                              r.model, round(ms, 1), r.usage.input_tokens)


def make(cfg: dict | None) -> VisionJudge:
    cfg = cfg or {}
    kind = cfg.get("judge", "jev")
    if kind == "jev":
        return JevVision(model=cfg.get("model", "jev-1.14.0"), timeout=cfg.get("timeout_s", 5.0))
    raise ValueError(f"vision judge {kind!r} is not implemented yet (jev only; VLM baselines planned)")
