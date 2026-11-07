"""Episodic visual memory: every frame the robot saw, searchable by words.

The sighting memory (sightings.py) knows only what the agent asked to find.
This one keeps the frames themselves, so "where is my mug?" can be answered
about a mug the robot walked past while doing something else:

  1. index: a frame and its pose -> a CLIP image embedding -> Qdrant; the
     JPEG and the LiDAR obstacles of that moment go to disk next to it (the
     LiDAR is what places things standing on furniture);
  2. recall: the question -> a CLIP text embedding -> the k nearest frames
     (Qdrant: recall, cheap and approximate);
  3. Jev looks at those frames -- is it there, and the Box where (precision,
     and the honest "not seen" when none of them shows it) -- and the camera
     geometry puts it on the map. That is the vector + Jev split decided in
     September, over pictures now that Jev sees them.

Qdrant runs on the laptop in Docker (docker-compose.yml), not on the robot;
CLIP runs in the server's process. Indexing happens in a background thread
so it never holds up a motion.
"""
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COLLECTION = "go2_frames"
SAME_VIEW = (0.25, 15.0)       # m, deg: a frame this close to the last one indexed adds nothing


class ClipEmbedder:
    """open_clip ViT-B-32 (LAION-2B): 512-d, image and text in one space."""
    dim = 512

    def __init__(self, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str | None = None):
        import open_clip
        import torch
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model)
        self._lock = threading.Lock()

    def image(self, jpeg: bytes) -> np.ndarray:
        import io
        from PIL import Image
        im = self.preprocess(Image.open(io.BytesIO(jpeg)).convert("RGB")).unsqueeze(0).to(self.device)
        with self._lock, self.torch.no_grad():
            v = self.model.encode_image(im)
        v = v / v.norm(dim=-1, keepdim=True)
        return v[0].float().cpu().numpy()

    def text(self, text: str) -> np.ndarray:
        tok = self.tokenizer([text]).to(self.device)
        with self._lock, self.torch.no_grad():
            v = self.model.encode_text(tok)
        v = v / v.norm(dim=-1, keepdim=True)
        return v[0].float().cpu().numpy()


@dataclass
class StoredFrame:
    """A frame back from the memory: what a VisionJudge and camera.locate need."""
    id: str
    jpeg: bytes
    x: float
    y: float
    yaw_deg: float
    body_height: float
    t: float
    room: str | None
    mission: str | None
    obstacles: np.ndarray            # LiDAR obstacles (body frame, x y height) when it was taken
    score: float = 0.0               # similarity to the query


class VisualMemory:
    def __init__(self, store_dir: str | Path, embedder, url: str | None = "http://localhost:6333",
                 client=None, collection: str = COLLECTION):
        """url: the Qdrant server; client: an existing QdrantClient instead (tests use ":memory:")."""
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.qdrant = client or QdrantClient(url=url, timeout=5)
        self.collection = collection
        if not self.qdrant.collection_exists(collection):
            self.qdrant.create_collection(collection, vectors_config=VectorParams(size=embedder.dim,
                                                                                   distance=Distance.COSINE))
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._last: tuple[float, float, float] | None = None
        self.indexed = 0
        self.dropped = 0
        self._worker = threading.Thread(target=self._run, name="visual-memory", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------ indexing
    def offer(self, frame, room: str | None, mission: str | None, obstacles: np.ndarray) -> bool:
        """Queue a frame for indexing unless it shows what the last one did. Never
        blocks: when the indexer falls behind, frames are dropped and counted."""
        if self._last is not None:
            x, y, yaw = self._last
            dyaw = abs((frame.yaw_deg - yaw + 180) % 360 - 180)
            if np.hypot(frame.x - x, frame.y - y) < SAME_VIEW[0] and dyaw < SAME_VIEW[1]:
                return False
        self._last = (frame.x, frame.y, frame.yaw_deg)
        try:
            self._q.put_nowait((frame, room, mission, np.asarray(obstacles, dtype=np.float32)))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self) -> None:
        from qdrant_client.models import PointStruct
        while True:
            frame, room, mission, obs = self._q.get()
            try:
                vec = self.embedder.image(frame.jpeg)
                (self.dir / f"{frame.id}.jpg").write_bytes(frame.jpeg)
                np.save(self.dir / f"{frame.id}.npy", obs)
                self.qdrant.upsert(self.collection, [PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, frame.id)), vector=vec.tolist(),
                    payload={"frame_id": frame.id, "x": frame.x, "y": frame.y, "yaw_deg": frame.yaw_deg,
                             "body_height": frame.body_height, "t": frame.t, "room": room,
                             "mission": mission})])
                self.indexed += 1
            except Exception as e:                       # never take the server down
                print(f"[visual-memory] indexing {frame.id} failed: {e!r}", flush=True)
            finally:
                self._q.task_done()

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued is indexed (tests, shutdown)."""
        t0 = time.monotonic()
        while self._q.unfinished_tasks and time.monotonic() - t0 < timeout:
            time.sleep(0.05)

    # -------------------------------------------------------------- search
    def search(self, text: str, k: int = 8) -> list[StoredFrame]:
        hits = self.qdrant.query_points(self.collection, query=self.embedder.text(text).tolist(),
                                        limit=k, with_payload=True).points
        out = []
        for h in hits:
            p = h.payload
            jpg, npy = self.dir / f"{p['frame_id']}.jpg", self.dir / f"{p['frame_id']}.npy"
            if not jpg.exists():
                continue
            obs = np.load(npy) if npy.exists() else np.zeros((0, 3), dtype=np.float32)
            out.append(StoredFrame(p["frame_id"], jpg.read_bytes(), p["x"], p["y"], p["yaw_deg"],
                                   p["body_height"], p["t"], p.get("room"), p.get("mission"), obs,
                                   round(float(h.score), 4)))
        return out

    def count(self) -> int:
        return self.qdrant.count(self.collection).count
