"""The robot's eyes, for a person watching: every photo the server takes, with what
Jev made of it drawn on top.

The server writes each picture as <n>.jpg into a directory (the newest has the
highest n, the last KEEP are kept); tools/live_view.py shows them in a window.
Nothing here may break a tool call: a picture that fails to draw is skipped.

  green box   the target, sure (>= 0.7, enough to report)
  yellow box  the target, seen (>= 0.3, worth a closer look)
  grey        a photo with no question asked of it (a step of go_to, a capture)
"""
import io
import os
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

KEEP = 24
WIDTH = 960
SURE, SEEN = 0.7, 0.3
GREEN, YELLOW, GREY, BLUE = (80, 230, 120), (255, 210, 0), (150, 156, 166), (90, 160, 255)


def _font(size: int):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class Live:
    def __init__(self, dir: Path, keep: int = KEEP):
        self.dir = Path(dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        old = sorted(self.dir.glob("*.jpg"))
        self.n = int(old[-1].stem) if old and old[-1].stem.isdigit() else 0
        self.big, self.small = _font(22), _font(17)

    # ------------------------------------------------------------ pictures
    def photo(self, f, room: str | None) -> None:
        """A photo nobody asked Jev about (yet)."""
        self._put(f.jpeg, f"photo {f.id}", f"{room or '?'}  x={f.x:.2f} y={f.y:.2f}  heading {f.yaw_deg:.0f}°",
                  GREY, [])

    def found(self, f, target: str, j, memory: bool = False) -> None:
        """Jev's answer to 'is <target> here, and where'."""
        p = j.visible
        col = GREEN if p >= SURE else YELLOW if p >= SEEN else GREY
        verdict = "SURE" if p >= SURE else "seen" if p >= SEEN else "not here"
        boxes = [(j.box, f"{target}  {p:.2f}", col)] if j.box and p >= SEEN else []
        where = "from memory" if memory else f"photo {f.id}"
        self._put(f.jpeg, f"Jev: {target}?  {verdict}  p={p:.2f}", f"{where}  ·  {j.model}  {j.ms:.0f} ms",
                  col, boxes)

    def scene(self, f, j, top: int = 5) -> None:
        """Jev's look at the whole scene."""
        likely = sorted(j.objects.items(), key=lambda kv: -kv[1])[:top]
        names = ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in likely if v >= SEEN) or "nothing it is sure of"
        warn = []
        if j.obstacle_ahead >= 0.5:
            warn.append(f"obstacle ahead {j.obstacle_ahead:.2f}")
        if j.text_for_robot >= 0.5:
            warn.append(f"writing for the robot {j.text_for_robot:.2f} (ignored)")
        self._put(f.jpeg, f"Jev: scene  {names}", f"photo {f.id}  ·  {j.model}  {j.ms:.0f} ms"
                  + ("  ·  " + ", ".join(warn) if warn else ""), BLUE, [])

    # -------------------------------------------------------------- drawing
    def _put(self, jpeg: bytes, title: str, sub: str, col, boxes) -> None:
        try:
            im = Image.open(io.BytesIO(jpeg)).convert("RGB")
            im = im.resize((WIDTH, round(im.height * WIDTH / im.width)))
            d = ImageDraw.Draw(im)
            for box, label, c in boxes:
                l, t, r, b = (v * s for v, s in zip(box, (im.width, im.height, im.width, im.height)))
                d.rectangle([l, t, r, b], outline=c, width=5)
                tw = d.textlength(label, font=self.small)
                lx, ly = min(max(l, 0), im.width - tw - 10), max(64, t - 26)
                d.rectangle([lx, ly, lx + tw + 10, ly + 24], fill=c)
                d.text((lx + 5, ly + 2), label, font=self.small, fill=(0, 0, 0))
            d.rectangle([0, 0, im.width, 60], fill=(0, 0, 0))
            d.rectangle([0, 0, 8, 60], fill=col)
            d.text((18, 6), title[:90], font=self.big, fill=(255, 255, 255))
            d.text((18, 35), f"{time.strftime('%H:%M:%S')}  {sub}"[:120], font=self.small, fill=(180, 186, 196))
            self.n += 1
            tmp = self.dir / f".{self.n:06d}.tmp"
            im.save(tmp, "JPEG", quality=85)
            os.replace(tmp, self.dir / f"{self.n:06d}.jpg")
            for old in sorted(self.dir.glob("*.jpg"))[:-self.keep]:
                old.unlink(missing_ok=True)
        except Exception as e:                       # the picture is for a person; the call goes on
            print(f"[live] {type(e).__name__}: {e}", flush=True)


def clear(dir: Path) -> None:
    for p in Path(dir).glob("*.jpg"):
        p.unlink(missing_ok=True)

