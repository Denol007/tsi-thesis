"""The live view: each photo becomes a picture in the directory, newest last, with
Jev's box drawn where Jev put it; old pictures go."""
import io

from PIL import Image

from go2agent.backend.go2 import Frame
from go2agent.judge.vision import FindJudgement, SceneJudgement
from go2agent.live import Live


def frame(i=1):
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), (40, 40, 40)).save(buf, "JPEG")
    return Frame(f"f{i}", buf.getvalue(), 1280, 720, 1000.0 + i, 1.0, 2.0, 90.0)


def test_pictures(tmp_path):
    lv = Live(tmp_path, keep=3)
    f = frame()
    lv.photo(f, "kitchen")
    lv.found(f, "dog bowl", FindJudgement("dog bowl", 0.91, (0.5, 0.5, 0.75, 0.9), "one", "jev-1.14.0", 800, 0))
    lv.found(f, "towel", FindJudgement("towel", 0.05, None, "none", "jev-1.14.0", 700, 0), memory=True)
    lv.scene(f, SceneJudgement({"sofa": 0.9, "tv": 0.6}, 0.1, 0.8, "jev-1.14.0", 900, 0))
    files = sorted(tmp_path.glob("*.jpg"))
    assert [p.stem for p in files] == ["000002", "000003", "000004"]       # keep=3
    assert not list(tmp_path.glob(".*.tmp"))
    im = Image.open(files[0]).convert("RGB")                               # the bowl, sure: a green box
    assert im.width == 960
    r, g, b = im.getpixel((int(0.5 * 960) + 1, int(0.7 * im.height)))
    assert g > 180 and r < 140, (r, g, b)
    assert Live(tmp_path).n == 4                                           # a restart carries on counting
