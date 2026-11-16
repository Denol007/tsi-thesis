#!/usr/bin/env python3
"""A window with the robot's eyes: the newest photo the go2-mcp server took, with
Jev's boxes on it, and the few before it underneath (look_around's four headings).

  .venv/bin/python tools/live_view.py                 # watches runs/live
  .venv/bin/python tools/live_view.py --dir some/dir

tools/chat.py opens it by itself. The server draws the pictures (go2agent/live.py);
this only shows the files as they appear.
"""
import argparse
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
STRIP = 4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "runs" / "live")
    ap.add_argument("--every-ms", type=int, default=250)
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    root.title("Go2 — what the robot sees (Jev)")
    root.configure(bg="black")
    root.geometry("980x780")
    strip = tk.Frame(root, bg="black")
    strip.pack(side="bottom", fill="x")
    big = tk.Label(root, bg="black", fg="#888", text="waiting for the first photo…", font=("Helvetica", 18))
    big.pack(fill="both", expand=True)
    smalls = [tk.Label(strip, bg="black") for _ in range(STRIP)]
    for s in smalls:
        s.pack(side="left", padx=2, pady=2, expand=True)
    shown = {"files": None, "size": None}
    keep = []                      # Tk drops images that nothing refers to

    def fit(im: Image.Image, w: int, h: int) -> Image.Image:
        k = min(w / im.width, h / im.height)
        return im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))

    def tick() -> None:
        try:
            files = sorted(a.dir.glob("*.jpg"))[-(STRIP + 1):]
            size = (big.winfo_width(), big.winfo_height(), root.winfo_width())
            if files and (files != shown["files"] or size != shown["size"]):
                shown.update(files=files, size=size)
                keep.clear()
                newest = Image.open(files[-1])
                im = ImageTk.PhotoImage(fit(newest, max(size[0] - 6, 100), max(size[1] - 6, 100)))
                big.configure(image=im, text="")
                keep.append(im)
                older = files[:-1][::-1]
                tw = max(60, size[2] // STRIP - 6)
                for i, s in enumerate(smalls):
                    if i < len(older):
                        t = ImageTk.PhotoImage(fit(Image.open(older[i]), tw, tw * 9 // 16))
                        s.configure(image=t)
                        keep.append(t)
                    else:
                        s.configure(image="")
        except (OSError, tk.TclError):                  # a file pruned under us: next tick
            shown["files"] = None
        root.after(a.every_ms, tick)

    root.after(100, tick)
    root.lift()
    root.attributes("-topmost", True)
    root.after(1500, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
