#!/usr/bin/env python3
"""Unitree Go2 RC remote — native Tk window.

Publishes rt/wirelesscontroller at 50 Hz with the real WirelessController_ type
and xKeySwitch bit layout, so the sim (and the Unitree userland) cannot tell it
from the physical remote.

  python rc_tk.py
"""
import os, sys, time, threading, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import tkinter as tk
from go2_dds import participant, writer, WirelessController_, KEYS, RELIABLE
import behaviors as BEH

MODIFIERS = ("L1", "L2", "R1", "R2")   # latched, because one mouse pointer cannot
                                        # hold a shoulder button and click a face
                                        # button at the same time

BG, PANEL, BTN, BTN_ON, TXT, ACC = "#14161a", "#2a2d33", "#3a3e46", "#5bc0f8", "#e6e8ec", "#5bc0f8"
MIN_HOLD = 0.12          # latch, so a fast click cannot fall between 50 Hz ticks


class Stick(tk.Canvas):
    """Spring-return analog stick."""
    def __init__(self, master, size, on_change, invert_y=True):
        super().__init__(master, width=size, height=size, bg=PANEL,
                         highlightthickness=0)
        self.size, self.r = size, size/2 - 26
        self.cx = self.cy = size/2
        self.on_change, self.invert_y = on_change, invert_y
        self.create_oval(6, 6, size-6, size-6, fill="#191c21", outline="#0a0c0f", width=3)
        self.create_oval(self.cx-3, self.cy-3, self.cx+3, self.cy+3, fill="#3a4049", outline="")
        self.knob = self.create_oval(0, 0, 0, 0, fill="#6b7280", outline="#23262b", width=2)
        self._draw(0, 0)
        self.bind("<Button-1>", self._drag)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)

    def _draw(self, dx, dy):
        k = 24
        x, y = self.cx + dx*self.r, self.cy + dy*self.r
        self.coords(self.knob, x-k, y-k, x+k, y+k)

    def _drag(self, e):
        dx = (e.x - self.cx) / self.r
        dy = (e.y - self.cy) / self.r
        m = math.hypot(dx, dy)
        if m > 1:
            dx, dy = dx/m, dy/m
        self._draw(dx, dy)
        self.on_change(round(dx, 3), round(-dy if self.invert_y else dy, 3))

    def _release(self, _):
        self._draw(0, 0)
        self.on_change(0.0, 0.0)


class Remote:
    def __init__(self, root):
        self.state = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0}
        self.pressed_at = {}
        self.lock = threading.Lock()
        self.btns = {}

        root.title("Unitree Go2 — RC Controller")
        root.configure(bg=BG)
        root.resizable(False, False)

        wrap = tk.Frame(root, bg=PANEL, padx=16, pady=14)
        wrap.pack(padx=14, pady=14)

        sh = tk.Frame(wrap, bg=PANEL); sh.pack(fill="x", pady=(0, 8))
        for n in ("L1", "L2"):
            self._btn(sh, n, side="left")
        for n in ("R1", "R2"):
            self._btn(sh, n, side="right")

        mid = tk.Frame(wrap, bg=PANEL); mid.pack()

        left = tk.Frame(mid, bg=PANEL); left.grid(row=0, column=0, padx=(0, 12))
        self.ls = Stick(left, 160, self._set_left); self.ls.pack()
        dp = tk.Frame(left, bg=PANEL); dp.pack(pady=(8, 0))
        self._btn(dp, "up",    grid=(0, 1), label="▲")
        self._btn(dp, "left",  grid=(1, 0), label="◀")
        self._btn(dp, "down",  grid=(2, 1), label="▼")
        self._btn(dp, "right", grid=(1, 2), label="▶")
        row = tk.Frame(left, bg=PANEL); row.pack(pady=(8, 0))
        self._btn(row, "select", side="left", label="SELECT")
        self._btn(row, "F1", side="left")

        centre = tk.Frame(mid, bg=PANEL)
        centre.grid(row=0, column=1, sticky="n")
        self.scr = tk.Text(centre, width=62, height=16, bg="#0d0f12", fg="#8fe3a0",
                           insertbackground="#8fe3a0", relief="flat",
                           font=("Menlo", 10), padx=10, pady=6, wrap="none")
        self.scr.pack()
        self.scr.tag_configure("hdr", foreground="#5bc0f8")
        self.scr.tag_configure("dim", foreground="#5d6670")
        self.status = tk.Label(centre, bg="#0d0f12", fg="#8fe3a0", anchor="w",
                               font=("Menlo", 10), padx=10, pady=4, width=62,
                               justify="left")
        self.status.pack(fill="x")
        self._table = self._build_table()

        right = tk.Frame(mid, bg=PANEL); right.grid(row=0, column=2, padx=(12, 0))
        self.rs = Stick(right, 160, self._set_right); self.rs.pack()
        fc = tk.Frame(right, bg=PANEL); fc.pack(pady=(8, 0))
        self._btn(fc, "Y", grid=(0, 1))
        self._btn(fc, "X", grid=(1, 0))
        self._btn(fc, "B", grid=(1, 2))
        self._btn(fc, "A", grid=(2, 1))
        row2 = tk.Frame(right, bg=PANEL); row2.pack(pady=(8, 0))
        self._btn(row2, "F2", side="left")
        self._btn(row2, "start", side="left", label="START")

        tk.Label(root, bg=BG, fg="#79818c", font=("Helvetica", 11),
                 text="left stick = forward/strafe   right stick = yaw\n"
                      "keyboard: W A S D · ←/→ yaw · 1 stand · 2 damp · 3 walk"
                 ).pack(pady=(0, 10))

        for seq, fn in (("<KeyPress>", self._key_down), ("<KeyRelease>", self._key_up)):
            root.bind(seq, fn)
        root.focus_set()
        self._refresh()

    # ---------------------------------------------------------------- widgets
    def _btn(self, parent, name, side=None, grid=None, label=None):
        b = tk.Label(parent, text=label or name, bg=BTN, fg=TXT, width=6 if label and len(label) > 2 else 3,
                     font=("Helvetica", 11, "bold"), padx=6, pady=7, relief="raised", bd=1)
        if grid:
            b.grid(row=grid[0], column=grid[1], padx=3, pady=3)
        else:
            b.pack(side=side or "left", padx=3)
        b.bind("<ButtonPress-1>",   lambda e, n=name: self.press(n, True))
        b.bind("<ButtonRelease-1>", lambda e, n=name: self.press(n, False))
        self.btns.setdefault(name, []).append(b)
        return b

    def _build_table(self):
        w = 0
        for c, _b, _k, _d in BEH.COMBOS:
            w = max(w, len(c))
        lines = []
        lines.append(("MODE SWITCH", "hdr"))
        for c, b, k, d in BEH.COMBOS:
            if k != "mode":
                continue
            lines.append((f"  {c:<{w}}  {b:<15s} {d}", None))
        lines.append(("", None))
        lines.append(("ACTIONS / ANIMATIONS", "hdr"))
        for c, b, k, d in BEH.COMBOS:
            if k != "anim":
                continue
            lines.append((f"  {c:<{w}}  {b:<15s} {d}", None))
        lines.append(("", None))
        lines.append(("  shoulder buttons latch — click L2, then click A", "dim"))
        return lines

    def _paint_table(self):
        self.scr.configure(state="normal")
        self.scr.delete("1.0", "end")
        for text, tag in self._table:
            self.scr.insert("end", text + "\n", tag or ())
        self.scr.configure(state="disabled")

    def press(self, name, down):
        bit = KEYS[name]
        if name in MODIFIERS:
            if not down:
                return                       # latched: act on press only
            with self.lock:
                on = not (self.state["keys"] & (1 << bit))
                if on:
                    self.state["keys"] |= (1 << bit)
                    self.pressed_at[bit] = time.monotonic()
                else:
                    self.state["keys"] &= ~(1 << bit)
            self._paint_btn(name, on)
            return
        with self.lock:
            if down:
                self.state["keys"] |= (1 << bit)
                self.pressed_at[bit] = time.monotonic()
            else:
                self.state["keys"] &= ~(1 << bit)
        self._paint_btn(name, down)
        if not down:
            # a combo has been delivered; release the latched modifiers
            rel = []
            with self.lock:
                for m in MODIFIERS:
                    mb = KEYS[m]
                    if self.state["keys"] & (1 << mb):
                        self.state["keys"] &= ~(1 << mb)
                        rel.append(m)
            for m in rel:
                self._paint_btn(m, False)

    def _paint_btn(self, name, on):
        for b in self.btns.get(name, []):
            b.configure(bg=BTN_ON if on else BTN, fg="#06121a" if on else TXT)

    def _set_left(self, x, y):
        with self.lock:
            self.state["lx"], self.state["ly"] = x, y

    def _set_right(self, x, y):
        with self.lock:
            self.state["rx"], self.state["ry"] = x, y

    KEYMAP = {"1": "A", "2": "B", "3": "start"}
    AXIS = {"w": ("ly", 1.0), "s": ("ly", -1.0), "a": ("lx", -1.0), "d": ("lx", 1.0),
            "Left": ("rx", -1.0), "Right": ("rx", 1.0)}

    def _key_down(self, e):
        k = e.keysym
        if k in self.AXIS:
            f, v = self.AXIS[k]
            with self.lock:
                self.state[f] = v
        elif e.char in self.KEYMAP:
            self.press(self.KEYMAP[e.char], True)

    def _key_up(self, e):
        k = e.keysym
        if k in self.AXIS:
            with self.lock:
                self.state[self.AXIS[k][0]] = 0.0
        elif e.char in self.KEYMAP:
            self.press(self.KEYMAP[e.char], False)

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            s = dict(self.state)
            keys = s["keys"]
            for bit, t0 in list(self.pressed_at.items()):
                if now - t0 < MIN_HOLD:
                    keys |= (1 << bit)
                elif not (self.state["keys"] & (1 << bit)):
                    self.pressed_at.pop(bit, None)
            s["keys"] = keys
        return s

    def _refresh(self):
        if not hasattr(self, "_painted"):
            self._paint_table(); self._painted = True
        s = self.snapshot()
        held = " ".join(n for n, b in KEYS.items() if s["keys"] & (1 << b)) or "-"
        self.status.configure(
            text=f"rt/wirelesscontroller 50Hz   lx{s['lx']:+.2f} ly{s['ly']:+.2f} "
                 f"rx{s['rx']:+.2f}   keys 0x{s['keys']:04x}  [{held}]")
        self.status.after(100, self._refresh)


def publisher(remote):
    dp = participant()
    w = writer(dp, "rt/wirelesscontroller", WirelessController_, qos=RELIABLE)
    while True:
        s = remote.snapshot()
        w.write(WirelessController_(lx=float(s["lx"]), ly=float(s["ly"]),
                                    rx=float(s["rx"]), ry=float(s["ry"]),
                                    keys=int(s["keys"]) & 0xFFFF))
        time.sleep(0.02)


if __name__ == "__main__":
    root = tk.Tk()
    rem = Remote(root)
    # launched from a shell the window can end up behind everything; nudge it up
    root.lift()
    root.attributes("-topmost", True)
    root.after(600, lambda: root.attributes("-topmost", False))
    try:
        root.createcommand("::tk::mac::ReopenApplication", root.lift)
    except Exception:
        pass
    threading.Thread(target=publisher, args=(rem,), daemon=True).start()
    print("[rc] Tk remote -> rt/wirelesscontroller @ 50 Hz", flush=True)
    root.mainloop()
