#!/usr/bin/env python3
"""Unitree Go2 RC controller emulator.

Serves a browser GUI laid out like the real remote (dual sticks, D-pad, ABXY,
L1/L2/R1/R2, SELECT/F1/F2/START) and publishes the stick axes and a key bitmask
on rt/wirelesscontroller at 50 Hz -- the same topic and WirelessController_ type
the physical remote produces, so nothing downstream can tell the difference.

Key bits follow xKeySwitch in unitree_sdk2:
  0 R1  1 L1  2 start  3 select  4 R2  5 L2  6 F1  7 F2
  8 A   9 B   10 X     11 Y      12 up 13 right 14 down 15 left
"""
import os, sys, time, threading, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/go2/sim")
from flask import Flask, request, jsonify, Response
from go2_dds import participant, writer, WirelessController_, KEYS, RELIABLE

STATE = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0}
LOCK = threading.Lock()

# A mouse click can be shorter than the 20 ms publish period, so a press that
# goes down and up between two ticks would never reach the bus at all. Latch each
# newly pressed bit for MIN_HOLD so every press is published at least twice.
MIN_HOLD = 0.12
_pressed_at = {}          # bit -> monotonic time it was first seen down
app = Flask(__name__)


def publisher():
    dp = participant()
    w = writer(dp, "rt/wirelesscontroller", WirelessController_, qos=RELIABLE)
    period = 1.0 / 50.0
    while True:
        now = time.monotonic()
        with LOCK:
            s = dict(STATE)
            keys = int(s["keys"]) & 0xFFFF
            # re-assert any bit still inside its minimum hold window
            for bit, t0 in list(_pressed_at.items()):
                if now - t0 < MIN_HOLD:
                    keys |= (1 << bit)
                elif not (int(STATE["keys"]) & (1 << bit)):
                    _pressed_at.pop(bit, None)
        w.write(WirelessController_(lx=float(s["lx"]), ly=float(s["ly"]),
                                    rx=float(s["rx"]), ry=float(s["ry"]),
                                    keys=keys))
        time.sleep(period)


@app.post("/api/state")
def set_state():
    d = request.get_json(force=True)
    with LOCK:
        for k in ("lx", "ly", "rx", "ry"):
            if k in d:
                STATE[k] = max(-1.0, min(1.0, float(d[k])))
        if "keys" in d:
            new = int(d["keys"]) & 0xFFFF
            old = int(STATE["keys"])
            now = time.monotonic()
            for bit in range(16):
                if (new & (1 << bit)) and not (old & (1 << bit)):
                    _pressed_at[bit] = now
            STATE["keys"] = new
    return jsonify(ok=True)


@app.get("/api/state")
def get_state():
    with LOCK:
        return jsonify(STATE)


@app.get("/")
def index():
    return Response(HTML, mimetype="text/html")


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Go2 RC</title>
<style>
:root{--bg:#1b1d21;--panel:#2a2d33;--btn:#3a3e46;--btn2:#4a4f59;--acc:#5bc0f8;--txt:#e6e8ec}
*{box-sizing:border-box;user-select:none;-webkit-user-select:none}
body{margin:0;background:#101216;color:var(--txt);font:13px/1.4 system-ui,sans-serif;
     display:flex;flex-direction:column;align-items:center;padding:10px}
h1{font-size:14px;margin:0 0 8px;letter-spacing:.06em;color:#9aa3ad;font-weight:600}
.remote{background:linear-gradient(160deg,#42464e,#23262b);border-radius:22px;padding:12px 18px 16px;
        box-shadow:0 12px 40px #0009, inset 0 1px 0 #ffffff14;display:grid;
        grid-template-columns:128px 1fr 128px;gap:12px;align-items:center;max-width:820px}
.shoulders{grid-column:1/4;display:flex;justify-content:space-between;margin-bottom:2px}
.sh{display:flex;gap:8px}
button{background:var(--btn);color:var(--txt);border:1px solid #0006;border-radius:8px;
       padding:8px 12px;font:600 12px system-ui;cursor:pointer;box-shadow:0 2px 0 #0006}
button:active,button.on{background:var(--acc);color:#06121a;transform:translateY(1px)}
.stick{width:112px;height:112px;background:radial-gradient(circle at 50% 45%,#2c3037,#15171b);
       border-radius:50%;position:relative;touch-action:none;border:2px solid #0007;
       box-shadow:inset 0 3px 12px #000a}
.knob{width:46px;height:46px;border-radius:50%;background:linear-gradient(160deg,#6b7280,#33373e);
      position:absolute;left:33px;top:33px;box-shadow:0 3px 8px #000a, inset 0 2px 0 #ffffff22;pointer-events:none}
.screen{background:#0d0f12;border:2px solid #0008;border-radius:10px;padding:9px;min-height:130px;
        font:11px ui-monospace,monospace;color:#8fe3a0;overflow:auto}
.dpad{display:grid;grid-template-columns:repeat(3,32px);grid-template-rows:repeat(3,32px);gap:3px;margin-top:8px}
.dpad button{padding:0;font-size:14px}
.face{display:grid;grid-template-columns:repeat(3,34px);grid-template-rows:repeat(3,34px);gap:4px;margin-top:8px}
.face button{border-radius:50%;padding:0;font-size:14px}
.col{display:flex;flex-direction:column;align-items:center}
.row{display:flex;gap:8px;margin-top:10px}
kbd{background:#000;border:1px solid #444;border-radius:4px;padding:1px 5px;font-size:11px}
.hint{color:#79818c;margin-top:12px;font-size:12px;text-align:center;max-width:820px}
.view{width:820px;max-width:96vw;height:min(42vh,330px);background:#07080a;border-radius:14px;
      margin-bottom:12px;overflow:hidden;position:relative;border:1px solid #2c3037;
      box-shadow:0 10px 30px #0008}
.view img{width:100%;height:100%;object-fit:cover;display:block}
.viewhint{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
          color:#5d6670;font:12px ui-monospace,monospace;pointer-events:none}
b{color:var(--acc)}
</style></head><body>
<h1>UNITREE GO2 — MUJOCO SIM + RC CONTROLLER</h1>
<div class="view"><img id="cam" src="" alt="">
  <div class="viewhint" id="vh">connecting to viewer…</div></div>
<div class="remote">
  <div class="shoulders">
    <div class="sh"><button data-k="L1">L1</button><button data-k="L2">L2</button></div>
    <div class="sh"><button data-k="R2">R2</button><button data-k="R1">R1</button></div>
  </div>

  <div class="col">
    <div class="stick" id="ls"><div class="knob" id="lk"></div></div>
    <div class="dpad">
      <div></div><button data-k="up">▲</button><div></div>
      <button data-k="left">◀</button><div></div><button data-k="right">▶</button>
      <div></div><button data-k="down">▼</button><div></div>
    </div>
    <div class="row"><button data-k="select">SELECT</button><button data-k="F1">F1</button></div>
  </div>

  <div class="screen" id="scr">connecting…</div>

  <div class="col">
    <div class="stick" id="rs"><div class="knob" id="rk"></div></div>
    <div class="face">
      <div></div><button data-k="Y">Y</button><div></div>
      <button data-k="X">X</button><div></div><button data-k="B">B</button>
      <div></div><button data-k="A">A</button><div></div>
    </div>
    <div class="row"><button data-k="F2">F2</button><button data-k="start">START</button></div>
  </div>
</div>
<div class="hint">
 Left stick <b>ly</b>=forward/back <b>lx</b>=strafe · Right stick <b>rx</b>=yaw ·
 <b>A</b> stand · <b>B</b> damp/lie · <b>START</b> walk ·
 keyboard: <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> left stick, <kbd>←</kbd><kbd>→</kbd> yaw,
 <kbd>1</kbd> stand <kbd>2</kbd> damp <kbd>3</kbd> walk
</div>
<script>
const BITS={R1:0,L1:1,start:2,select:3,R2:4,L2:5,F1:6,F2:7,A:8,B:9,X:10,Y:11,up:12,right:13,down:14,left:15};
let S={lx:0,ly:0,rx:0,ry:0,keys:0};
const held=new Set();
function recalc(){let k=0;for(const n of held)k|=(1<<BITS[n]);S.keys=k;}
function push(){fetch('/api/state',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(S)}).catch(()=>{});}
function press(n,on){on?held.add(n):held.delete(n);recalc();
  document.querySelectorAll('[data-k="'+n+'"]').forEach(b=>b.classList.toggle('on',on));push();}
document.querySelectorAll('button[data-k]').forEach(b=>{
  const n=b.dataset.k;
  const dn=e=>{e.preventDefault();press(n,true)}, up=e=>{e.preventDefault();press(n,false)};
  b.addEventListener('pointerdown',dn); b.addEventListener('pointerup',up);
  b.addEventListener('pointerleave',up); b.addEventListener('pointercancel',up);
});
function stick(elId,knobId,ax,ay,invY){
  const el=document.getElementById(elId), kn=document.getElementById(knobId);
  let act=false;
  const R=33;
  function set(cx,cy){
    const r=el.getBoundingClientRect();
    let dx=(cx-r.left-r.width/2)/(r.width/2), dy=(cy-r.top-r.height/2)/(r.height/2);
    const m=Math.hypot(dx,dy); if(m>1){dx/=m;dy/=m;}
    kn.style.left=(33+dx*R)+'px'; kn.style.top=(33+dy*R)+'px';
    S[ax]=+dx.toFixed(3); S[ay]=+((invY?-dy:dy)).toFixed(3); push();
  }
  function rst(){kn.style.left='33px';kn.style.top='33px';S[ax]=0;S[ay]=0;push();}
  el.addEventListener('pointerdown',e=>{act=true;el.setPointerCapture(e.pointerId);set(e.clientX,e.clientY)});
  el.addEventListener('pointermove',e=>{if(act)set(e.clientX,e.clientY)});
  el.addEventListener('pointerup',()=>{act=false;rst()});
  el.addEventListener('pointercancel',()=>{act=false;rst()});
}
// MuJoCo view comes from the viewer container on :8081 (separate process so
// software rendering cannot starve the 500 Hz physics loop).
(function(){
  const img=document.getElementById('cam'), vh=document.getElementById('vh');
  const url=(location.protocol+'//'+location.hostname+':'+(window.VIEWER_PORT||8081)+'/stream.mjpg');
  img.onload=()=>{vh.style.display='none'};
  img.onerror=()=>{vh.style.display='flex';vh.textContent='viewer not running — tools/07-sim.sh up';
                   setTimeout(()=>{img.src=url+'?t='+Date.now()},3000)};
  img.src=url;
})();
stick('ls','lk','lx','ly',true);
stick('rs','rk','rx','ry',true);
const KEYMAP={'1':'A','2':'B','3':'start'};
const AX={w:['ly',1],s:['ly',-1],a:['lx',-1],d:['lx',1],ArrowLeft:['rx',-1],ArrowRight:['rx',1]};
addEventListener('keydown',e=>{
  if(AX[e.key]){const[k,v]=AX[e.key];S[k]=v;push();e.preventDefault();return;}
  if(KEYMAP[e.key])press(KEYMAP[e.key],true);
});
addEventListener('keyup',e=>{
  if(AX[e.key]){S[AX[e.key][0]]=0;push();return;}
  if(KEYMAP[e.key])press(KEYMAP[e.key],false);
});
setInterval(async()=>{
  try{const r=await fetch('/api/state');const s=await r.json();
    document.getElementById('scr').textContent =
      'PUBLISHING  rt/wirelesscontroller @ 50 Hz\n\n'+
      'lx '+s.lx.toFixed(3)+'   ly '+s.ly.toFixed(3)+'\n'+
      'rx '+s.rx.toFixed(3)+'   ry '+s.ry.toFixed(3)+'\n'+
      'keys 0x'+s.keys.toString(16).padStart(4,'0')+
      '  ('+(Object.entries(BITS).filter(([n,b])=>s.keys&(1<<b)).map(([n])=>n).join(' ')||'none')+')';
  }catch(e){document.getElementById('scr').textContent='disconnected';}
},200);
</script></body></html>"""


if __name__ == "__main__":
    threading.Thread(target=publisher, daemon=True).start()
    port = int(os.environ.get("RC_PORT", "8080"))
    print(f"[rc] GUI on http://localhost:{port}  -> rt/wirelesscontroller @ 50 Hz", flush=True)
    app.run(host="0.0.0.0", port=port, threaded=True)
