"""Go2 modes, poses and animations, plus the RC key-combo table.

Command names follow Unitree's SportClient API (Damp, StandUp, StandDown,
BalanceStand, RecoveryStand, Sit, RiseSit, Stretch, Hello, WiggleHips, Dance1,
Dance2, Heart, Scrape, FrontJump, Pose, ContinuousGait, EconomicGait ...) so the
behaviour names match what the real stack calls them.

The key COMBOS below are modelled on the layout of the physical Go2 remote but
are our own assignment -- change them in one place here.

Joint order throughout is Unitree's: FR, FL, RR, RL, each (hip, thigh, calf).
"""
import math
import numpy as np

L_THIGH = L_CALF = 0.213


def leg_ik(x, z):
    """Sagittal 2-link IK. x forward, z up. See go2_sim.leg_ik for the sign note."""
    x = -x
    r = min(math.hypot(x, z), L_THIGH + L_CALF - 1e-4)
    c = (r*r - L_THIGH*L_THIGH - L_CALF*L_CALF) / (2*L_THIGH*L_CALF)
    t2 = -math.acos(max(-1.0, min(1.0, c)))
    t1 = math.atan2(x, -z) - math.atan2(L_CALF*math.sin(t2),
                                        L_THIGH + L_CALF*math.cos(t2))
    return t1, t2


def pose(front=(0.0, -0.32), rear=None, hip=0.0, hip_front=None, hip_rear=None):
    """Build a 12-vector from a front/rear foot position (x, z)."""
    rear = rear if rear is not None else front
    hf = hip if hip_front is None else hip_front
    hr = hip if hip_rear is None else hip_rear
    q = np.zeros(12)
    for leg in range(4):                      # FR FL RR RL
        isfront = leg in (0, 1)
        left = leg in (1, 3)
        t1, t2 = leg_ik(*(front if isfront else rear))
        h = (hf if isfront else hr) * (1 if left else -1)
        q[leg*3:leg*3+3] = (h, t1, t2)
    return q


# ---------------------------------------------------------------- static poses
POSES = {
    "lie":          np.array([0.0, 1.28, -2.80] * 4),      # matches the real captured pose
    "stand":        pose((0.0, -0.32)),
    "stand_low":    pose((0.0, -0.24)),
    "stand_tall":   pose((0.0, -0.36)),
    "sit":          pose(front=(0.02, -0.34), rear=(-0.10, -0.16)),
    "stretch":      pose(front=(0.16, -0.30), rear=(-0.04, -0.24)),
}


def _blend(a, b, s):
    s = max(0.0, min(1.0, s))
    s = s*s*(3 - 2*s)                      # smoothstep, so joints ease in/out
    return a*(1-s) + b*s


# ------------------------------------------------------------------ animations
# each returns (q12, kp, kd) for a normalised time s in [0,1]
def anim_recovery(s):
    """Stand up from a fall: tuck, then push up."""
    if s < 0.45:
        return _blend(POSES["lie"], POSES["stand_low"], s/0.45), 90.0, 2.5
    return _blend(POSES["stand_low"], POSES["stand"], (s-0.45)/0.55), 110.0, 2.5


def anim_sit(s):
    return _blend(POSES["stand"], POSES["sit"], s/0.6), 90.0, 2.0


def anim_rise_sit(s):
    return _blend(POSES["sit"], POSES["stand"], s/0.6), 90.0, 2.0


def anim_stretch(s):
    if s < 0.35:
        return _blend(POSES["stand"], POSES["stretch"], s/0.35), 90.0, 2.0
    if s < 0.7:
        return POSES["stretch"].copy(), 90.0, 2.0
    return _blend(POSES["stretch"], POSES["stand"], (s-0.7)/0.3), 90.0, 2.0


def anim_hello(s):
    """Shake hands: shift weight back, lift front-right, wave it."""
    base = pose(front=(-0.04, -0.30), rear=(-0.06, -0.26))
    q = base.copy()
    if s < 0.2:
        q = _blend(POSES["stand"], base, s/0.2)
    elif s < 0.85:
        w = (s-0.2)/0.65
        t1, t2 = leg_ik(0.16, -0.12 + 0.05*math.sin(2*math.pi*3*w))
        q[0:3] = (0.0, t1, t2)                      # FR paw up and waving
    else:
        q = _blend(base, POSES["stand"], (s-0.85)/0.15)
    return q, 90.0, 2.0


def anim_wiggle(s):
    """WiggleHips: rear hips sweep side to side."""
    q = POSES["stand"].copy()
    a = 0.28*math.sin(2*math.pi*2*s)
    q[6] += a; q[9] += a                            # RR, RL abduction
    q[0] -= 0.10*a; q[3] -= 0.10*a
    return q, 100.0, 2.2


def anim_dance1(s):
    """Body roll + bounce."""
    q = POSES["stand"].copy()
    roll = 0.10*math.sin(2*math.pi*2*s)      # 0.22 tipped the robot over
    bob  = 0.025*math.sin(2*math.pi*4*s)
    for leg in range(4):
        left = leg in (1, 3)
        t1, t2 = leg_ik(0.0, -0.32 + bob + (roll*0.06 if left else -roll*0.06))
        q[leg*3] = roll*(1 if left else -1)*0.3
        q[leg*3+1], q[leg*3+2] = t1, t2
    return q, 110.0, 2.2


def anim_dance2(s):
    """Alternating diagonal paw lift."""
    q = POSES["stand"].copy()
    ph = (s*4) % 1.0
    pair = int((s*4) % 2)
    lift = max(0.0, math.sin(math.pi*ph))*0.10
    legs = (0, 3) if pair == 0 else (1, 2)
    for leg in legs:
        t1, t2 = leg_ik(0.06*lift*10, -0.32 + lift)
        q[leg*3+1], q[leg*3+2] = t1, t2
    return q, 110.0, 2.2


def anim_heart(s):
    """Sit back and raise both front paws."""
    if s < 0.25:
        return _blend(POSES["stand"], POSES["sit"], s/0.25), 90.0, 2.0
    if s < 0.8:
        q = POSES["sit"].copy()
        w = 0.04*math.sin(2*math.pi*2*(s-0.25)/0.55)
        t1, t2 = leg_ik(0.15, -0.14 + w)
        q[0:3] = (-0.12, t1, t2)
        q[3:6] = ( 0.12, t1, t2)
        return q, 90.0, 2.0
    return _blend(POSES["sit"], POSES["stand"], (s-0.8)/0.2), 90.0, 2.0


def anim_scrape(s):
    """Scrape: one rear paw at a time, weight shifted forward.

    Moving both rear legs together put the CoM outside the support polygon and
    flipped the robot completely over (180 deg) in testing.
    """
    q = pose(front=(0.03, -0.31), rear=(-0.09, -0.32))     # weight forward
    cyc = (s*3) % 1.0
    leg = 2 if int(s*3) % 2 == 0 else 3                     # RR then RL
    x = -0.09 - 0.05*math.sin(2*math.pi*cyc)
    z = -0.32 + max(0.0, math.sin(math.pi*cyc))*0.05
    t1, t2 = leg_ik(x, z)
    q[leg*3+1], q[leg*3+2] = t1, t2
    return q, 100.0, 2.2


def anim_pounce(s):
    """FrontPounce: crouch then extend."""
    if s < 0.4:
        return _blend(POSES["stand"], POSES["stand_low"], s/0.4), 110.0, 2.5
    if s < 0.6:
        return _blend(POSES["stand_low"], POSES["stand"], (s-0.4)/0.2), 130.0, 2.2
    return POSES["stand"].copy(), 110.0, 2.5


def anim_jump(s):
    """FrontJump: compress, extend hard, land soft."""
    if s < 0.35:
        return _blend(POSES["stand"], POSES["stand_low"], s/0.35), 130.0, 2.5
    if s < 0.5:
        return POSES["stand_tall"].copy(), 170.0, 1.8
    return _blend(POSES["stand_tall"], POSES["stand"], (s-0.5)/0.5), 110.0, 3.0


ANIMS = {
    "RecoveryStand": (anim_recovery, 2.0),
    "Sit":           (anim_sit,      1.6),
    "RiseSit":       (anim_rise_sit, 1.4),
    "Stretch":       (anim_stretch,  3.0),
    "Hello":         (anim_hello,    3.0),
    "WiggleHips":    (anim_wiggle,   3.0),
    "Dance1":        (anim_dance1,   4.0),
    "Dance2":        (anim_dance2,   4.0),
    "Heart":         (anim_heart,    4.0),
    "Scrape":        (anim_scrape,   3.0),
    "FrontPounce":   (anim_pounce,   1.8),
    "FrontJump":     (anim_jump,     1.6),
}

# ------------------------------------------------------------------- RC combos
# (combo, behaviour, kind, description)   kind: mode | anim
COMBOS = [
    ("L2+B",     "Damp",          "mode", "Damping — joints go limp, robot settles"),
    ("L2+A",     "StandDown",     "mode", "Stand down / prone"),
    ("L2+up",    "StandUp",       "mode", "Stand up (locked stand)"),
    ("START",    "BalanceStand",  "mode", "Balance stand — sticks pose the body"),
    ("L2+X",     "Pose",          "mode", "Pose: lx roll · ly pitch · rx yaw · ry height"),
    ("L1+up",    "ContinuousGait","mode", "Walk (trot) — sticks drive"),
    ("L1+right", "RunGait",       "mode", "Run — faster trot"),
    ("L1+left",  "EconomicGait",  "mode", "Endurance — slow, low"),
    ("L1+down",  "StairGait",     "mode", "Stair mode — higher foot clearance"),
    ("SELECT",   "StopMove",      "mode", "Stop moving, hold stand"),
    ("L2+Y",     "RecoveryStand", "anim", "Stand up from a fall"),
    ("L1+A",     "Hello",         "anim", "Shake hands / wave paw"),
    ("L1+B",     "Sit",           "anim", "Sit"),
    ("L1+X",     "RiseSit",       "anim", "Rise from sit"),
    ("L1+Y",     "Stretch",       "anim", "Stretch"),
    ("R1+A",     "WiggleHips",    "anim", "Wiggle hips"),
    ("R1+B",     "Dance1",        "anim", "Dance 1"),
    ("R1+X",     "Dance2",        "anim", "Dance 2"),
    ("R1+Y",     "Heart",         "anim", "Heart"),
    ("R2+A",     "Scrape",        "anim", "Scrape"),
    ("R2+B",     "FrontPounce",   "anim", "Pounce"),
    ("R2+Y",     "FrontJump",     "anim", "Jump forward"),
]

GAIT_PARAMS = {                      # freq, lift, stand height, max speed
    "ContinuousGait": (2.8, 0.08, 0.32, 1.0),
    "RunGait":        (3.6, 0.10, 0.30, 1.8),
    "EconomicGait":   (2.0, 0.06, 0.28, 0.5),
    "StairGait":      (2.6, 0.11, 0.33, 0.5),   # 0.16 lift fell over
}


def parse_combo(text):
    """'L2+A' -> (['L2'], 'A')  /  'START' -> ([], 'start')"""
    parts = text.split("+")
    key = parts[-1]
    key = {"START": "start", "SELECT": "select"}.get(key, key)
    return parts[:-1], key


# ---------------------------------------------------------------- pose control
HIP_XY = [( 0.1934, -0.0465), ( 0.1934,  0.0465),
          (-0.1934, -0.0465), (-0.1934,  0.0465)]      # FR, FL, RR, RL


def _rot(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr],
    ])


def pose_control(roll=0.0, pitch=0.0, yaw=0.0, height=0.32, dx=0.0, dy=0.0):
    """Body pose with the feet planted — SportClient Euler() + BodyHeight().

    The feet stay where they are on the ground and the body moves relative to
    them, which is what 'pose mode' means on the real robot. Each foot is
    transformed into the tilted body frame and solved through the leg IK.
    """
    R = _rot(roll, pitch, yaw)
    t = np.array([dx, dy, height])
    q = np.zeros(12)
    for leg in range(4):
        hx, hy = HIP_XY[leg]
        foot_world = np.array([hx, hy, 0.0])          # foot on the ground
        f_b = R.T @ (foot_world - t)                  # into the body frame
        x = f_b[0] - hx
        y = f_b[1] - hy
        z = f_b[2]
        z = min(z, -0.12)                             # never fold past the knee
        t1, t2 = leg_ik(x, z)
        q[leg*3:leg*3+3] = (math.atan2(y, -z), t1, t2)
    return q


# ------------------------------------------------------- rear-leg (beg) stand
def rear_stand(theta, d=0.30, lean=0.0, front_tuck=0.9):
    """Stand on the rear legs (beg posture).

    When the body is pitched nose-up by theta, "straight down" in the world is
    rotated by -theta in the BODY frame, so the rear foot sits at
    (d*sin(theta), -d*cos(theta)) relative to the rear hip -- i.e. FORWARD along
    the body axis, not underneath it. Simply retracting the front legs (what the
    first version did) just drops the chest and pitches the robot nose-DOWN.

    `lean` is the balance controller's only actuator: it biases the effective
    angle, which walks the feet fore/aft under the centre of mass (cart-pole).
    """
    q = np.zeros(12)
    th = theta + lean
    x, z = d*math.sin(th), -d*math.cos(th)
    z = min(z, -0.10)
    t1, t2 = leg_ik(x, z)
    for leg in (2, 3):                                  # RR, RL carry the robot
        q[leg*3:leg*3+3] = (0.0, t1, t2)
    for leg in (0, 1):                                  # FR, FL tucked up
        q[leg*3:leg*3+3] = (0.0, -front_tuck, -1.2)
    return q
