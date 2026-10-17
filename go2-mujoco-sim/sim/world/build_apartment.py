#!/usr/bin/env python3
"""Build the apartment world: an 80 m2 flat with five rooms, furniture,
textured household objects and named waypoints.

  python3 sim/world/build_apartment.py <mujoco_scanned_objects> <sim/model>
  python3 sim/world/build_apartment.py --gso       # object dirs setup.sh must fetch

Writes into the model directory (generated, not tracked):
  go2_apartment.xml             the scene -- run the sim with --scene on it
  go2_apartment.waypoints.json  waypoints + room bounds, the contract for L1
  go2_apartment.groundtruth.json  where the objects are -- for scoring only
  apartment/textures/*.png      procedural floor / wall / fabric textures
  apartment/objects/<key>/      the Google Scanned Objects meshes used here

Standard library only, like the other setup-time scripts: the textures are
generated and PNG-encoded by hand rather than pulling in numpy/Pillow.

Plan (x east, y north, metres; the robot spawns at the origin facing +x):

  y= 4 +-----------------------+-----------------------------+
       |  bedroom              |  kitchen                    |
       |                       |                             |
  y= 1 +--[door]---------------+----------[door]-------------+
       |  hallway                       :                    |
       |  (spawn, facing +x) ->  opening :   living room      |
  y=-1.2 +---[door]-------------+         :                    |
       |  bathroom             |                             |
  y=-4 +-----------------------+-----------------------------+
      x=-2                    x=2.5  x=3                    x=8
"""
import json, math, shutil, struct, sys, zlib
from pathlib import Path

H_WALL = 2.6
T_WALL = 0.10

# ---------------------------------------------------------------- floor plan
ROOMS = {   # name: (x0, x1, y0, y1, floor texture, wall colour)
    "hallway":     (-2.0, 2.5, -1.2, 1.0, "wood",  "0.86 0.82 0.74"),
    "living_room": ( 2.5, 8.0, -4.0, 1.0, "wood",  "0.80 0.84 0.86"),
    "kitchen":     ( 3.0, 8.0,  1.0, 4.0, "tiles", "0.92 0.90 0.84"),
    "bedroom":     (-2.0, 3.0,  1.0, 4.0, "wood",  "0.78 0.84 0.78"),
    "bathroom":    (-2.0, 2.5, -4.0, -1.2, "tiles", "0.84 0.88 0.92"),
}

# Interior walls as segments with door gaps: (axis, fixed, from, to, [(gap0, gap1)])
WALLS = [
    ("y",  1.0, -2.0, 8.0, [(0.0, 1.0), (5.0, 6.0)]),     # bedroom|kitchen above hallway|living
    ("x",  3.0,  1.0, 4.0, []),                             # bedroom | kitchen
    ("y", -1.2, -2.0, 2.5, [(0.5, 1.4)]),                   # hallway | bathroom
    ("x",  2.5, -4.0, 1.0, [(-0.6, 0.6)]),                  # hallway+bathroom | living room
    # outer walls
    ("y", -4.0, -2.0, 8.0, []), ("y", 4.0, -2.0, 8.0, []),
    ("x", -2.0, -4.0, 4.0, []), ("x", 8.0, -4.0, 4.0, []),
]

# Furniture from textured boxes/cylinders: name -> list of
# (type, size, pos, material[, euler]). Sizes are MuJoCo half-sizes.
FURNITURE = {
    # hallway
    "front_door":   [("box", (0.03, 0.45, 1.0), (-1.96, 0.0, 1.0), "door")],
    "shoe_rack":    [("box", (0.45, 0.17, 0.20), (-1.20, 0.76, 0.20), "wood_dark")],
    "coat_stand":   [("cylinder", (0.025, 0.9), (-1.75, -0.85, 0.9), "metal"),
                     ("cylinder", (0.18, 0.015), (-1.75, -0.85, 0.015), "metal")],
    # living room
    "sofa":         [("box", (1.10, 0.45, 0.22), (5.2, -3.45, 0.22), "fabric_blue"),
                     ("box", (1.10, 0.12, 0.42), (5.2, -3.82, 0.42), "fabric_blue"),
                     ("box", (0.12, 0.45, 0.32), (4.0, -3.45, 0.32), "fabric_blue"),
                     ("box", (0.12, 0.45, 0.32), (6.4, -3.45, 0.32), "fabric_blue")],
    "coffee_table": [("box", (0.55, 0.30, 0.025), (5.2, -2.15, 0.40), "wood"),
                     ("box", (0.03, 0.03, 0.19), (4.70, -1.90, 0.19), "wood_dark"),
                     ("box", (0.03, 0.03, 0.19), (5.70, -1.90, 0.19), "wood_dark"),
                     ("box", (0.03, 0.03, 0.19), (4.70, -2.40, 0.19), "wood_dark"),
                     ("box", (0.03, 0.03, 0.19), (5.70, -2.40, 0.19), "wood_dark")],
    "rug":          [("box", (1.4, 1.0, 0.004), (5.2, -2.0, 0.004), "rug")],
    "tv_stand":     [("box", (0.22, 0.9, 0.25), (7.72, -1.5, 0.25), "wood_dark")],
    "tv":           [("box", (0.04, 0.75, 0.42), (7.80, -1.5, 0.95), "screen")],
    "armchair":     [("box", (0.40, 0.40, 0.22), (3.4, -3.3, 0.22), "fabric_green"),
                     ("box", (0.40, 0.10, 0.40), (3.4, -3.62, 0.40), "fabric_green")],
    "bookshelf":    [("box", (0.18, 0.60, 0.95), (7.78, 0.25, 0.95), "wood")],
    # kitchen
    "counter":      [("box", (2.0, 0.30, 0.45), (5.1, 3.68, 0.45), "counter"),
                     ("box", (2.0, 0.31, 0.02), (5.1, 3.67, 0.92), "worktop")],
    "fridge":       [("box", (0.33, 0.33, 0.95), (7.62, 3.62, 0.95), "appliance"),
                     ("box", (0.33, 0.005, 0.01), (7.62, 3.285, 1.25), "screen"),     # door gap
                     ("cylinder", (0.012, 0.25), (7.36, 3.27, 1.55), "metal"),        # handles
                     ("cylinder", (0.012, 0.18), (7.36, 3.27, 0.95), "metal")],
    "oven":         [("box", (0.30, 0.01, 0.28), (4.4, 3.375, 0.45), "screen"),
                     ("cylinder", (0.01, 0.22), (4.4, 3.35, 0.68), "metal", (0, 1.5708, 0))],
    "dining_table": [("box", (0.60, 0.40, 0.025), (4.3, 2.4, 0.75), "wood"),
                     ("cylinder", (0.05, 0.36), (4.3, 2.4, 0.37), "metal")],
    "chair_1":      [("box", (0.20, 0.20, 0.02), (4.3, 1.75, 0.45), "wood"),
                     ("box", (0.20, 0.02, 0.22), (4.3, 1.55, 0.67), "wood"),
                     ("cylinder", (0.03, 0.22), (4.3, 1.75, 0.22), "metal")],
    "chair_2":      [("box", (0.20, 0.20, 0.02), (4.3, 3.05, 0.45), "wood"),
                     ("box", (0.20, 0.02, 0.22), (4.3, 3.25, 0.67), "wood"),
                     ("cylinder", (0.03, 0.22), (4.3, 3.05, 0.22), "metal")],
    # bedroom
    "bed":          [("box", (1.0, 0.80, 0.22), (-0.9, 3.15, 0.22), "wood_dark"),
                     ("box", (0.98, 0.78, 0.08), (-0.9, 3.15, 0.50), "blanket"),
                     ("box", (0.05, 0.80, 0.45), (-1.92, 3.15, 0.45), "wood_dark")],
    "nightstand":   [("box", (0.22, 0.20, 0.25), (0.45, 3.70, 0.25), "wood")],
    "wardrobe":     [("box", (0.60, 0.30, 1.05), (2.25, 3.65, 1.05), "wood")],
    # bathroom
    "bathtub":      [("box", (0.80, 0.38, 0.28), (-1.15, -3.55, 0.28), "porcelain")],
    "sink_cabinet": [("box", (0.35, 0.25, 0.42), (1.6, -3.70, 0.42), "porcelain")],
    "toilet":       [("cylinder", (0.20, 0.20), (0.5, -3.65, 0.20), "porcelain"),
                     ("box", (0.20, 0.08, 0.30), (0.5, -3.88, 0.50), "porcelain")],
}

# Google Scanned Objects (github.com/kevinzakka/mujoco_scanned_objects; meshes
# and textures CC-BY 4.0, MJCF MIT). key -> (GSO dir, (x, y, z), yaw deg, what).
# z is the surface it stands on; every model has its base at z = 0.
OBJECTS = {
    "sneakers":    ("Mens_Striper_Sneaker_in_White_rnp8HUli59Y",               (-1.10,  0.42, 0.0),    20, "white sneaker"),
    "red_boot":    ("Womens_Betty_Chukka_Boot_in_Salt_Washed_Red_AL2YrOt9CRy", ( 0.70,  1.70, 0.0),   -35, "red boot"),
    "backpack":    ("Jansport_School_Backpack_Blue_Streak",                    ( 6.75, -3.35, 0.0),   160, "blue backpack"),
    "teddy_bear":  ("Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige",       ( 0.10,  2.20, 0.0),    60, "teddy bear"),
    "mug":         ("Cole_Hardware_Mug_Classic_Blue",                          ( 4.90, -2.05, 0.425),  30, "blue mug"),
    "laptop":      ("Travel_Mate_P_series_Notebook",                           ( 5.45, -2.20, 0.425), -90, "laptop"),
    "alarm_clock": ("Crosley_Alarm_Clock_Vintage_Metal",                       ( 0.45,  3.70, 0.50),  -90, "alarm clock"),
    "toy_dino":    ("Great_Dinos_Triceratops_Toy",                             ( 4.40, -1.30, 0.008),  45, "toy triceratops"),
    "dog_bowl":    ("Top_Paw_Dog_Bowl_Blue_Paw_Bone_Ceramic_25_fl_oz_total",   ( 6.90,  3.00, 0.0),     0, "dog bowl"),
    "towel":       ("Provence_Bath_Towel_Royal_Blue",                          ( 1.00, -3.00, 0.0),    10, "blue towel"),
    "basket":      ("Target_Basket_Medium",                                    ( 2.55,  1.60, 0.0),     0, "basket"),
    "plant_pot":   ("Sapota_Threshold_4_Ceramic_Round_Planter_Red",            ( 7.60, -3.60, 0.0),     0, "red flower pot"),
}

# Named places for navigation. yaw is the heading to arrive with, degrees.
WAYPOINTS = [
    # name,            x,     y,   yaw, room,          description
    ("hallway",        0.0,   0.0,    0, "hallway",     "middle of the hallway, the robot's home position"),
    ("front_door",    -1.3,   0.0,  180, "hallway",     "inside the front door, facing it"),
    ("shoe_rack",     -1.1,  -0.70,  90, "hallway",     "facing the shoe rack"),
    ("living_room",    4.5,  -0.8,    0, "living_room", "middle of the living room"),
    ("sofa",           5.2,  -0.3,  -90, "living_room", "facing the sofa and coffee table"),
    ("tv",             5.6,  -1.0,    0, "living_room", "facing the TV"),
    ("kitchen",        5.3,   1.6,   30, "kitchen",     "kitchen, facing the counter and fridge"),
    ("dining_table",   5.4,   2.4,  180, "kitchen",     "next to the dining table"),
    ("bedroom",        1.2,   2.3,  180, "bedroom",     "middle of the bedroom, facing the bed"),
    ("bathroom",       0.95, -1.7,  -90, "bathroom",    "bathroom, facing the bath and sink"),
    ("door_bedroom",   0.5,   1.0,   90, "hallway",     "bedroom doorway"),
    ("door_kitchen",   5.5,   1.0,   90, "living_room", "kitchen doorway"),
    ("door_bathroom",  0.95, -1.2,  -90, "hallway",     "bathroom doorway"),
    ("door_living",    2.5,   0.0,    0, "hallway",     "opening from the hallway into the living room"),
]

# Every light casts shadows. Not for looks: in MuJoCo 3.14 a spotlight WITHOUT
# shadows paints whatever is behind it pure black -- here the ceiling above it --
# even through emission (measured: ceiling RGB 0 with castshadow=false, 194 with
# it). Costs ~35 ms per 1280x720 frame (21 -> 56 ms); frames are on demand.
LIGHTS = [  # (x, y) under the ceiling, one per room; MuJoCo renders at most 8
    (0.2, -0.1), (5.2, -1.5), (5.5, 2.5), (0.5, 2.5), (0.2, -2.6),
]


# ------------------------------------------------------------------ textures
def _hash(x, y, s):
    n = (x * 374761393 + y * 668265263 + s * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def _noise(x, y, scale, s):
    """Smooth value noise in [0, 1]."""
    fx, fy = x / scale, y / scale
    ix, iy = int(math.floor(fx)), int(math.floor(fy))
    tx, ty = fx - ix, fy - iy
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    a, b = _hash(ix, iy, s), _hash(ix + 1, iy, s)
    c, d = _hash(ix, iy + 1, s), _hash(ix + 1, iy + 1, s)
    return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty


def _clamp8(v):
    return max(0, min(255, int(v)))


def _write_png(path, w, h, pixel):
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            rows.extend(_clamp8(c) for c in pixel(x, y))
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
           + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def tex_wood(x, y):
    """Floor planks: 32 px wide boards with grain and dark seams."""
    plank, row = x // 32, (y + 97 * (x // 32)) // 256
    tone = 0.75 + 0.35 * _hash(plank, row, 7)
    grain = 0.85 + 0.15 * math.sin(x * 0.9 + 6 * _noise(x, y, 24, 3))
    shade = tone * grain * (0.9 + 0.1 * _noise(x, y, 6, 5))
    if x % 32 in (0, 31) or (y + 97 * plank) % 256 < 2:
        shade *= 0.45
    return 150 * shade, 98 * shade, 58 * shade


def tex_tiles(x, y):
    if x % 64 < 2 or y % 64 < 2:
        return 150, 150, 145                                   # grout
    v = 225 + 20 * _noise(x, y, 16, 11) + 8 * _hash(x // 64, y // 64, 2)
    return v, v, v - 4


def tex_plaster(x, y):
    v = 236 + 14 * _noise(x, y, 40, 21) + 5 * _noise(x, y, 5, 22)
    return v, v, v


def tex_fabric(x, y):
    weave = 0.88 + 0.12 * ((x // 2 + y // 2) % 2)
    v = 200 * weave * (0.92 + 0.08 * _noise(x, y, 10, 31))
    return v, v, v


def tex_rug(x, y):
    """Patterned rug: border, diamonds, wool noise."""
    n = 0.85 + 0.15 * _noise(x, y, 4, 41)
    bx, by = min(x, 255 - x), min(y, 255 - y)
    if min(bx, by) < 14:
        c = (60, 40, 110)
    elif min(bx, by) < 20:
        c = (230, 200, 140)
    elif (abs((x % 64) - 32) + abs((y % 64) - 32)) < 18:
        c = (200, 60, 50)
    else:
        c = (170, 40, 40)
    return tuple(v * n for v in c)


def tex_blanket(x, y):
    n = 0.9 + 0.1 * _noise(x, y, 6, 51)
    stripe = (x // 24) % 3
    c = [(235, 225, 205), (120, 150, 190), (235, 225, 205)][stripe]
    return tuple(v * n for v in c)


TEXTURES = {"wood": tex_wood, "tiles": tex_tiles, "plaster": tex_plaster,
            "fabric": tex_fabric, "rug": tex_rug, "blanket": tex_blanket}

# material -> (texture or None, rgba, texrepeat per metre, extra attributes)
MATERIALS = {
    "floor_wood":   ("wood",    "1 1 1 1",          "0.6 0.6", ""),
    "floor_tiles":  ("tiles",   "1 1 1 1",          "1.5 1.5", ""),
    "ceiling":      (None,      "0.95 0.95 0.95 1", None, 'emission="0.5"'),   # lit from below, not by the lights
    "wood":         ("wood",    "1 1 1 1",          "1.2 1.2", ""),
    "wood_dark":    ("wood",    "0.55 0.5 0.5 1",   "1.2 1.2", ""),
    "door":         ("wood",    "0.8 0.7 0.65 1",   "1 1", ""),
    "fabric_blue":  ("fabric",  "0.35 0.45 0.65 1", "3 3", ""),
    "fabric_green": ("fabric",  "0.45 0.6 0.4 1",   "3 3", ""),
    "rug":          ("rug",     "1 1 1 1",          "0.36 0.5", ""),
    "blanket":      ("blanket", "1 1 1 1",          "1 1", ""),
    "counter":      ("wood",    "1.0 0.95 0.85 1",  "0.8 0.8", ""),
    "worktop":      (None,      "0.25 0.25 0.27 1", None, 'specular="0.6" shininess="0.6"'),
    "appliance":    (None,      "0.62 0.64 0.67 1", None, 'specular="0.8" shininess="0.7"'),
    "screen":       (None,      "0.03 0.03 0.04 1", None, 'specular="0.9" shininess="0.9"'),
    "metal":        (None,      "0.55 0.56 0.58 1", None, 'specular="0.9" shininess="0.8"'),
    "porcelain":    (None,      "0.97 0.97 0.97 1", None, 'specular="0.7" shininess="0.6"'),
}


# --------------------------------------------------------------------- build
def f3(v):
    return " ".join(f"{x:g}" for x in v)


def wall_segments(axis, fixed, a, b, gaps):
    """Split a wall from a to b around its door gaps."""
    cuts, cur = [], a
    for g0, g1 in sorted(gaps):
        if g0 > cur:
            cuts.append((cur, g0))
        cur = g1
    if cur < b:
        cuts.append((cur, b))
    out = []
    for s0, s1 in cuts:
        # Lengthen only at the wall's own ends, so corners close; a door gap's
        # edges stay where the plan puts them (extending both ends used to eat
        # 5 cm off each side of every door).
        s0 -= T_WALL / 2 if s0 == a else 0.0
        s1 += T_WALL / 2 if s1 == b else 0.0
        mid, half = (s0 + s1) / 2, (s1 - s0) / 2
        if axis == "y":
            out.append(((half, T_WALL / 2, H_WALL / 2), (mid, fixed, H_WALL / 2)))
        else:
            out.append(((T_WALL / 2, half, H_WALL / 2), (fixed, mid, H_WALL / 2)))
    return out


def room_of(x, y):
    return next((r for r, (x0, x1, y0, y1, *_) in ROOMS.items()
                 if x0 <= x <= x1 and y0 <= y <= y1), None)


def yaw_quat(deg):
    a = math.radians(deg) / 2
    return (math.cos(a), 0.0, 0.0, math.sin(a))


def build(gso_root, out):
    out = Path(out)
    tdir = out / "apartment" / "textures"
    odir = out / "apartment" / "objects"
    tdir.mkdir(parents=True, exist_ok=True)
    for name, fn in TEXTURES.items():
        _write_png(tdir / f"{name}.png", 256, 256, fn)

    asset, world = [], []
    for name in TEXTURES:
        asset.append(f'<texture name="tex_{name}" type="2d" file="apartment/textures/{name}.png"/>')
    for name, (tex, rgba, rep, extra) in MATERIALS.items():
        t = f' texture="tex_{tex}" texuniform="true" texrepeat="{rep}"' if tex else ""
        # apt_ prefix: go2.xml already defines "metal", "black", "white", "gray"
        asset.append(f'<material name="apt_{name}" rgba="{rgba}"{t} {extra}/>'.replace(" />", "/>"))
    for room, (_, _, _, _, _, col) in ROOMS.items():
        asset.append(f'<material name="wall_{room}" texture="tex_plaster" texuniform="true" '
                     f'texrepeat="0.5 0.5" rgba="{col} 1"/>')

    # floors: one slab per room, top surface at z = 0
    for room, (x0, x1, y0, y1, floor, _) in ROOMS.items():
        world.append(f'<geom name="floor_{room}" type="box" size="{f3(((x1-x0)/2, (y1-y0)/2, 0.05))}" '
                     f'pos="{f3(((x0+x1)/2, (y0+y1)/2, -0.05))}" material="apt_floor_{floor}"/>')
    # walls are coloured by the room on their south/west side, close enough
    for k, (axis, fixed, a, b, gaps) in enumerate(WALLS):
        probe = (fixed - 0.2, (a + b) / 2) if axis == "x" else ((a + b) / 2, fixed - 0.2)
        room = room_of(*probe) or "hallway"
        for i, (size, pos) in enumerate(wall_segments(axis, fixed, a, b, gaps)):
            world.append(f'<geom name="wall_{k}_{i}" type="box" size="{f3(size)}" pos="{f3(pos)}" '
                         f'material="wall_{room}"/>')
    world.append(f'<geom name="ceiling" type="box" size="5.2 4.2 0.05" pos="3 0 {H_WALL + 0.05:g}" '
                 f'material="apt_ceiling"/>')
    for i, (x, y) in enumerate(LIGHTS):
        world.append(f'<light name="light_{i}" pos="{x:g} {y:g} {H_WALL - 0.15:g}" dir="0 0 -1" '
                     f'diffuse="0.45 0.43 0.40" specular="0.1 0.1 0.1" attenuation="1 0.05 0.02" '
                     f'castshadow="true"/>')

    for name, parts in FURNITURE.items():
        world.append(f'<body name="{name}">')
        for j, part in enumerate(parts):
            typ, size, pos, mat = part[:4]
            euler = f' euler="{f3(part[4])}"' if len(part) > 4 else ""
            world.append(f'  <geom name="{name}_{j}" type="{typ}" size="{f3(size)}" pos="{f3(pos)}"'
                         f'{euler} material="apt_{mat}"/>')
        world.append('</body>')

    # Objects: the textured mesh for cameras (group 2, no contacts) and the
    # convex-decomposition hulls for contacts and the LiDAR (group 0). Static:
    # a mission should find a thing where the scene put it, every run.
    for key, (gso, pos, yaw, what) in OBJECTS.items():
        src, dst = Path(gso_root) / "models" / gso, odir / key
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        hulls = sorted(p.name for p in src.glob("model_collision_*.obj"))
        for fname in ["model.obj", "texture.png"] + hulls:
            shutil.copy(src / fname, dst / fname)
        rel = f"../apartment/objects/{key}"          # meshdir is assets/ (go2.xml)
        asset.append(f'<texture name="{key}_tex" type="2d" file="apartment/objects/{key}/texture.png"/>')
        asset.append(f'<material name="{key}_mat" texture="{key}_tex" specular="0.3" shininess="0.3"/>')
        asset.append(f'<mesh name="{key}_vis" file="{rel}/model.obj"/>')
        for h in hulls:
            asset.append(f'<mesh name="{key}_{h[:-4]}" file="{rel}/{h}"/>')
        world.append(f'<body name="obj_{key}" pos="{f3(pos)}" quat="{f3(yaw_quat(yaw))}">')
        world.append(f'  <geom name="obj_{key}" type="mesh" mesh="{key}_vis" material="{key}_mat" '
                     f'contype="0" conaffinity="0" group="2"/>')
        for h in hulls:
            world.append(f'  <geom type="mesh" mesh="{key}_{h[:-4]}" group="0" rgba="0 0 0 0"/>')
        world.append('</body>')

    # waypoints as sites in group 5: invisible to the camera, toggle in the viewer
    for name, x, y, yaw, room, _ in WAYPOINTS:
        world.append(f'<site name="wp_{name}" pos="{x:g} {y:g} 0.02" quat="{f3(yaw_quat(yaw))}" '
                     f'type="box" size="0.12 0.03 0.01" rgba="0.1 0.9 0.3 0.8" group="5"/>')

    xml = f"""<!-- GENERATED by sim/world/build_apartment.py -- edit that, not this. -->
<mujoco model="go2 apartment">
  <include file="go2.xml"/>
  <statistic center="3 0 0.5" extent="6"/>
  <visual>
    <headlight diffuse="0.35 0.35 0.35" ambient="0.30 0.30 0.30" specular="0 0 0"/>
    <quality shadowsize="2048"/>
    <global azimuth="-130" elevation="-25" offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    {chr(10).join('    ' + a for a in asset).strip()}
  </asset>
  <worldbody>
    {chr(10).join('    ' + w for w in world).strip()}
  </worldbody>
  <include file="go2_sensors.xml"/>
</mujoco>
"""
    (out / "go2_apartment.xml").write_text(xml)

    frame = "odom: origin at the robot's start, x forward, y left, metres; yaw in degrees"
    meta = {
        "frame": frame,
        "waypoints": [{"name": n, "x": x, "y": y, "yaw": yaw, "room": r, "description": d}
                      for n, x, y, yaw, r, d in WAYPOINTS],
        "rooms": {r: {"x": [x0, x1], "y": [y0, y1]} for r, (x0, x1, y0, y1, *_) in ROOMS.items()},
    }
    (out / "go2_apartment.waypoints.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Where the objects really are -- for scoring missions only. It lives in its
    # own file so nothing on the agent's side loads it by accident: the agent has
    # to find things with the camera, as it would in a real flat.
    truth = {"frame": frame,
             "objects": {k: {"x": p[0], "y": p[1], "z": p[2], "room": room_of(p[0], p[1]),
                             "description": w}
                         for k, (_, p, _, w) in OBJECTS.items()}}
    (out / "go2_apartment.groundtruth.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(f"[world] apartment -> {out / 'go2_apartment.xml'}  "
          f"({len(ROOMS)} rooms, {len(FURNITURE)} furniture, {len(OBJECTS)} objects, "
          f"{len(WAYPOINTS)} waypoints)")


if __name__ == "__main__":
    if sys.argv[1:] == ["--gso"]:
        print(" ".join(sorted({f"models/{g}" for g, *_ in OBJECTS.values()})))
    elif len(sys.argv) == 3:
        build(sys.argv[1], sys.argv[2])
    else:
        sys.exit(__doc__)
