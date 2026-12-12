"""
Parametric CAD model of a simplified grand-piano hammer action (one key).

Built with CadQuery (code-based CAD on the OpenCascade kernel, the same kind of
B-rep kernel SolidWorks/Fusion use). Running this script writes:

  cad/step/*.step        one STEP file per part + the full assembly (opens in SolidWorks/Fusion)
  cad/stl/*.stl          the same parts as meshes
  cad/mass_properties.json   mass, centre of mass and moment of inertia of the two
                             moving bodies (key, hammer), used by sim/piano_action_sim.py
  images/cad_render.png  shaded render of the assembly

Coordinates (world frame {0}), millimetres, model shown at rest:
  origin = key balance pivot, x = toward the back of the piano (away from the player),
  y = up, z = across the keyboard (out of the side-view page).
"""
import json
import os

import cadquery as cq
import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V = cq.Vector

# ---------------- key dimensions (mm) ----------------
KEY_FRONT, KEY_BACK = -250.0, 200.0   # key spans x = -250 .. 200 about the balance pivot
KEY_H, KEY_W = 24.0, 22.0             # key height (y) and width (z)
FINGER_X = -240.0                     # where the finger presses (point A)
CAPSTAN_X = 174.0                     # capstan screw position on the key
CAPSTAN_R, CAPSTAN_H = 5.0, 12.0

# ---------------- hammer dimensions (mm) ----------------
FLANGE = (156.0, 90.0)                # hammer pivot (flange centre pin), world coords
SHANK_L, SHANK_R = 130.0, 3.5         # pivot -> head centre, shank radius
KNUCKLE_DX, KNUCKLE_R = 18.0, 6.0     # knuckle position along shank, knuckle radius
HEAD_W = 14.0                         # head width (z)
CROWN_H = 32.0                        # crown (strike point) height above shank axis
BLOW_DISTANCE = 47.0                  # crown-to-string gap at rest
STRING_D = 1.0

DENSITY = {  # kg/m^3
    "basswood (key)": 450.0,
    "acrylic (keytop)": 1190.0,
    "brass (capstan)": 8500.0,
    "maple (shank, butt, knuckle)": 700.0,
    "felt + molding (head)": 800.0,
}


def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, pnt=V(x0, y0, z0))


def zcyl(x, y, r, z0, z1):
    return cq.Solid.makeCylinder(r, z1 - z0, pnt=V(x, y, z0), dir=V(0, 0, 1))


# ---------------- moving body 1: key (+ keytop + capstan) ----------------
key_body = box(KEY_FRONT, KEY_BACK, -KEY_H / 2, KEY_H / 2, -KEY_W / 2, KEY_W / 2)
key_body = key_body.cut(zcyl(0, 0, 2.0, -20, 20))                       # balance pivot hole
keytop = box(KEY_FRONT, KEY_FRONT + 50, KEY_H / 2, KEY_H / 2 + 3, -11.5, 11.5)
capstan = cq.Solid.makeCylinder(CAPSTAN_R, CAPSTAN_H, pnt=V(CAPSTAN_X, KEY_H / 2, 0), dir=V(0, 1, 0))
key_parts = [(key_body, "basswood (key)"), (keytop, "acrylic (keytop)"), (capstan, "brass (capstan)")]
key = key_body.fuse(keytop).fuse(capstan).clean()

# ---------------- moving body 2: hammer (shank + butt + knuckle + head) ----------------
fx, fy = FLANGE
shank = cq.Solid.makeCylinder(SHANK_R, SHANK_L + 8, pnt=V(fx - 8, fy, 0), dir=V(1, 0, 0))
butt = box(fx - 8, fx + 8, fy - 5, fy + 5, -4.5, 4.5)
knuckle = zcyl(fx + KNUCKLE_DX, fy - 5.5, KNUCKLE_R, -6, 6)
sx = fx + SHANK_L                                                        # head centre x
head = (
    cq.Workplane("XY")
    .moveTo(sx - 12, fy - 14).lineTo(sx + 12, fy - 14).lineTo(sx + 7, fy + CROWN_H - 4)
    .threePointArc((sx, fy + CROWN_H), (sx - 7, fy + CROWN_H - 4)).close()
    .extrude(HEAD_W).translate((0, 0, -HEAD_W / 2)).val()
)
pivot_hole = zcyl(fx, fy, 1.5, -10, 10)
shank_group = shank.fuse(butt).fuse(knuckle).cut(pivot_hole).clean()
head = head.cut(shank).clean()
hammer_parts = [(shank_group, "maple (shank, butt, knuckle)"), (head, "felt + molding (head)")]
hammer = shank_group.fuse(head).clean()

# ---------------- jack (wippen + jack lumped into one pusher; treated as massless) ----------------
jack_top = fy - 5.5 - KNUCKLE_R
jack = box(CAPSTAN_X - 4, CAPSTAN_X + 4, KEY_H / 2 + CAPSTAN_H, jack_top, -5, 5)

# ---------------- fixed frame: base, balance rail + pin, front rail, bracket, hammer rail, flange ----------------
base = box(-260, 330, -50, -40, -25, 25)
balance_rail = box(-15, 15, -40, -KEY_H / 2, -15, 15)
balance_pin = zcyl(0, 0, 1.9, -15, 15)
front_rail = box(-245, -225, -40, -KEY_H / 2 - 10.5, -12, 12)           # key bed stop (~10 mm key dip)
bracket = box(fx - 5, fx + 5, -40, fy + 32, 20, 25)
hammer_rail = box(fx - 15, fx + 15, fy + 22, fy + 32, -15, 25)
flange = box(fx - 10, fx + 10, fy - 6, fy + 22, -10, 10).cut(box(fx - 11, fx + 11, fy - 7, fy + 8, -5, 5))
flange_pin = zcyl(fx, fy, 1.4, -10, 10)
frame = base
for s in [balance_rail, balance_pin, front_rail, bracket, hammer_rail, flange, flange_pin]:
    frame = frame.fuse(s)
frame = frame.clean()

# ---------------- string (runs along x, struck from below) ----------------
string_y = fy + CROWN_H + BLOW_DISTANCE + STRING_D / 2
string = cq.Solid.makeCylinder(STRING_D / 2, 90, pnt=V(250, string_y, 0), dir=V(1, 0, 0))

parts = {
    "key": (key, (0.90, 0.80, 0.62)),
    "hammer": (hammer, (0.80, 0.62, 0.40)),
    "jack": (jack, (0.55, 0.40, 0.25)),
    "frame": (frame, (0.45, 0.47, 0.50)),
    "string": (string, (0.85, 0.75, 0.30)),
}

# ---------------- export ----------------
os.makedirs(os.path.join(HERE, "step"), exist_ok=True)
os.makedirs(os.path.join(HERE, "stl"), exist_ok=True)
assy = cq.Assembly(name="piano_hammer_action")
for name, (solid, rgb) in parts.items():
    cq.exporters.export(cq.Workplane().add(solid), os.path.join(HERE, "step", f"{name}.step"))
    cq.exporters.export(cq.Workplane().add(solid), os.path.join(HERE, "stl", f"{name}.stl"), tolerance=0.05)
    assy.add(solid, name=name, color=cq.Color(*rgb))
assy.export(os.path.join(HERE, "step", "piano_hammer_action_assembly.step"))


# ---------------- mass properties of the moving bodies ----------------
def body_props(pieces, pivot):
    """Mass [kg], CoM [m] and I_zz about the pivot [kg m^2] for a body made of several materials."""
    m_tot, mc, i_piv = 0.0, np.zeros(2), 0.0
    for solid, mat in pieces:
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid.wrapped, g)
        rho = DENSITY[mat]
        vol = g.Mass() * 1e-9                              # mm^3 -> m^3
        c = g.CentreOfMass()
        cxy = np.array([c.X(), c.Y()]) * 1e-3 - np.array(pivot) * 1e-3
        izz_c = g.MatrixOfInertia().Value(3, 3) * 1e-15    # mm^5 -> m^5 (unit density)
        m = rho * vol
        m_tot += m
        mc += m * cxy
        i_piv += rho * izz_c + m * (cxy @ cxy)             # parallel-axis theorem
    return m_tot, (mc / m_tot), i_piv


mk, ck, ik = body_props(key_parts, (0.0, 0.0))
mh, ch, ih = body_props(hammer_parts, FLANGE)
props = {
    "units": "SI (kg, m, kg m^2); positions are in each body's own frame at rest",
    "key": {"mass": mk, "com_body": ck.tolist(), "I_pivot_zz": ik,
            "pivot_world": [0.0, 0.0], "finger_point_body": [FINGER_X * 1e-3, (KEY_H / 2 + 3) * 1e-3]},
    "hammer": {"mass": mh, "com_body": ch.tolist(), "I_pivot_zz": ih,
               "pivot_world": [fx * 1e-3, fy * 1e-3],
               "strike_point_body": [SHANK_L * 1e-3, CROWN_H * 1e-3],
               "knuckle_body": [KNUCKLE_DX * 1e-3, -5.5e-3]},
    "geometry": {"capstan_x": CAPSTAN_X * 1e-3, "blow_distance": BLOW_DISTANCE * 1e-3,
                 "string_contact_y": (fy + CROWN_H + BLOW_DISTANCE) * 1e-3,
                 "key_dip_at_bed": 10.0e-3},
    "densities_kg_m3": DENSITY,
}
with open(os.path.join(HERE, "mass_properties.json"), "w") as f:
    json.dump(props, f, indent=2)
print(f"key:    m = {mk*1e3:.1f} g, CoM = {ck*1e3} mm, I_pivot = {ik:.3e} kg m^2")
print(f"hammer: m = {mh*1e3:.1f} g, CoM = {ch*1e3} mm, I_pivot = {ih:.3e} kg m^2")


# ---------------- shaded render for the README ----------------
def render(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(12, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    light = np.array([0.3, 0.8, 0.6]); light /= np.linalg.norm(light)
    allv = []
    for name, (solid, rgb) in parts.items():
        verts, tris = solid.tessellate(0.3, 0.3)
        P = np.array([[v.x, v.z, v.y] for v in verts])    # plot with y (up) as the vertical axis
        T = np.array(tris)
        tri = P[T]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        lam = 0.35 + 0.65 * np.abs(n @ light[[0, 2, 1]])
        cols = np.clip(np.outer(lam, rgb), 0, 1)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolors="none"))
        allv.append(P)
    P = np.vstack(allv)
    mins, maxs = P.min(0), P.max(0)
    ax.set_xlim(mins[0], maxs[0]); ax.set_ylim(-150, 150); ax.set_zlim(mins[2] - 10, maxs[2] + 10)
    ax.set_box_aspect((maxs[0] - mins[0], 300, maxs[2] - mins[2] + 20), zoom=1.25)
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()
    ax.set_title("Simplified grand-piano hammer action (CadQuery model, at rest)", fontsize=12)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    # trim the empty margin that 3D axes leave around the model
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        im.crop((max(x0 - 20, 0), max(y0 - 20, 0), min(x1 + 20, im.width), min(y1 + 20, im.height))).save(path)


render(os.path.join(ROOT, "images", "cad_render.png"))
print("wrote STEP/STL files, mass_properties.json and images/cad_render.png")
