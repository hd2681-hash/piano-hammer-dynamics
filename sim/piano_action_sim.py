"""
Dynamics + simulation of a simplified grand-piano hammer action (one key).

Two rigid bodies rotate about parallel fixed axes (z, across the keyboard):
  key    - rotates by psi   about the balance-rail pivot O  (world frame {0}, body frame {K})
  hammer - rotates by theta about the flange pivot H        (body frame {H})

The motion is a hybrid (piecewise) system, like the real action:
  1. Coupled:   finger pushes the key with a constant force F; the jack lifts the hammer
                knuckle, so theta = G * psi  (G = capstan arm / knuckle arm).
  2. Let-off:   when the hammer crown is 3 mm from the string the jack escapes. From here the
                hammer is in FREE FLIGHT (only gravity acts) - the pianist can no longer control it.
  3. Strike:    crown hits the string -> velocity reversed with coefficient of restitution e.
  4. Catch:     the falling hammer is caught by the backcheck (key still held down).
The key keeps going after let-off until it bottoms out on the key bed (front rail felt).

Mass properties come from the CAD model (cad/mass_properties.json, written by cad/build_cad.py).
Run from the repo root:   python sim/piano_action_sim.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyArrow, Polygon
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)

# ------------------------------------------------------------------ parameters
with open(os.path.join(ROOT, "cad", "mass_properties.json")) as f:
    MP = json.load(f)

g = 9.81
m_k, I_k = MP["key"]["mass"], MP["key"]["I_pivot_zz"]
c_k = np.array(MP["key"]["com_body"])                 # key CoM in {K}
A_b = np.array(MP["key"]["finger_point_body"])        # point A (finger) in {K}
m_h, I_h = MP["hammer"]["mass"], MP["hammer"]["I_pivot_zz"]
c_h = np.array(MP["hammer"]["com_body"])              # point G (hammer CoM) in {H}
P_b = np.array(MP["hammer"]["strike_point_body"])     # point P (crown / strike point) in {H}
K_b = np.array(MP["hammer"]["knuckle_body"])          # knuckle centre in {H}
H0 = np.array(MP["hammer"]["pivot_world"])            # flange pivot in {0}
CAPSTAN_X = MP["geometry"]["capstan_x"]
KNUCKLE_ARM = K_b[0]
G = CAPSTAN_X / KNUCKLE_ARM                           # hammer rotation per key rotation (lever ratio)
Y_STRING = MP["geometry"]["string_contact_y"]
LET_OFF = 3.0e-3                                      # jack escapes 3 mm below the string
CHECK_DROP = 15.0e-3                                  # backcheck catches crown 15 mm below the string
KEY_DIP = MP["geometry"]["key_dip_at_bed"]            # 10 mm key dip
E_REST = 0.6                                          # hammer-string coefficient of restitution (assumed)

TOUCHES = {"pp": 1.0, "mf": 5.0, "ff": 20.0}          # constant finger forces [N]


def R(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[c, -s], [s, c]])


def crown_y(th):
    return H0[1] + P_b[0] * np.sin(th) + P_b[1] * np.cos(th)


def key_drop(ps):
    """How far point A has moved down [m] at key angle psi."""
    return (A_b[1]) - (A_b[0] * np.sin(ps) + A_b[1] * np.cos(ps))


TH_STRIKE = brentq(lambda t: crown_y(t) - Y_STRING, 0, 1)
TH_LETOFF = brentq(lambda t: crown_y(t) - (Y_STRING - LET_OFF), 0, 1)
TH_CHECK = brentq(lambda t: crown_y(t) - (Y_STRING - CHECK_DROP), 0, 1)
PSI_BED = brentq(lambda p: key_drop(p) - KEY_DIP, 0, 0.2)
PSI_LETOFF = TH_LETOFF / G


# ------------------------------------------------------------------ torques about each pivot (z, CCW +)
def tau_finger(ps, F):          # force (0, -F) applied at A
    return -F * (A_b[0] * np.cos(ps) - A_b[1] * np.sin(ps))


def tau_key_grav(ps):           # key weight at its CoM
    return -m_k * g * (c_k[0] * np.cos(ps) - c_k[1] * np.sin(ps))


def tau_ham_grav(th):           # hammer weight at its CoM
    return -m_h * g * (c_h[0] * np.cos(th) - c_h[1] * np.sin(th))


I_EFF = I_k + G**2 * I_h        # inertia felt at the key while the jack drives the hammer


def psi_dd_coupled(ps, F):
    return (tau_finger(ps, F) + tau_key_grav(ps) + G * tau_ham_grav(G * ps)) / I_EFF


def psi_dd_free(ps, F):
    return (tau_finger(ps, F) + tau_key_grav(ps)) / I_k


def theta_dd_free(th):
    return tau_ham_grav(th) / I_h


# static force needed to start the key moving ("down-weight")
F_DOWNWEIGHT = -(tau_key_grav(0) + G * tau_ham_grav(0)) / (-A_b[0])


# ------------------------------------------------------------------ hybrid simulation
def simulate(F, t_end=0.25, dt=2e-5):
    """Returns dict of time histories sampled every dt, plus event times."""
    events = {}
    segs = []  # (t0, t1, sol, mode)

    # --- phase 1: coupled
    def f1(t, y):
        return [y[1], psi_dd_coupled(y[0], F)]

    ev_letoff = lambda t, y: y[0] - PSI_LETOFF
    ev_letoff.terminal, ev_letoff.direction = True, 1
    ev_bed = lambda t, y: y[0] - PSI_BED
    ev_bed.terminal, ev_bed.direction = True, 1
    s = solve_ivp(f1, (0, t_end), [0.0, 0.0], events=[ev_letoff, ev_bed], dense_output=True,
                  rtol=1e-10, atol=1e-12, max_step=1e-3)
    segs.append((0.0, s.t[-1], s, "coupled"))
    if s.status != 1 or len(s.t_events[0]) == 0:
        return finish(F, segs, events, t_end, dt)
    t = s.t[-1]
    events["let-off"] = t
    ps, pd = s.y[:, -1]
    y = [ps, pd, G * ps, G * pd]
    key_on_bed, hammer_caught, struck = False, False, False

    # --- phase 2: key and hammer move independently
    while t < t_end - 1e-12:
        def f2(tt, yy):
            pdd = 0.0 if key_on_bed else psi_dd_free(yy[0], F)
            tdd = 0.0 if hammer_caught else theta_dd_free(yy[2])
            return [0.0 if key_on_bed else yy[1], pdd, 0.0 if hammer_caught else yy[3], tdd]

        e_bed = lambda tt, yy: yy[0] - PSI_BED if not key_on_bed else 1.0
        e_bed.terminal, e_bed.direction = True, 1
        e_hit = lambda tt, yy: crown_y(yy[2]) - Y_STRING if not hammer_caught else -1.0
        e_hit.terminal, e_hit.direction = True, 1
        e_chk = lambda tt, yy: (yy[2] - TH_CHECK) if (not hammer_caught) else 1.0
        e_chk.terminal, e_chk.direction = True, -1
        s = solve_ivp(f2, (t, t_end), y, events=[e_bed, e_hit, e_chk], dense_output=True,
                      rtol=1e-10, atol=1e-12, max_step=2e-4)
        segs.append((t, s.t[-1], s, ("bed" if key_on_bed else "keyfree") + "|" +
                     ("caught" if hammer_caught else "flight")))
        t = s.t[-1]
        y = list(s.y[:, -1])
        if s.status != 1:
            break
        if len(s.t_events[0]):
            key_on_bed = True
            y[1] = 0.0
            events.setdefault("key bed", t)
        if len(s.t_events[1]):
            events.setdefault("strike", t)
            events.setdefault("strike_theta_dot", y[3])
            y[3] = -E_REST * y[3]
            struck = True
        if len(s.t_events[2]):
            hammer_caught = True
            y[3] = 0.0
            events.setdefault("caught", t)
        if key_on_bed and hammer_caught:
            # everything is at rest from here; one more (static) segment fills the time axis
            segs.append((t, t_end, None, "rest|" + repr(y)))
            break
    return finish(F, segs, events, t_end, dt)


def finish(F, segs, events, t_end, dt):
    T = np.arange(0, t_end + dt / 2, dt)
    psi, psid, psidd, th, thd, thdd = (np.zeros_like(T) for _ in range(6))
    for t0, t1, sol, mode in segs:
        m = (T >= t0) & (T <= t1)
        if not m.any():
            continue
        tt = T[m]
        if sol is None:  # resting state
            y = eval(mode.split("|")[1])
            psi[m], th[m] = y[0], y[2]
            continue
        Y = sol.sol(np.clip(tt, sol.t[0], sol.t[-1]))
        if mode == "coupled":
            psi[m], psid[m] = Y[0], Y[1]
            psidd[m] = psi_dd_coupled(Y[0], F)
            th[m], thd[m], thdd[m] = G * Y[0], G * Y[1], G * psidd[m]
        else:
            km, hm = mode.split("|")
            psi[m], psid[m] = Y[0], (0.0 if km == "bed" else Y[1])
            psidd[m] = 0.0 if km == "bed" else psi_dd_free(Y[0], F)
            th[m], thd[m] = Y[2], (0.0 if hm == "caught" else Y[3])
            thdd[m] = 0.0 if hm == "caught" else theta_dd_free(Y[2])
    return dict(F=F, t=T, psi=psi, psid=psid, psidd=psidd, th=th, thd=thd, thdd=thdd, events=events)


# ------------------------------------------------------------------ point kinematics (rigid body about a fixed axis)
def point_kin(r_body, origin, q, qd, qdd):
    """Position, velocity, acceleration in {0} of a point fixed in a body rotating about z.
    r = R(q) r_b,  v = w x r,  a = alpha x r + w x (w x r)."""
    c, s = np.cos(q), np.sin(q)
    rx = c * r_body[0] - s * r_body[1]
    ry = s * r_body[0] + c * r_body[1]
    pos = np.stack([origin[0] + rx, origin[1] + ry], -1)
    vel = np.stack([-qd * ry, qd * rx], -1)
    acc = np.stack([-qdd * ry - qd**2 * rx, qdd * rx - qd**2 * ry], -1)
    return pos, vel, acc


def all_points(sim):
    o = np.zeros(2)
    return {
        "A (finger, key)": point_kin(A_b, o, sim["psi"], sim["psid"], sim["psidd"]),
        "P (crown, hammer)": point_kin(P_b, H0, sim["th"], sim["thd"], sim["thdd"]),
        "G (hammer CoM)": point_kin(c_h, H0, sim["th"], sim["thd"], sim["thdd"]),
    }


# ------------------------------------------------------------------ checks
def run_checks(sim):
    t, th, thd = sim["t"], sim["th"], sim["thd"]
    ev = sim["events"]
    # (1) analytic v_P vs numerical derivative of position during free flight before the strike
    m = (t > ev["let-off"] + 1e-4) & (t < ev["strike"] - 1e-4)
    pos, vel, _ = point_kin(P_b, H0, th, thd, sim["thdd"])
    v_num = np.gradient(pos[:, 1], t)
    err_v = np.max(np.abs(v_num[m][1:-1] - vel[m, 1][1:-1])) / np.max(np.abs(vel[m, 1]))
    # (2) energy conservation of the hammer in free flight after the rebound (only gravity acts)
    m2 = (t > ev["strike"] + 1e-4) & (t < ev["caught"] - 1e-4)
    E = 0.5 * I_h * thd[m2] ** 2 + m_h * g * (c_h[0] * np.sin(th[m2]) + c_h[1] * np.cos(th[m2]))
    err_E = (E.max() - E.min()) / E.mean()
    # (3) work-energy during the coupled phase: work by finger + gravity = kinetic energy at let-off
    psis = np.linspace(0, PSI_LETOFF, 4001)
    W = np.trapezoid(tau_finger(psis, sim["F"]) + tau_key_grav(psis) + G * tau_ham_grav(G * psis), psis)
    i = np.searchsorted(t, ev["let-off"]) - 1
    KE = 0.5 * I_EFF * sim["psid"][i] ** 2
    err_W = abs(W - KE) / W
    return err_v, err_E, err_W


# ------------------------------------------------------------------ drawing helpers (mm)
def mm(a):
    return np.asarray(a) * 1e3


def key_outline(ps):
    body = np.array([[-250, -12], [200, -12], [200, 12], [-200, 12], [-200, 15], [-250, 15]])
    cap = np.array([[169, 12], [179, 12], [179, 24], [169, 24]])
    return body @ R(ps).T, cap @ R(ps).T


def hammer_outline(th):
    Hm = mm(H0)
    shank = np.array([[-8, -3.5], [130, -3.5], [130, 3.5], [-8, 3.5]])
    butt = np.array([[-8, -5], [8, -5], [8, 5], [-8, 5]])
    arc = [(130 + 7 * np.cos(a), 28 + 4 * np.sin(a) * 1.0 + 0) for a in np.linspace(0, np.pi, 12)]
    head = np.array([[118, -14], [142, -14]] + [(137, 28)] + [(130 + 7 * np.cos(a), 28 + 4 * np.sin(a)) for a in
                                                               np.linspace(0, np.pi, 12)] + [(123, 28)])
    tf = lambda p: p @ R(th).T + Hm
    return tf(shank), tf(butt), tf(head), tf(np.array([[18, -5.5]]))[0]


def draw_static(ax):
    Hm = mm(H0)
    for xy in ([[-260, -50], [330, -50], [330, -40], [-260, -40]],
               [[-15, -40], [15, -40], [15, -12], [-15, -12]],
               [[-245, -40], [-225, -40], [-225, -22.5], [-245, -22.5]],
               [[Hm[0] - 15, Hm[1] + 22], [Hm[0] + 15, Hm[1] + 22], [Hm[0] + 15, Hm[1] + 32], [Hm[0] - 15, Hm[1] + 32]],
               [[Hm[0] - 10, Hm[1] + 8], [Hm[0] + 10, Hm[1] + 8], [Hm[0] + 10, Hm[1] + 22], [Hm[0] - 10, Hm[1] + 22]]):
        ax.add_patch(Polygon(xy, closed=True, fc="#6b7078", ec="#3d4046", lw=0.8, zorder=1))
    ax.plot([250, 340], [mm(Y_STRING) + 0.5] * 2, color="#b8962e", lw=2.2, zorder=2)
    ax.text(342, mm(Y_STRING), "string", va="center", fontsize=8, color="#7a6420")
    ax.text(-235, -36, "key bed", fontsize=7, color="w", ha="center")
    ax.text(0, -30, "balance\nrail", fontsize=6.5, color="w", ha="center", va="center")


def frame_triad(ax, origin, q, label, L=28, color="k"):
    ex, ey = R(q) @ [L, 0], R(q) @ [0, L]
    a1 = ax.annotate("", xy=origin + ex, xytext=origin, arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.4))
    a2 = ax.annotate("", xy=origin + ey, xytext=origin, arrowprops=dict(arrowstyle="-|>", color="#27ae60", lw=1.4))
    tx = ax.text(*(origin + R(q) @ [-6, -11]), label, fontsize=9, color=color, ha="right", weight="bold")
    return [a1, a2, tx]


def setup_axes(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-275, 365)
    ax.set_ylim(-58, 195)
    ax.set_xlabel("x [mm]  (toward back of piano)")
    ax.set_ylabel("y [mm]")
    ax.grid(alpha=0.15)


class ActionDrawing:
    """All the moving artists for one frame of the side view."""

    def __init__(self, ax, show_labels=True):
        self.ax = ax
        draw_static(ax)
        self.key = Polygon(np.zeros((3, 2)), closed=True, fc="#e3cfa3", ec="#7a6236", lw=1, zorder=3)
        self.cap = Polygon(np.zeros((3, 2)), closed=True, fc="#c9a227", ec="#7a6236", lw=0.8, zorder=4)
        self.jack = Polygon(np.zeros((3, 2)), closed=True, fc="#8e6a43", ec="#4d3820", lw=0.8, zorder=4)
        self.shank = Polygon(np.zeros((3, 2)), closed=True, fc="#c49a63", ec="#6b4f2a", lw=0.8, zorder=5)
        self.butt = Polygon(np.zeros((3, 2)), closed=True, fc="#c49a63", ec="#6b4f2a", lw=0.8, zorder=5)
        self.head = Polygon(np.zeros((3, 2)), closed=True, fc="#9a6b3d", ec="#4d3820", lw=0.8, zorder=5)
        self.knuck = Circle((0, 0), 6, fc="#7d5a3a", ec="#4d3820", lw=0.8, zorder=5)
        for p in (self.key, self.cap, self.jack, self.shank, self.butt, self.head, self.knuck):
            ax.add_patch(p)
        ax.plot(*mm(H0), "o", ms=3.5, color="k", zorder=7)
        ax.plot(0, 0, "o", ms=3.5, color="k", zorder=7)
        self.pts = {k: ax.plot([], [], "o", ms=5.5, color=c, mec="k", mew=0.6, zorder=8)[0]
                    for k, c in (("A", "#2c7fb8"), ("P", "#d7301f"), ("G", "#7b3294"))}
        self.lbl = {k: ax.text(0, 0, k, fontsize=10, weight="bold", color=self.pts[k].get_color(), zorder=9)
                    for k in self.pts} if show_labels else {}
        self.dyn = []

    def update(self, ps, th, thd=0.0, F=None, jack_trip=0.0, show_vel=True):
        for a in self.dyn:
            a.remove()
        self.dyn = []
        body, cap = key_outline(ps)
        self.key.set_xy(body)
        self.cap.set_xy(cap)
        shank, butt, head, kc = hammer_outline(th)
        self.shank.set_xy(shank); self.butt.set_xy(butt); self.head.set_xy(head)
        self.knuck.center = kc
        # jack: from capstan top up to the knuckle; after let-off it trips out toward the player
        base = R(ps) @ [174, 24]
        top_contact = kc + np.array([0, -6])
        L = np.linalg.norm(top_contact - base)
        d = (top_contact - base) / L if jack_trip == 0 else R(jack_trip) @ np.array([0, 1.0])
        if jack_trip > 0:
            L = self._jl
        else:
            self._jl = L
        nrm = np.array([-d[1], d[0]]) * 4
        self.jack.set_xy([base - nrm, base + nrm, base + nrm + d * L, base - nrm + d * L])
        A = mm(R(ps) @ A_b)
        P = mm(H0 + R(th) @ P_b)
        Gp = mm(H0 + R(th) @ c_h)
        for k, p in (("A", A), ("P", P), ("G", Gp)):
            self.pts[k].set_data([p[0]], [p[1]])
            if self.lbl:
                off = {"A": (-4, 10), "P": (8, 4), "G": (-4, -16)}[k]
                self.lbl[k].set_position(p + off)
        # frames {K} and {H} rotate with their bodies; {0} is fixed
        self.dyn += frame_triad(self.ax, np.array([0.0, 0.0]), ps, "{K}", L=30)
        self.dyn += frame_triad(self.ax, mm(H0), th, "{H}", L=24)
        if F is not None and F > 0:
            self.dyn.append(self.ax.add_patch(FancyArrow(A[0], A[1] + 42, 0, -30, width=2.5, head_width=9,
                                                         head_length=8, color="#2c7fb8", zorder=9)))
            self.dyn.append(self.ax.text(A[0] + 8, A[1] + 34, "F", color="#2c7fb8", fontsize=11, weight="bold"))
        if show_vel and abs(thd) > 1e-6:
            v = R(th) @ np.array([-P_b[1], P_b[0]]) * thd  # m/s
            s = 9.0  # mm of arrow per (m/s)
            self.dyn.append(self.ax.add_patch(FancyArrow(P[0], P[1], v[0] * s, v[1] * s, width=1.2, head_width=5,
                                                         head_length=5, color="#d7301f", zorder=9,
                                                         length_includes_head=True)))


# ------------------------------------------------------------------ figures
def fig_frames():
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    setup_axes(ax)
    d = ActionDrawing(ax)
    d.update(0.0, 0.0, F=None, show_vel=False)
    ax.annotate("", xy=(30, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2))
    ax.text(-8, 6, "{0} = {K} at rest\n(z out of page)", fontsize=8, ha="right")
    notes = [((-240, 44), "A: finger contact point on the key\n(input: where the touch force F goes in)"),
             ((175, 150), "P: hammer crown / strike point\n(output: its speed at impact sets loudness)"),
             ((40, 112), "G: hammer centre of mass\n(where gravity acts in free flight)"),
             ((105, 62), "H: flange pivot"), ((-95, -30), "O: balance pivot")]
    for xy, t in notes:
        ax.text(*xy, t, fontsize=8, bbox=dict(fc="w", ec="0.7", alpha=0.9))
    ax.set_title("Frames and points of interest (model at rest, dimensions from the CAD model)")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "frames_and_points.png"))
    plt.close(fig)


def vlines(ax, ev, labels=True):
    for name, c in (("let-off", "#e67e22"), ("strike", "#c0392b"), ("key bed", "#7f8c8d"), ("caught", "#8e44ad")):
        if name in ev:
            ax.axvline(ev[name] * 1e3, color=c, ls="--", lw=1)
            if labels:
                ax.text(ev[name] * 1e3, 1.01, name, color=c, fontsize=8, rotation=0, ha="center",
                        transform=ax.get_xaxis_transform())


def fig_angular(sim, tmax):
    t = sim["t"] * 1e3
    ev = sim["events"]
    fig, axs = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, dpi=150)
    axs[0].plot(t, np.degrees(sim["psi"]), label=r"key $\psi$")
    axs[0].plot(t, np.degrees(sim["th"]), label=r"hammer $\theta$")
    axs[0].set_ylabel("angle [deg]")
    axs[1].plot(t, sim["psid"], label=r"key $\dot\psi$")
    axs[1].plot(t, sim["thd"], label=r"hammer $\dot\theta$")
    axs[1].set_ylabel("angular velocity [rad/s]")
    axs[2].plot(t, sim["psidd"], label=r"key $\ddot\psi$")
    axs[2].plot(t, sim["thdd"], label=r"hammer $\ddot\theta$")
    axs[2].set_ylabel(r"angular accel. [rad/s$^2$]")
    axs[2].set_xlabel("time since the finger starts pressing [ms]")
    for i, a in enumerate(axs):
        vlines(a, ev, labels=(i == 0))
        a.grid(alpha=0.3)
        a.legend(loc="upper left", fontsize=9)
        a.set_xlim(0, tmax * 1e3)
    fig.suptitle(f"Angular kinematics of key and hammer, mezzo-forte touch (F = {sim['F']:.0f} N)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "angular_kinematics.png"))
    plt.close(fig)


def fig_points(sim, tmax):
    t = sim["t"] * 1e3
    pts = all_points(sim)
    fig, axs = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, dpi=150)
    cols = {"A (finger, key)": "#2c7fb8", "P (crown, hammer)": "#d7301f", "G (hammer CoM)": "#7b3294"}
    for name, (p, v, a) in pts.items():
        y0 = p[0, 1]
        axs[0].plot(t, (p[:, 1] - y0) * 1e3, color=cols[name], label=name)
        axs[1].plot(t, v[:, 1], color=cols[name], label=name)
        axs[2].plot(t, np.linalg.norm(a, axis=1), color=cols[name], label=name)
    axs[0].set_ylabel("vertical displacement\nfrom rest [mm]")
    axs[1].set_ylabel(r"vertical velocity $v_y$ [m/s]")
    axs[2].set_ylabel(r"|acceleration| [m/s$^2$]")
    axs[2].set_yscale("log")
    axs[2].set_ylim(0.1, None)
    axs[2].set_xlabel("time since the finger starts pressing [ms]")
    for i, a in enumerate(axs):
        vlines(a, sim["events"], labels=(i == 0))
        a.grid(alpha=0.3)
        a.legend(loc="upper left", fontsize=9)
        a.set_xlim(0, tmax * 1e3)
    fig.suptitle("Position, velocity and acceleration of points A, P and G (in world frame {0})", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "point_kinematics.png"))
    plt.close(fig)


def fig_sweep():
    Fs = np.geomspace(0.6, 30, 40)
    vs, ts = [], []
    for F in Fs:
        s = simulate(F, t_end=0.6, dt=1e-4)
        ev = s["events"]
        if "strike" in ev:
            vs.append(ev["strike_theta_dot"] * np.linalg.norm(P_b))
            ts.append(ev["strike"] * 1e3)
        else:
            vs.append(np.nan); ts.append(np.nan)
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.plot(Fs, vs, "-o", ms=3, color="#d7301f", label="hammer speed at the string")
    ax.set_xscale("log")
    ax.set_xlabel("constant finger force F [N]   (log scale)")
    ax.set_ylabel("hammer crown speed at impact [m/s]", color="#d7301f")
    ax2 = ax.twinx()
    ax2.plot(Fs, ts, "-s", ms=3, color="#2c7fb8", label="time from key press to strike")
    ax2.set_ylabel("time to strike [ms]", color="#2c7fb8")
    ax2.set_yscale("log")
    for name, F in TOUCHES.items():
        ax.axvline(F, color="0.6", ls=":", lw=1)
        ax.text(F, 1.01, name, ha="center", transform=ax.get_xaxis_transform(), fontsize=10, style="italic")
    ax.axvline(F_DOWNWEIGHT, color="k", ls="--", lw=1)
    ax.text(F_DOWNWEIGHT * 1.04, 0.55, f"down-weight\n{F_DOWNWEIGHT:.2f} N\n({F_DOWNWEIGHT / g * 1e3:.0f} g)",
            transform=ax.get_xaxis_transform(), fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.set_title("Touch -> tone: pressing harder makes the hammer arrive faster and sooner")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "touch_sweep.png"))
    plt.close(fig)
    return Fs, np.array(vs), np.array(ts)


def animate(sim, path_gif, slow=100, fps=25):
    t = sim["t"]
    ev = sim["events"]
    t_stop = ev.get("caught", t[-1]) + 0.012
    t_lead = 0.006                                     # show the key at rest briefly first
    n = int((t_stop + t_lead) * slow * fps)
    T = np.linspace(-t_lead, t_stop, n)
    idx = np.clip(np.searchsorted(t, np.clip(T, 0, None)), 0, len(t) - 1)
    pts = all_points(sim)
    vP = pts["P (crown, hammer)"][1]

    fig = plt.figure(figsize=(13, 5.6), dpi=80)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.35, 1], hspace=0.35, wspace=0.22)
    ax = fig.add_subplot(gs[:, 0])
    setup_axes(ax)
    d = ActionDrawing(ax)
    title = ax.set_title("", fontsize=12)
    phase_txt = ax.text(-265, 180, "", fontsize=11, weight="bold", va="top")
    ax.text(-265, 160, f"F = {sim['F']:.0f} N (mezzo-forte),  shown {slow}x slower than real time",
            fontsize=9, va="top", color="0.3")

    tm = t * 1e3
    a1 = fig.add_subplot(gs[0, 1])
    yP = (pts["P (crown, hammer)"][0][:, 1] - pts["P (crown, hammer)"][0][0, 1]) * 1e3
    yA = -(pts["A (finger, key)"][0][:, 1] - pts["A (finger, key)"][0][0, 1]) * 1e3
    a1.plot(tm, yP, color="#d7301f", label="crown P rise [mm]")
    a1.plot(tm, yA, color="#2c7fb8", label="key dip at A [mm]")
    a1.axhline(mm(Y_STRING - crown_y(0)), color="#b8962e", lw=1, ls="--")
    a1.legend(fontsize=8, loc="center right")
    a1.set_xlim(-t_lead * 1e3, t_stop * 1e3)
    a1.grid(alpha=0.3)
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    a2.plot(tm, vP[:, 1], color="#d7301f", label=r"crown P  $v_y$ [m/s]")
    a2.plot(tm, -pts["A (finger, key)"][1][:, 1], color="#2c7fb8", label=r"key A  $-v_y$ [m/s]")
    a2.set_xlabel("time [ms]")
    a2.legend(fontsize=8, loc="lower left")
    a2.grid(alpha=0.3)
    for a in (a1, a2):
        vlines(a, ev, labels=False)
    cur = [a1.axvline(0, color="k", lw=1), a2.axvline(0, color="k", lw=1)]

    def phase(tt):
        if tt < 0:
            return "at rest", "0.3"
        if tt < ev.get("let-off", 1e9):
            return "1. key + jack drive the hammer", "#2c7fb8"
        if tt < ev.get("strike", 1e9):
            return "2. let-off: hammer in free flight", "#e67e22"
        if tt < ev.get("strike", 1e9) + 0.0012:
            return "3. STRIKE!", "#c0392b"
        if tt < ev.get("caught", 1e9):
            return "4. rebound (free flight)", "#e67e22"
        return "5. caught by the backcheck", "#8e44ad"

    def frame(k):
        tt = T[k]
        i = idx[k]
        ps, th, thd = (sim["psi"][i], sim["th"][i], sim["thd"][i]) if tt >= 0 else (0.0, 0.0, 0.0)
        trip = 0.0
        if tt >= ev.get("let-off", 1e9):
            trip = min((tt - ev["let-off"]) / 0.002, 1.0) * 0.22
        d.update(ps, th, thd, F=sim["F"] if tt >= 0 else None, jack_trip=trip)
        p, c = phase(tt)
        phase_txt.set_text(p); phase_txt.set_color(c)
        title.set_text(f"Grand-piano hammer action   t = {max(tt, 0) * 1e3:5.1f} ms")
        for cl in cur:
            cl.set_xdata([tt * 1e3, tt * 1e3])
        return []

    anim = FuncAnimation(fig, frame, frames=n, interval=1000 / fps)
    anim.save(path_gif, writer=PillowWriter(fps=fps))
    frame(int(np.searchsorted(T, ev["strike"])))
    fig.savefig(os.path.join(IMG, "animation_strike_frame.png"), dpi=110)
    plt.close(fig)
    return n


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    print(f"lever ratio G = {G:.3f};  I_eff = {I_EFF:.4e} kg m^2  (key {I_k:.3e} + G^2*hammer {G**2 * I_h:.3e})")
    print(f"theta: let-off {np.degrees(TH_LETOFF):.2f} deg, strike {np.degrees(TH_STRIKE):.2f} deg, "
          f"backcheck {np.degrees(TH_CHECK):.2f} deg;  psi: let-off {np.degrees(PSI_LETOFF):.3f} deg "
          f"(key dip {key_drop(PSI_LETOFF) * 1e3:.2f} mm), key bed {np.degrees(PSI_BED):.3f} deg")
    print(f"down-weight (static force to start the key moving) = {F_DOWNWEIGHT:.3f} N = {F_DOWNWEIGHT / g * 1e3:.1f} g")

    summary = {"G": G, "I_eff": I_EFF, "downweight_N": F_DOWNWEIGHT, "touches": {}}
    for name, F in TOUCHES.items():
        s = simulate(F, t_end=0.6, dt=1e-5)
        ev = s["events"]
        i = np.searchsorted(s["t"], ev["let-off"]) - 1
        v_strike = ev["strike_theta_dot"] * np.linalg.norm(P_b)
        omega = ev["strike_theta_dot"]
        # impulse the string gives the hammer: change in angular momentum / moment arm of P about H
        arm = (R(TH_STRIKE) @ P_b)[0]
        J = I_h * (1 + E_REST) * omega / arm
        summary["touches"][name] = dict(
            F_N=F, t_letoff_ms=ev["let-off"] * 1e3, t_strike_ms=ev["strike"] * 1e3,
            key_speed_at_letoff_m_s=float(s["psid"][i] * np.linalg.norm(A_b)),
            hammer_omega_at_strike_rad_s=omega, crown_speed_at_strike_m_s=v_strike,
            hammer_angular_momentum_at_strike=I_h * omega, string_impulse_Ns=J,
            t_caught_ms=ev.get("caught", np.nan) * 1e3)
        print(f"{name}: F={F:5.1f} N  let-off {ev['let-off'] * 1e3:6.1f} ms  strike {ev['strike'] * 1e3:6.1f} ms  "
              f"omega {omega:6.2f} rad/s  crown speed {v_strike:5.2f} m/s  impulse {J * 1e3:.2f} mN*s")

    ref = simulate(TOUCHES["mf"], t_end=0.06, dt=1e-5)
    ev = ref["events"]
    ev_v, ev_E, ev_W = run_checks(ref)
    summary["checks"] = {"velocity_vs_numerical_derivative_rel_err": ev_v,
                         "free_flight_energy_drift_rel": ev_E, "work_energy_rel_err": ev_W}
    print(f"checks: v_P analytic vs d/dt(position) rel err {ev_v:.2e} | free-flight energy drift {ev_E:.2e} | "
          f"work-energy (finger+gravity work vs KE at let-off) rel err {ev_W:.2e}")
    tmax = ev["caught"] + 0.008
    fig_frames()
    fig_angular(ref, tmax)
    fig_points(ref, tmax)
    fig_sweep()
    n = animate(ref, os.path.join(IMG, "hammer_action.gif"))
    with open(os.path.join(HERE, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote figures + animation ({n} frames) to images/, results to sim/results_summary.json")
