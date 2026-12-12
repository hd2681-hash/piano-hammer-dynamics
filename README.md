# Dynamics of a Grand-Piano Hammer Action

**How a finger press on a piano key turns into a hammer hitting a string.** This project covers the CAD model, the rigid-body kinematics and dynamics, and a simulation of the motion.

![Simulated hammer action (mezzo-forte touch, shown 100x slower than real time)](images/hammer_action.gif)

---

## 1. The system and why I chose it

I play piano, so I chose the mechanism I use every day: one key of a **grand-piano action**. When you press a key:

1. The **key** is a lever that rocks on the balance rail. Its back end rises.
2. A **capstan** on the key lifts the **jack**, and the jack pushes up on the **knuckle** of the **hammer**.
3. The **hammer** rotates about its flange pivot toward the string.
4. About 3 mm before the string, the jack slips out from under the knuckle. This is called **let-off** (or escapement). From then on the hammer is in **free flight**, and nothing the pianist does can change it.
5. The hammer hits the string, bounces back, and is caught by the **backcheck**.

It's a good dynamics problem because it combines two rigid bodies rotating about parallel fixed axes, a constraint between them that later releases, free-flight rotation under gravity, and an impact. It also explains why pianists talk about "touch": the only thing you control is **how fast the hammer is moving at let-off**.

## 2. Repository layout

```
piano-hammer-dynamics/
├── README.md                      <- this report
├── requirements.txt
├── cad/
│   ├── build_cad.py               <- parametric CAD model (CadQuery)
│   ├── step/                      <- STEP files: key, hammer, jack, frame, string + full assembly
│   ├── stl/                       <- the same parts as STL meshes
│   └── mass_properties.json       <- mass, CoM and inertia computed from the CAD solids
├── sim/
│   ├── piano_action_sim.py        <- dynamics model, simulation, plots, animation
│   └── results_summary.json       <- key numbers from the simulation
└── images/                        <- render, frames diagram, plots, animation
```

**Run it** (Python 3.10+):

```bash
pip install -r requirements.txt
python cad/build_cad.py          # builds the CAD, exports STEP/STL, computes mass properties
python sim/piano_action_sim.py   # runs the dynamics, writes plots + GIF to images/
```

## 3. CAD model

![CAD render](images/cad_render.png)

The model is built in **CadQuery**, a code-based CAD tool that uses the OpenCascade solid-modeling kernel. It exports standard **STEP** files, so `cad/step/piano_hammer_action_assembly.step` opens directly in SolidWorks or Fusion 360. Every dimension is a named parameter at the top of `cad/build_cad.py`.

| Part | What it represents | Key dimensions | Material (density) |
|---|---|---|---|
| `key` | key lever + keytop + capstan | 450 × 24 × 22 mm, pivot 250 mm from the front, capstan at x = 174 mm | basswood 450, acrylic 1190, brass 8500 kg/m³ |
| `hammer` | shank + butt + knuckle + head | shank Ø7 × 130 mm (pivot → head), knuckle r = 6 mm at 18 mm, head 14 mm wide, crown 32 mm above shank | maple 700, felt/molding 800 kg/m³ |
| `jack` | wippen + jack lumped into one pusher | 8 × 55 mm | treated as massless |
| `frame` | base, balance rail + pin, key-bed rail, hammer rail, flange, bracket | fixed | none (fixed) |
| `string` | the string | Ø1 mm, 47 mm above the hammer crown (blow distance) | none |

**From CAD to dynamics:** `build_cad.py` integrates over each solid to get its **mass, centre of mass and moment of inertia** about the pivot, and the simulation reads those values. The results:

| Body | Mass | CoM in its own body frame | $I_{zz}$ about its pivot |
|---|---|---|---|
| Key | 118.9 g | (−18.5, 1.7) mm | 2.33 × 10⁻³ kg·m² |
| Hammer | 14.1 g | (100.5, 3.8) mm | 1.76 × 10⁻⁴ kg·m² |

## 4. Frames and points of interest

![Frames and points](images/frames_and_points.png)

**Frames.** All rotations are about **z**, which points across the keyboard (out of the page). Both bodies rotate about parallel fixed axes, so this is planar motion in the x–y plane.

| Frame | Origin | Attached to | Rotation |
|---|---|---|---|
| {0} world | balance-rail pivot O | the piano (fixed) | none |
| {K} key | balance-rail pivot O | the key | ψ about z (ψ > 0 means the key front goes down) |
| {H} hammer | flange pivot H = (156, 90) mm in {0} | the hammer | θ about z (θ > 0 means the hammer swings up) |

**Points, and why I chose them:**

| Point | Location (body frame) | Why it matters |
|---|---|---|
| **A**: finger contact on the key | (−240, 15) mm in {K} | This is the **input**. The touch force F acts here, and "key dip" and key speed are measured here. |
| **P**: hammer crown (strike point) | (130, 32) mm in {H} | This is the **output**. Its speed when it reaches the string sets how loud the note is. |
| **G**: hammer centre of mass | (100.5, 3.8) mm in {H} | This is where gravity acts. It controls the hammer's free flight after let-off and its linear momentum. |

Each point is fixed in its own body frame. Rotating that body-frame vector into {0} gives the point's motion in the world frame.

## 5. Dynamics

### 5.1 Kinematics of a point on a rotating body

For a point with fixed body-frame vector $\mathbf r_b$ on a body that rotates by angle $q$ about a fixed pivot $\mathbf O$:

$$\mathbf r = \mathbf O + R(q)\,\mathbf r_b,\qquad R(q)=\begin{bmatrix}\cos q&-\sin q\\ \sin q&\cos q\end{bmatrix}$$

$$\mathbf v = \dot q\,\hat z\times\mathbf r' ,\qquad \mathbf a = \ddot q\,\hat z\times\mathbf r' \;-\; \dot q^{2}\,\mathbf r' \qquad(\mathbf r' = R(q)\mathbf r_b)$$

The first term of $\mathbf a$ is the tangential acceleration and the second is the centripetal acceleration. This gives A from $(\psi,\dot\psi,\ddot\psi)$, and gives P and G from $(\theta,\dot\theta,\ddot\theta)$.

### 5.2 Equations of motion (a hybrid system with four phases)

**Phase 1: key and hammer move together.** While the jack is under the knuckle, the hammer angle is tied to the key angle by the lever ratio

$$\theta = G\,\psi,\qquad G=\frac{\text{capstan arm}}{\text{knuckle arm}} = \frac{174}{18} = 9.67$$

Using Lagrange's equation with the single coordinate ψ, where $T=\tfrac12 I_k\dot\psi^2+\tfrac12 I_h (G\dot\psi)^2$:

$$\underbrace{(I_k + G^2 I_h)}_{I_\text{eff}=1.88\times10^{-2}\,\text{kg m}^2}\ddot\psi = \tau_F(\psi) + \tau_{g,k}(\psi) + G\,\tau_{g,h}(G\psi)$$

where $\tau_F = -F\,(A_{x}\cos\psi - A_{y}\sin\psi)$ is the torque from a constant finger force F pushing down at A, and $\tau_{g} = -m g\,(c_x\cos q - c_y\sin q)$ is each body's gravity torque. About 88% of $I_\text{eff}$ comes from the hammer, because its inertia is multiplied by G². That is why the hammer "feels" heavy at the key.

**Phase 2: let-off, then free flight.** When the crown is 3 mm below the string (θ = 20.8°, key dip 9.0 mm), the jack escapes and the two bodies separate:

$$I_h\,\ddot\theta = \tau_{g,h}(\theta) \qquad\text{(only gravity acts: free rotation about H)}$$

$$I_k\,\ddot\psi = \tau_F + \tau_{g,k} \qquad\text{until the key hits the key bed at 10 mm dip, then } \dot\psi = 0$$

**Phase 3: strike.** When P reaches the string (θ = 22.3°), the hammer bounces back with coefficient of restitution $e$:

$$\dot\theta^{+} = -e\,\dot\theta^{-},\qquad e = 0.6$$

The impulse the string applies comes from the change in angular momentum about H: $J = I_h(1+e)\dot\theta^-/d_P$, where $d_P$ is the horizontal distance from H to P.

**Phase 4: backcheck.** As the hammer falls back, the backcheck catches it when P is 15 mm below the string (θ = 14.7°).

The equations are integrated with `scipy.integrate.solve_ivp` (RK45, tolerance 1e-10). Event detection finds the exact let-off, key-bed, strike and catch times.

### 5.3 Assumptions

- The finger applies a **constant force** F (a "pressed" touch). I use F = 1 N (pp), 5 N (mf) and 20 N (ff).
- The wippen and jack are lumped into one massless pusher with a **constant lever ratio** G (a small-angle linearisation).
- No friction in the pivots, no repetition spring, and no felt compression at the key bed or knuckle.
- Hammer–string contact is an instantaneous impact with e = 0.6. In a real piano the felt stays in contact for about 1–4 ms.

## 6. Results

### 6.1 Angular motion (mf, F = 5 N)

![Angular kinematics](images/angular_kinematics.png)

- **Phase 1** (0–36 ms): both bodies speed up smoothly, and the hammer's angle and angular velocity are exactly 9.67 times the key's.
- **At let-off** the hammer's angular acceleration jumps from about +570 rad/s² to about −73 rad/s², because only gravity is acting on it now. The key, which no longer has to drag the hammer, suddenly accelerates harder until it hits the key bed.
- **At the strike** the hammer's angular velocity flips sign (+20.1 → −12.1 rad/s). Then it decelerates under gravity until the backcheck catches it.

### 6.2 Points A, P, G

![Point kinematics](images/point_kinematics.png)

P moves about 5.4 times faster than A, so the action is a **velocity amplifier**. The mf hammer reaches the string at **2.69 m/s** while the key front is moving at only 0.50 m/s.

### 6.3 Touch → tone

![Touch sweep](images/touch_sweep.png)

| Touch | Finger force | Let-off | Hits string | Crown speed at impact | Hammer ω | String impulse |
|---|---|---|---|---|---|---|
| *pp* | 1 N | 104.9 ms | 108.9 ms | **0.90 m/s** | 6.7 rad/s | 17 mN·s |
| *mf* | 5 N | 36.0 ms | 37.3 ms | **2.69 m/s** | 20.1 rad/s | 52 mN·s |
| *ff* | 20 N | 17.3 ms | 18.0 ms | **5.60 m/s** | 41.8 rad/s | 109 mN·s |

**Sanity checks against a real piano:**
- **Down-weight:** the static force needed to start the key moving comes out to **0.47 N ≈ 48 g**. Real grand pianos are typically regulated to about 50 g. I didn't tune anything to get this; it comes straight from the CAD masses and the lever ratio.
- **Hammer speeds** from about 1 m/s (pp) to about 5–6 m/s (ff) are in the same range as published measurements of real hammers.
- **Timing:** loud notes reach the string much sooner (18 ms) than soft ones (109 ms). This is why soft notes are harder to play in time.

### 6.4 Verification

The script checks its own math (`sim/results_summary.json`):

| Check | Result |
|---|---|
| Analytic $\mathbf v_P = \dot\theta\,\hat z\times\mathbf r$ vs. numerical d/dt of the position | relative error 4 × 10⁻⁹ |
| Energy of the hammer in free flight ($\tfrac12 I_h\dot\theta^2 + m g y_G$) | constant to 1 × 10⁻¹⁵ |
| Work by the finger and gravity in phase 1 vs. kinetic energy at let-off | agree to 3 × 10⁻⁴ |

## 7. Limitations / next steps

- Model the real wippen and repetition lever, so G changes with angle and repetition can be simulated.
- Model the felt as a nonlinear spring ($F = k\,x^p$) instead of using a restitution coefficient. That would give the contact time and the force pulse on the string.
- Use a measured finger force profile instead of a constant force.

## 8. AI tools used

**Tool:** Claude (Anthropic), used in the Claude app with code execution.

**How I used it:**
1. I pasted the full assignment and asked for help finishing it as fast as possible, with simple CAD.
2. Claude offered several candidate systems (slider-crank, windshield-wiper four-bar, piano hammer action). **I chose the piano hammer action.**
3. Claude then wrote:
   - the CadQuery CAD script (`cad/build_cad.py`), including the mass-property extraction
   - the dynamics model and simulation (`sim/piano_action_sim.py`), including the plots and animation
   - a first draft of this README
4. Claude proposed the frames and the points of interest (A, P, G). I reviewed them and kept them.
5. I reviewed the outputs and checked the results against real piano behaviour (down-weight, hammer speeds).

**Decisions that were mine:** the choice of system (piano action) and the final review of the report. **Generated by AI:** the code, the derivations and the first draft of the text.
