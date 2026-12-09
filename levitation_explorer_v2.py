"""
levitation_explorer_v2.py
=========================
Potential energy, equilibrium and stability of a diamagnetic (superconducting)
sphere levitating in the field of several coils. Stand-alone script.

    U(r) = m g z + K_MAG * V * |B(r)|^2 / mu0

What it does:
  1. Pre-computes the field of each coil with I = 1 A (the field is linear in
     the current), so changing currents is instantaneous: B = sum_k I_k * b_k.
     Fields are cached on disk (.field_cache/).
  2. Finds the equilibrium points automatically (starting from the z axis and
     from every local minimum of U on the 3D grid) and classifies them with the
     full 3D Hessian of U:
       - all eigenvalues > 0  ->  stable equilibrium
       - normal-mode frequencies f_i = sqrt(lambda_i / m) / (2 pi) and directions.
  3. Interactive window (current sliders): 3D surfaces of U in the y-z and x-y
     planes through the equilibrium, stability maps with force lines, axial
     profile U(z), horizontal profiles U(x), U(y) at z = z_eq, and results panel.

Requirements: numpy, scipy, matplotlib.
"""
import copy
import hashlib
import inspect
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.patches import Circle
from matplotlib.widgets import Slider, Button, CheckButtons
from scipy import ndimage

import functions6
from functions6 import field_total3D

# =============================================================================
# 1. PARAMETERS  (everything you will usually want to change is here)
# =============================================================================
mu0 = 4 * np.pi * 1e-7
g = 9.8
default_i = 4

# --- Sphere: lead shell with plastic core ------------------------------------
rad_1 = 0.001004           # outer radius (m)
rad_2 = 0.001             # core radius (m)
density = 11300           # lead (kg/m^3)
plastic_density = 1340
hedensity = 0             # density of the surrounding medium (He) -> buoyancy

# Magnetic energy prefactor: U_mag = K_MAG * V * B^2 / mu0
K_MAG = 1 / 4

# --- Coils -------------------------------------------------------------------
coil_defs = [
    {"a": 0.01, "current": 0.9 * default_i, "kwargs": {"z0": 0.0, "n": 360}},                # Coil 1
    {"a": 0.03, "current": -1.0 * default_i, "kwargs": {"z0": 0.0, "n": 360}},               # Coil 2
    {"a": 0.013,  "current": 0.17, "kwargs": {"x0": 0.025, "z0": 0.015, "sidex": True, "n": 708}},   # Lateral X
    {"a": 0.013,  "current": 0.17, "kwargs": {"x0": -0.025, "z0": 0.015, "sidex": True, "n": 708}},  # Lateral X2
    {"a": 0.006,  "current": 0.0, "kwargs": {"z0": 0.005, "sidey": True, "n": 500}},           # Lateral Y
]
COIL_NAMES = ["Coil 1", "Coil 2", "Lateral X", "Lateral X2", "Lateral Y"]

# --- Computation regions -----------------------------------------------------
AXIS_Z = (-0.03, 0.03, 2000)          # z axis (x = y = 0), as in the original script
GRID = {                              # 3D box used for maps, surfaces and equilibrium search (min, max, n)
    "x": (-0.010, 0.010, 51),
    "y": (-0.010, 0.010, 51),
    "z": "auto",                      # "auto" = z_eq ± GRID_Z_HALF with GRID_Z_N points, or (min, max, n)
}
GRID_Z_HALF, GRID_Z_N = 0.004, 81     # the well is usually much stiffer in z: finer resolution
HORIZ = (-0.015, 0.015, 1501)         # horizontal profiles at z_eq: coordinate range (m) and points
FD_STEP = 2e-5                        # finite-difference step for the Hessian (m)

# --- Interactive explorer ----------------------------------------------------
SLIDER_MAX = None                     # None = automatic; or a list per coil, e.g. [6, 6, 1, 1] (A)

# --- What to show ------------------------------------------------------------
SAVE_FIGS = False                     # save a PNG of each figure
USE_CACHE = True

# =============================================================================
# 2. SPHERE
# =============================================================================
V_sphere = (4 / 3) * np.pi * rad_1**3                    # volume that excludes the field
V_core = (4 / 3) * np.pi * rad_2**3
m_inertial = (V_sphere - V_core) * density + V_core * plastic_density
m_grav = m_inertial - V_sphere * hedensity               # apparent weight (with buoyancy)
WEIGHT = m_grav * g

# display units
MM, UJ, UN = 1e3, 1e6, 1e6                               # m->mm, J->µJ, N->µN


# =============================================================================
# 3. FIELD: robust call + superposition of unit fields + cache
# =============================================================================
def _call_field(x, y, z, coils, chunk=5000):
    """Calls field_total3D with arrays of any shape (flattens and splits in chunks).
    Points lying exactly on a wire give inf/NaN (singular field); the warnings are
    silenced here and those points are handled later."""
    x, y, z = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, z)))
    shape = x.shape
    xf, yf, zf = x.ravel(), y.ravel(), z.ravel()
    out = np.empty((3, xf.size))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(0, xf.size, chunk):
            s = slice(i, i + chunk)
            r = field_total3D(xf[s], yf[s], zf[s], coils)
            for c in range(3):
                out[c, s] = np.asarray(r[c]).ravel()
    return out.reshape((3,) + shape)


def unit_fields(x, y, z, coils=coil_defs):
    """b[k] = field (Bx,By,Bz) of coil k with I = 1 A  ->  (ncoil, 3, ...)."""
    res = []
    for c in coils:
        ck = copy.deepcopy(c)
        ck["current"] = 1.0
        res.append(_call_field(x, y, z, [ck]))
    return np.array(res)


def _cache_key(tag, spec):
    geom = [(c["a"], sorted(c.get("kwargs", {}).items())) for c in coil_defs]
    try:
        src = inspect.getsource(functions6)
    except (OSError, TypeError):
        src = ""
    h = hashlib.md5(repr((tag, spec, geom, src)).encode()).hexdigest()[:12]
    return os.path.join(".field_cache", f"{tag}_{h}.npy")


def cached_unit_fields(tag, spec, x, y, z):
    path = _cache_key(tag, spec)
    if USE_CACHE and os.path.exists(path):
        return np.load(path)
    t0 = time.time()
    print(f"  computing unit fields '{tag}' ({np.size(x)} points x {len(coil_defs)} coils)...")
    b = unit_fields(x, y, z)
    print(f"  ... {time.time() - t0:.1f} s")
    if USE_CACHE:
        os.makedirs(".field_cache", exist_ok=True)
        np.save(path, b)
    return b


def B2_from(b, I):
    """|B|^2 from unit fields. Coils with I = 0 are skipped, so a singular point
    of a switched-off coil (0 * inf = NaN) does not contaminate the result."""
    I = np.asarray(I, float)
    on = np.flatnonzero(I)
    if on.size == 0:
        return np.zeros(b.shape[2:])
    Bv = np.tensordot(I[on], b[on], axes=1)
    return (Bv**2).sum(axis=0)


def U_from(b, I, z):
    return m_grav * g * z + K_MAG * V_sphere * B2_from(b, I) / mu0


def _stencil(p, h):
    """19 points for gradient and Hessian with central differences."""
    E = np.eye(3) * h
    pts = [p]
    for i in range(3):
        pts += [p + E[i], p - E[i]]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for si in (1, -1):
            for sj in (1, -1):
                pts.append(p + si * E[i] + sj * E[j])
    return np.array(pts).T


# =============================================================================
# 4. TRAP MODEL
# =============================================================================
class Trap:
    def __init__(self):
        print(f"Sphere mass: {m_inertial * 1e6:.3f} mg   (weight = {WEIGHT * UN:.2f} µN)")
        self.I0 = np.array([c["current"] for c in coil_defs], float)
        # z axis
        self.z_ax = np.linspace(*AXIS_Z)
        self.b_ax = self._sanitize(
            cached_unit_fields("axis", AXIS_Z, 0 * self.z_ax, 0 * self.z_ax, self.z_ax), "axis")
        # 3D box (if GRID["z"] == "auto" it is centred on the stable on-axis equilibrium)
        if GRID["z"] == "auto":
            GRID["z"] = self._auto_z()
            print(f"  automatic z box: {GRID['z'][0] * MM:.2f} … {GRID['z'][1] * MM:.2f} mm")
        self.x, self.y, self.z = (np.linspace(*GRID[k]) for k in "xyz")
        self.h = np.array([v[1] - v[0] for v in (self.x, self.y, self.z)])
        X, Y, Z = np.meshgrid(self.x, self.y, self.z, indexing="ij")
        self.Zg = Z
        self.b_grid = self._sanitize(cached_unit_fields("grid", GRID, X, Y, Z), "grid")
        self.boundary = np.zeros(X.shape, bool)
        self.boundary[[0, -1], :, :] = self.boundary[:, [0, -1], :] = self.boundary[:, :, [0, -1]] = True
        self._check_linearity()

    def _sanitize(self, b, tag):
        """Points on a coil wire (field = inf/NaN) are recorded per coil and set to 0.
        When that coil carries current, those points are treated as walls (U = max)."""
        bad = ~np.isfinite(b).all(axis=1)                       # (ncoil, ...)
        if bad.any():
            for k in np.flatnonzero(bad.reshape(len(b), -1).any(axis=1)):
                print(f"  note: {bad[k].sum()} '{tag}' points lie on the wire of {COIL_NAMES[k]} "
                      f"(singular field) -> treated as walls when that coil is on")
        setattr(self, f"bad_{tag}", bad)
        return np.where(np.isfinite(b), b, 0.0)

    def _walls(self, bad, I):
        on = np.asarray(I) != 0
        return bad[on].any(axis=0) if on.any() else np.zeros(bad.shape[1:], bool)

    def U_axis(self, I):
        U = U_from(self.b_ax, I, self.z_ax)
        U[self._walls(self.bad_axis, I)] = np.nan
        return U

    def _auto_z(self):
        U = self.U_axis(self.I0)
        F = -np.gradient(U, self.z_ax)
        dF = np.gradient(F, self.z_ax)
        with np.errstate(invalid="ignore"):
            idx = [i for i in np.where(np.sign(F[:-1]) * np.sign(F[1:]) < 0)[0] if dF[i] < 0]
        if not idx:
            print("  WARNING: no stable on-axis equilibrium found with the initial currents; "
                  "set GRID['z'] = (zmin, zmax, n) by hand")
        zc = self.z_ax[idx[-1]] if idx else 0.5 * (AXIS_Z[0] + AXIS_Z[1])
        return (zc - GRID_Z_HALF, zc + GRID_Z_HALF, GRID_Z_N)

    def axisymmetric(self, I):
        return all(I[k] == 0 for k, c in enumerate(coil_defs)
                   if c.get("kwargs", {}).get("sidex") or c.get("kwargs", {}).get("sidey"))

    def _check_linearity(self):
        """Checks that the superposition reproduces field_total3D with all coils."""
        p = np.array([[0.0, 0.001, -0.002], [0.0, -0.002, 0.001], [0.010, 0.012, 0.015]])
        Bd = _call_field(p[0], p[1], p[2], coil_defs)
        Bs = np.tensordot(self.I0, unit_fields(p[0], p[1], p[2]), axes=1)
        err = np.abs(Bd - Bs).max() / max(np.abs(Bd).max(), 1e-30)
        if err > 1e-6:
            print(f"  WARNING: superposition differs from field_total3D (relative error {err:.1e})")

    # --- energy at arbitrary points ------------------------------------------
    def U_points(self, P, I):
        return U_from(unit_fields(P[0], P[1], P[2]), I, P[2])

    def grad_hess(self, p, I, h=FD_STEP):
        U = self.U_points(_stencil(p, h), I)
        grad, H = np.zeros(3), np.zeros((3, 3))
        for i in range(3):
            grad[i] = (U[1 + 2 * i] - U[2 + 2 * i]) / (2 * h)
            H[i, i] = (U[1 + 2 * i] - 2 * U[0] + U[2 + 2 * i]) / h**2
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
            pp, pm, mp, mm = U[7 + 4 * k: 11 + 4 * k]
            H[i, j] = H[j, i] = (pp - pm - mp + mm) / (4 * h**2)
        return grad, H

    def _inside(self, p):
        return (abs(p[0]) <= abs(GRID["x"][1]) * 1.5 and abs(p[1]) <= abs(GRID["y"][1]) * 1.5
                and AXIS_Z[0] <= p[2] <= AXIS_Z[1])

    def newton(self, p0, I, maxit=40):
        p = np.array(p0, float)
        for _ in range(maxit):
            gr, H = self.grad_hess(p, I)
            if not (np.all(np.isfinite(gr)) and np.all(np.isfinite(H))):
                return None
            try:
                step = -np.linalg.solve(H, gr)
            except np.linalg.LinAlgError:
                step = -np.linalg.lstsq(H, gr, rcond=None)[0]
            n = np.linalg.norm(step)
            if n > 1e-3:
                step *= 1e-3 / n
            p = p + step
            if not self._inside(p):
                return None
            if n < 1e-10:
                break
        gr, H = self.grad_hess(p, I)
        if not np.all(np.isfinite(H)) or np.linalg.norm(gr) > 1e-4 * WEIGHT:
            return None
        return p, H

    # --- equilibria ----------------------------------------------------------
    def grid_minima(self, Ug, max_n=20):
        """Local minima of U on the 3D grid (interior points lower than their 26 neighbours)."""
        mf = ndimage.minimum_filter(Ug, size=3, mode="nearest")
        cand = (Ug == mf) & ~self.boundary
        idx = np.argwhere(cand)
        if len(idx) > max_n:
            idx = idx[np.argsort(Ug[tuple(idx.T)])[:max_n]]
        return [np.array([self.x[i], self.y[j], self.z[k]]) for i, j, k in idx]

    def equilibria(self, I, Ug=None, extra_seeds=()):
        """Equilibria (grad U = 0). Starting points for Newton:
          - sign changes of F_z along the z axis (x = y = 0)        -> on-axis equilibria
          - every local minimum of U on the 3D grid                  -> any stable well in the box
          - extra seeds (e.g. the previous equilibrium of the explorer)"""
        Uax = self.U_axis(I)
        F = -np.gradient(Uax, self.z_ax)
        with np.errstate(invalid="ignore"):
            idx = np.where(np.sign(F[:-1]) * np.sign(F[1:]) < 0)[0]
        seeds = [np.array([0.0, 0.0, self.z_ax[i] - F[i] * (self.z_ax[i + 1] - self.z_ax[i]) / (F[i + 1] - F[i])])
                 for i in idx]
        if Ug is None:
            Ug = self.U_grid(I)
        seeds += self.grid_minima(Ug)
        seeds += [np.asarray(p, float) for p in extra_seeds if p is not None]
        found = []
        for s0 in seeds:
            r = self.newton(s0, I)
            if r is None:
                continue
            p, H = r
            if any(np.linalg.norm(p - e["p"]) < 1e-6 for e in found):
                continue
            lam, vec = np.linalg.eigh(H)
            found.append({
                "p": p, "H": H, "lam": lam, "vec": vec,
                "stable": bool(np.all(lam > 0)),
                "freq": np.sign(lam) * np.sqrt(np.abs(lam) / m_inertial) / (2 * np.pi),
                "U": float(self.U_points(p[:, None], I)[0]),
            })
        found.sort(key=lambda e: e["p"][2])
        return found

    # --- energy on the 3D grid -------------------------------------------------
    def U_grid(self, I):
        Ug = U_from(self.b_grid, I, self.Zg)
        wall = self._walls(self.bad_grid, I) | ~np.isfinite(Ug)
        if wall.any():
            Ug[wall] = Ug[~wall].max()
        return Ug

    def best_stable(self, I, prev=None):
        """Selected stable equilibrium: closest to the previous one, or the lowest-energy one."""
        Ug = self.U_grid(I)
        eqs = self.equilibria(I, Ug, extra_seeds=[prev])
        st = [e for e in eqs if e["stable"]]
        if not st:
            return None, eqs, Ug
        if prev is not None:
            return min(st, key=lambda e: np.linalg.norm(e["p"] - prev)), eqs, Ug
        return min(st, key=lambda e: e["U"]), eqs, Ug

    def horizontal_profiles(self, I, p0):
        """U along x (y = y_eq) and along y (x = x_eq) at z = z_eq, by direct field evaluation."""
        s = np.linspace(*HORIZ)
        out = {"s": s}
        for key, P in (("x", np.array([s, np.full_like(s, p0[1]), np.full_like(s, p0[2])])),
                       ("y", np.array([np.full_like(s, p0[0]), s, np.full_like(s, p0[2])]))):
            b = unit_fields(P[0], P[1], P[2])
            bad = ~np.isfinite(b).all(axis=1)
            U = U_from(np.where(np.isfinite(b), b, 0.0), I, P[2])
            U[self._walls(bad, I)] = np.nan
            out["U" + key] = U
        out["Fx"] = -np.gradient(out["Ux"], s)
        return out


# =============================================================================
# 5. UTILITIES
# =============================================================================
def slice_at(A, axis, coords, value):
    """Slice of a 3D array at 'value' along 'axis' with linear interpolation."""
    i = int(np.clip(np.searchsorted(coords, value) - 1, 0, len(coords) - 2))
    w = float(np.clip((value - coords[i]) / (coords[i + 1] - coords[i]), 0, 1))
    a0, a1 = np.take(A, i, axis=axis), np.take(A, i + 1, axis=axis)
    return (1 - w) * a0 + w * a1


def nearest(coords, value):
    return int(np.argmin(abs(coords - value)))


def hessian_grid(Ug, h):
    gx, gy, gz = np.gradient(Ug, *h)
    Hxx, Hxy, Hxz = np.gradient(gx, *h)
    _, Hyy, Hyz = np.gradient(gy, *h)
    Hzz = np.gradient(gz, h[2], axis=2)
    return np.stack([np.stack([Hxx, Hxy, Hxz], -1),
                     np.stack([Hxy, Hyy, Hyz], -1),
                     np.stack([Hxz, Hyz, Hzz], -1)], -2), (gx, gy, gz)


def mode_label(vec):
    vz = abs(vec[2])
    return "vertical" if vz > 0.7 else ("horizontal" if vz < 0.3 else "mixed")


def describe(eq):
    """Results text for the console and the info panel."""
    if eq is None:
        return "NO STABLE EQUILIBRIUM\nwith these currents", False
    p = eq["p"] * MM
    lines = ["Stable equilibrium",
             f"  (x, y, z) = ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) mm",
             "Normal modes:"]
    for lam, f, v in zip(eq["lam"], eq["freq"], eq["vec"].T):
        lines.append(f"  {mode_label(v):10s} f = {f:6.2f} Hz  k = {lam * 1e3:.3f} mN/m")
    return "\n".join(lines), True


def print_report(trap_model, I):
    eq, eqs, _ = trap_model.best_stable(I)
    print("\nEquilibrium points found:")
    for e in eqs:
        p = e["p"] * MM
        kind = "STABLE" if e["stable"] else "unstable"
        fr = ", ".join(f"{mode_label(v)}:{f:.2f}" for f, v in zip(e["freq"], e["vec"].T))
        print(f"  ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) mm  ->  {kind:8s}  f [Hz] = {fr}")
    if not eqs:
        print("  none found")
    print()
    print(describe(eq)[0])
    print()
    return eq


# =============================================================================
# 6. FIGURE A: INTERACTIVE EXPLORER
# =============================================================================
class Explorer:
    CMAP = "viridis"

    def __init__(self, model):
        self.m = model
        self.I = model.I0.copy()
        self.prev_p = None
        self.fig = plt.figure(figsize=(20, 10.5))
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("Levitation explorer")
        gs = self.fig.add_gridspec(2, 5, left=0.02, right=0.965, top=0.95, bottom=0.25,
                                   wspace=0.75, hspace=0.3, width_ratios=[1.15, 0.035, 1, 1, 1])
        self.ax_s_yz = self.fig.add_subplot(gs[0, 0], projection="3d")
        self.ax_m_yz = self.fig.add_subplot(gs[0, 2])
        self.ax_axis = self.fig.add_subplot(gs[0, 3])
        self.ax_hor = self.fig.add_subplot(gs[0, 4])
        self.ax_s_xy = self.fig.add_subplot(gs[1, 0], projection="3d")
        self.ax_m_xy = self.fig.add_subplot(gs[1, 2])
        self.ax_info = self.fig.add_subplot(gs[1, 3:5])
        self.ax_axis_F = self.ax_axis.twinx()
        self.ax_hor_F = self.ax_hor.twinx()
        self.ax_s_xy.view_init(elev=40, azim=-60)

        # shared colorbar (ΔU). Non-linear scale to resolve the bottom of the well.
        self.norm = colors.PowerNorm(gamma=0.5, vmin=0, vmax=1)
        self.sm = cm.ScalarMappable(norm=self.norm, cmap=self.CMAP)
        cax = self.fig.add_subplot(gs[:, 1])
        self.cb = self.fig.colorbar(self.sm, cax=cax, location="left")
        self.cb.set_label("ΔU = U − U_eq  (µJ)")

        # sliders
        self.sliders = []
        auto = max(3 * default_i, 1.5 * np.abs(self.I).max())
        for k, name in enumerate(COIL_NAMES):
            rng = SLIDER_MAX[k] if SLIDER_MAX is not None else auto
            ax = self.fig.add_axes([0.10, 0.16 - k * 0.035, 0.45, 0.022])
            s = Slider(ax, f"{name} (A)", -rng, rng, valinit=self.I[k], valstep=rng / 300)
            s.on_changed(self._on_change)
            self.sliders.append(s)
        axb = self.fig.add_axes([0.62, 0.10, 0.07, 0.04])
        self.btn = Button(axb, "Reset")
        self.btn.on_clicked(lambda _: [s.reset() for s in self.sliders])
        # lock scales: freeze colour scale and axis limits to compare configurations by eye
        self.locked = None
        axl = self.fig.add_axes([0.70, 0.095, 0.09, 0.05])
        axl.set_frame_on(False)
        self.chk = CheckButtons(axl, ["Lock scales"], [False])
        self.chk.on_clicked(self._toggle_lock)
        self.fig.text(0.62, 0.06, "Drag the sliders to change currents; drag the 3D plots to rotate.\n"
                      "'Lock scales' freezes colours and axes to compare configurations.",
                      fontsize=9, color="0.4")

        self.timer = self.fig.canvas.new_timer(interval=180)
        self.timer.single_shot = True
        self.timer.add_callback(self.update)
        self.update()

    def _toggle_lock(self, _):
        if self.chk.get_status()[0]:
            self.locked = {"vmax": self.vmax, "Fx": getattr(self, "Fx_lim", None)}
        else:
            self.locked = None
        self.update()

    def _on_change(self, _):
        try:
            self.timer.stop()
            self.timer.start()
        except Exception:
            self.update()

    # ------------------------------------------------------------------------
    def update(self):
        self.I = np.array([s.val for s in self.sliders])
        m = self.m
        eq, eqs, Ug = m.best_stable(self.I, self.prev_p)
        if eq is not None:
            self.prev_p = eq["p"]
            p0, Uref = eq["p"], eq["U"]
        else:
            k = np.unravel_index(np.argmin(Ug), Ug.shape)
            p0 = np.array([0.0, 0.0, m.z[k[2]]])
            Uref = Ug.min()
        dU = Ug - Uref

        # horizontal profiles through the equilibrium (direct field evaluation)
        self.hor = m.horizontal_profiles(self.I, p0)
        # colour scale: on each side of the equilibrium (±x, ±y) take the highest point of the
        # horizontal profile inside the 3D box; use the lowest of those four walls
        sv, walls = self.hor["s"], []
        for key, c in (("Ux", p0[0]), ("Uy", p0[1])):
            inside = np.abs(sv) <= m.x[-1]
            for side in (inside & (sv < c), inside & (sv > c)):
                if side.any():
                    top = np.nanmax(self.hor[key][side]) - Uref
                    if top > 0:
                        walls.append(top)
        vmax = 1.5 * min(walls) if (eq is not None and walls) else max(np.percentile(dU, 40), 1e-15)
        if self.locked is not None:
            vmax = self.locked["vmax"]
        self.vmax = vmax
        self.norm.vmin, self.norm.vmax = 0, vmax * UJ
        self.sm.set_norm(self.norm)
        Hg, grads = hessian_grid(Ug, m.h)
        lam_min = np.linalg.eigvalsh(Hg)[..., 0]

        sl_yz = dict(axis=0, coords=m.x, value=p0[0])
        sl_xy = dict(axis=2, coords=m.z, value=p0[2])
        for ax_s, ax_m, sl, (c1, c2), (n1, n2), (i1, i2) in (
            (self.ax_s_yz, self.ax_m_yz, sl_yz, (m.y, m.z), ("y", "z"), (1, 2)),
            (self.ax_s_xy, self.ax_m_xy, sl_xy, (m.x, m.y), ("x", "y"), (0, 1)),
        ):
            D = slice_at(dU, **sl)
            L = slice_at(lam_min, **sl)
            F1, F2 = -slice_at(grads[i1], **sl), -slice_at(grads[i2], **sl)
            P1, P2 = np.meshgrid(c1 * MM, c2 * MM, indexing="ij")
            self._surface(ax_s, P1, P2, D, p0[[i1, i2]] * MM, n1, n2, sl)
            self._map(ax_m, c1 * MM, c2 * MM, P1, P2, D, L, F1, F2, eq, i1, i2, n1, n2)

        self._axial(eqs, Uref)
        self._horizontal(eq, p0, Uref)
        self._info(eq)
        self.fig.canvas.draw_idle()

    def _surface(self, ax, P1, P2, D, peq, n1, n2, sl):
        elev, azim = ax.elev, ax.azim
        ax.cla()
        ax.view_init(elev=elev, azim=azim)
        vmax = self.vmax
        Dc = np.where(D > vmax, np.nan, np.maximum(D, -0.5 * vmax)) * UJ    # cut what goes off-scale
        ax.plot_surface(P1, P2, Dc, cmap=self.CMAP, norm=self.norm, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, alpha=0.95)
        floor = -0.5 * vmax * UJ
        ax.contour(P1, P2, np.clip(D, None, vmax) * UJ, levels=np.linspace(0, vmax, 9)[1:] * UJ,
                   cmap=self.CMAP, norm=self.norm, offset=floor, linewidths=0.8)
        ax.scatter([peq[0]], [peq[1]], [0], color="red", s=40, depthshade=False, zorder=10)
        ax.set_zlim(floor, vmax * UJ)
        ax.set_xlabel(f"{n1} (mm)")
        ax.set_ylabel(f"{n2} (mm)")
        ax.set_zlabel("ΔU (µJ)")
        cut = "xyz"[sl["axis"]]
        ax.set_title(f"Potential in the {n1}-{n2} plane  ({cut} = {sl['value'] * MM:.2f} mm)", fontsize=11)

    def _map(self, ax, c1, c2, P1, P2, D, L, F1, F2, eq, i1, i2, n1, n2):
        ax.cla()
        vmax = self.vmax
        ax.contourf(P1, P2, np.clip(D, 0, vmax) * UJ, levels=np.linspace(0, vmax, 25) * UJ,
                    cmap=self.CMAP, norm=self.norm, extend="both")
        # region where U is locally convex (positive-definite Hessian)
        if (L > 0).any() and (L < 0).any():
            ax.contour(P1, P2, L, levels=[0], colors="cyan", linewidths=1.2, linestyles="--")
        Fm = np.hypot(F1, F2)
        lw = 0.3 + 1.5 * np.clip(Fm / (np.percentile(Fm, 90) + 1e-30), 0, 1)
        ax.streamplot(c1, c2, F1.T, F2.T, color=(1, 1, 1, 0.75), linewidth=lw.T, density=1.0,
                      arrowsize=0.8)
        if eq is not None:
            c = eq["p"][[i1, i2]] * MM
            ax.add_patch(Circle(c, rad_1 * MM, fill=False, ec="red", lw=1.2))
            ax.plot(*c, marker="*", ms=16, color="red", mec="k")
        ax.set_xlim(c1[0], c1[-1])
        ax.set_ylim(c2[0], c2[-1])
        ax.set_xlabel(f"{n1} (mm)")
        ax.set_ylabel(f"{n2} (mm)")
        ax.set_title(f"Stability map {n1}-{n2}", fontsize=11)

    @staticmethod
    def _twin_right(axF):
        axF.yaxis.tick_right()
        axF.yaxis.set_label_position("right")
        axF.tick_params(axis="y", colors="0.5")

    def _axial(self, eqs, Uref):
        ax, axF = self.ax_axis, self.ax_axis_F
        ax.cla()
        axF.cla()
        self._twin_right(axF)
        z = self.m.z_ax
        U = self.m.U_axis(self.I)
        F = -np.gradient(U, z)
        axF.plot(z * MM, F * UN, color="0.6", lw=1, ls="--")
        axF.axhline(0, color="0.8", lw=0.6)
        axF.set_ylabel("F_z (µN)", color="0.5")
        Fl = 4 * WEIGHT * UN
        axF.set_ylim(-Fl, Fl)
        ax.plot(z * MM, (U - Uref) * UJ, color="C0", lw=2, label="ΔU(z)")
        ax.plot([], [], color="0.6", lw=1, ls="--", label="F_z (right axis)")
        ax.legend(fontsize=8, loc="lower right")
        ax.axvspan(self.m.z[0] * MM, self.m.z[-1] * MM, color="0.5", alpha=0.07)
        for e in eqs:
            if abs(e["p"][0]) < 1e-6 and abs(e["p"][1]) < 1e-6:
                ax.plot(e["p"][2] * MM, (e["U"] - Uref) * UJ, "o", ms=9,
                        color="limegreen" if e["stable"] else "red", mec="k", zorder=5)
        vmax = self.vmax * UJ
        ax.set_ylim(-10 * vmax, 20 * vmax)
        ax.set_xlabel("z (mm)   [x = y = 0;  shaded = 3D box]")
        ax.set_ylabel("ΔU (µJ)", color="C0")
        ax.set_title("Axial profile  (green = stable, red = unstable)", fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_zorder(axF.get_zorder() + 1)
        ax.patch.set_visible(False)

    def _horizontal(self, eq, p0, Uref):
        ax, axF = self.ax_hor, self.ax_hor_F
        ax.cla()
        axF.cla()
        self._twin_right(axF)
        h = self.hor
        s = h["s"] * MM
        axF.plot(s, h["Fx"] * UN, color="0.6", lw=1, ls="--")
        axF.axhline(0, color="0.8", lw=0.6)
        axF.set_ylabel("F_x (µN)", color="0.5")
        inside = np.abs(h["s"]) <= self.m.x[-1]
        Fl = 1.5 * np.nanmax(np.abs(h["Fx"][inside])) * UN
        if self.locked is not None and self.locked["Fx"] is not None:
            Fl = self.locked["Fx"]
        self.Fx_lim = Fl
        if np.isfinite(Fl) and Fl > 0:
            axF.set_ylim(-Fl, Fl)
        ax.plot(s, (h["Ux"] - Uref) * UJ, color="C0", lw=2, label="along x  (y = y_eq)")
        ax.plot(s, (h["Uy"] - Uref) * UJ, color="C1", lw=1.5, ls="-.", label="along y  (x = x_eq)")
        ax.plot([], [], color="0.6", lw=1, ls="--", label="F_x along x (right axis)")
        ax.axvspan(self.m.x[0] * MM, self.m.x[-1] * MM, color="0.5", alpha=0.07)
        if eq is not None:
            ax.plot(eq["p"][0] * MM, 0, "o", ms=9, color="limegreen", mec="k", zorder=5)
        vmax = self.vmax * UJ
        ax.set_ylim(-0.6 * vmax, 1.4 * vmax)
        ax.set_xlabel("x or y (mm)   [shaded = 3D box]")
        ax.set_ylabel("ΔU (µJ)", color="C0")
        ax.set_title(f"Horizontal profile at z = z_eq = {p0[2] * MM:.2f} mm", fontsize=11)
        ax.legend(fontsize=8, loc="lower center")
        ax.grid(alpha=0.3)
        ax.set_zorder(axF.get_zorder() + 1)
        ax.patch.set_visible(False)

    def _info(self, eq):
        ax = self.ax_info
        ax.cla()
        ax.axis("off")
        txt, ok = describe(eq)
        head = f"m = {m_inertial * 1e6:.2f} mg    weight = {WEIGHT * UN:.1f} µN\n" \
               f"I = [" + ", ".join(f"{i:.2f}" for i in self.I) + "] A\n\n"
        ax.text(0.0, 0.98, head + txt, va="top", ha="left", family="monospace", fontsize=10,
                transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.6", fc="#e8f6e8" if ok else "#fbe3e3",
                          ec="seagreen" if ok else "firebrick", lw=1.5))
        ax.text(0.0, 0.0,
                "Maps:  colour = ΔU   ·   white lines = force (width ∝ |F|)\n"
                "★ equilibrium (circle = sphere to scale)\n"
                "dashed cyan = edge of the locally convex region (Hessian > 0)",
                va="bottom", ha="left", fontsize=8.5, color="0.3", transform=ax.transAxes)


# =============================================================================
# 7. MAIN
# =============================================================================
if __name__ == "__main__":
    model = Trap()
    print_report(model, model.I0)
    explorer = Explorer(model)                # keep the reference alive for the sliders
    if SAVE_FIGS:
        explorer.fig.savefig("levitation_explorer_v2.png", dpi=150)
    plt.show()
