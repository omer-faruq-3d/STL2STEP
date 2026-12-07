"""Analytic surface primitives: distance / projection / fitting (numpy only)."""
import math
import numpy as np

TWO_PI = 2.0 * math.pi


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def perp_basis(a):
    """Right-handed (e1, e2) perpendicular to a. e1 is the same for a and -a, so coaxial surfaces and the
    circles between them agree on where angle zero (the seam) is."""
    a = unit(a)
    k = int(np.argmax(np.abs(a)))       # the dominant component decides the sign (robust to round-off)
    ac = -a if a[k] < 0 else a
    x = np.array([1.0, 0, 0]) if abs(ac[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(ac, x))
    e2 = np.cross(a, e1)
    return e1, e2


def _safe_div(v, n):
    n = np.where(n > 1e-300, n, 1.0)
    return v / n[:, None]


class Prim:
    kind = "?"
    order = 9

    def project(self, P):
        return P - self.dist(P)[:, None] * self.normal(P)


class Plane(Prim):
    kind = "plane"
    order = 0

    def __init__(self, p, n):
        self.p = np.asarray(p, float)
        self.n = unit(n)

    def dist(self, P):
        return (P - self.p) @ self.n

    def normal(self, P):
        return np.tile(self.n, (len(P), 1))

    def describe(self):
        return "duzlem"


class _Axial(Prim):
    """Shared helpers for surfaces of revolution about (p, a)."""

    def _frame(self):
        if getattr(self, "_e", None) is None:
            self._e = perp_basis(self.a)
        return self._e

    def _cyl(self, P):
        v = P - self.p
        h = v @ self.a
        rad = v - h[:, None] * self.a
        rho = np.linalg.norm(rad, axis=1)
        return h, rad, rho

    def angle(self, P):
        e1, e2 = self._frame()
        v = P - self.p
        return np.arctan2(v @ e2, v @ e1)

    def xdir(self, u0):
        e1, e2 = self._frame()
        return math.cos(u0) * e1 + math.sin(u0) * e2


class Cylinder(_Axial):
    kind = "cylinder"
    order = 1

    def __init__(self, p, a, r):
        self.p, self.a, self.r = np.asarray(p, float), unit(a), float(r)
        self._e = None

    def dist(self, P):
        _, _, rho = self._cyl(P)
        return rho - self.r

    def normal(self, P):
        _, rad, rho = self._cyl(P)
        return _safe_div(rad, rho)

    def describe(self):
        return "silindir R%.4g" % self.r


class Cone(_Axial):
    """Cone with apex p, axis a (pointing into the used nappe) and half angle alpha."""
    kind = "cone"
    order = 2

    def __init__(self, apex, a, alpha):
        self.p, self.a, self.alpha = np.asarray(apex, float), unit(a), float(alpha)
        self._e = None

    def dist(self, P):
        h, _, rho = self._cyl(P)
        return rho * math.cos(self.alpha) - h * math.sin(self.alpha)

    def normal(self, P):
        _, rad, rho = self._cyl(P)
        return math.cos(self.alpha) * _safe_div(rad, rho) - math.sin(self.alpha) * self.a

    def describe(self):
        return "koni %.4g deg" % math.degrees(self.alpha)


class Sphere(_Axial):
    kind = "sphere"
    order = 3

    def __init__(self, c, r, a=(0, 0, 1)):
        self.p, self.r, self.a = np.asarray(c, float), float(r), unit(a)
        self._e = None

    def set_axis(self, a):
        self.a = unit(a)
        self._e = None

    def dist(self, P):
        return np.linalg.norm(P - self.p, axis=1) - self.r

    def normal(self, P):
        v = P - self.p
        return _safe_div(v, np.linalg.norm(v, axis=1))

    def describe(self):
        return "kure R%.4g" % self.r


class Torus(_Axial):
    kind = "torus"
    order = 4

    def __init__(self, c, a, R, r):
        self.p, self.a, self.R, self.r = np.asarray(c, float), unit(a), float(R), float(r)
        self._e = None

    def _q(self, P):
        h, rad, rho = self._cyl(P)
        q0 = rho - self.R
        dq = np.sqrt(q0 * q0 + h * h)
        return h, rad, rho, q0, dq

    def dist(self, P):
        return self._q(P)[4] - self.r

    def normal(self, P):
        h, rad, rho, q0, dq = self._q(P)
        dq = np.where(dq > 1e-300, dq, 1.0)
        return (q0 / dq)[:, None] * _safe_div(rad, rho) + (h / dq)[:, None] * self.a

    def minor_angle(self, P):
        h, _, _, q0, _ = self._q(P)
        return np.arctan2(h, q0)

    def describe(self):
        return "torus R%.4g r%.4g" % (self.R, self.r)


# ----------------------------------------------------------------------------- small numeric tools
def circle2d(q):
    """Algebraic circle fit of 2D points. Returns (centre, radius) or None."""
    m = q.mean(0)
    z = q - m
    A = np.c_[2 * z, np.ones(len(z))]
    b = (z * z).sum(1)
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    if r2 <= 0:
        return None
    return m + sol[:2], math.sqrt(r2)


def lm(fun, x0, iters=25, batch=None):
    """Tiny Levenberg-Marquardt with a forward-difference Jacobian.
    batch(X) -> residuals for several parameter rows at once; with it the whole Jacobian costs one call
    instead of one call per parameter (the fits are small, so the call overhead is what takes the time)."""
    x = np.asarray(x0, float).copy()
    r = fun(x)
    cost = float(r @ r)
    lam = 1e-3
    n = len(x)
    idx = np.arange(n)
    for _ in range(iters):
        if batch is not None:
            h = 1e-7 * np.maximum(1.0, np.abs(x))
            X = np.repeat(x[None, :], n, axis=0)
            X[idx, idx] += h
            J = ((batch(X) - r[None, :]) / h[:, None]).T
        else:
            J = np.empty((len(r), n))
            for k in range(n):
                h = 1e-7 * max(1.0, abs(x[k]))
                xp = x.copy(); xp[k] += h
                J[:, k] = (fun(xp) - r) / h
        A = J.T @ J
        g = J.T @ r
        d = A[idx, idx] + 1e-12
        improved = False
        for _ in range(10):
            M = A.copy()
            M[idx, idx] += lam * d
            try:
                dx = np.linalg.solve(M, -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            xn = x + dx
            rn = fun(xn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                small = math.sqrt(float(dx @ dx)) < 1e-10 * (1 + math.sqrt(float(x @ x))) or cost - cn < 1e-10 * cost + 1e-30
                x, r, cost = xn, rn, cn
                lam = max(lam / 5, 1e-15)
                improved = True
                break
            lam *= 5
        if not improved or small:
            break
    return x


def _axial(Q, X):
    """For parameter rows X = (point, axis direction, ...): height along and distance from each row's axis."""
    a = X[:, 3:6]
    n = np.sqrt(np.einsum("ij,ij->i", a, a))
    a = a / np.where(n > 0, n, 1.0)[:, None]
    v = Q[None, :, :] - X[:, None, :3]
    h = np.einsum("kmj,kj->km", v, a)
    w = v - h[:, :, None] * a[:, None, :]
    return h, np.sqrt(np.einsum("kmj,kmj->km", w, w))

def _sub(P, cap=500):
    if len(P) <= cap:
        return P
    return P[:: int(math.ceil(len(P) / cap))]


# ----------------------------------------------------------------------------- hypotheses from a few facets
def fit_plane(P):
    c = P.mean(0)
    _, s, vt = np.linalg.svd(P - c, full_matrices=False)
    return Plane(c, vt[-1])


def hyp_cylinder(C, N, W, P):
    M = (N * W[:, None]).T @ N
    ev, evec = np.linalg.eigh(M)
    if ev[2] <= 0 or ev[1] < 1e-9 * ev[2]:
        return None
    a = evec[:, 0]
    e1, e2 = perp_basis(a)
    fit = circle2d(np.c_[P @ e1, P @ e2])
    if fit is None:
        return None
    c2, r = fit
    p = c2[0] * e1 + c2[1] * e2 + (P.mean(0) @ a) * a
    return Cylinder(p, a, r)


def hyp_sphere(C, N, W, P):
    m = P.mean(0)
    z = P - m
    A = np.c_[2 * z, np.ones(len(z))]
    b = (z * z).sum(1)
    try:
        sol, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 4 or sv[-1] < 1e-9 * sv[0]:
        return None
    r2 = sol[3] + sol[:3] @ sol[:3]
    if r2 <= 0:
        return None
    return Sphere(m + sol[:3], math.sqrt(r2))


def hyp_cone(C, N, W, P):
    sw = np.sqrt(W / W.sum())
    nm = (N * (W / W.sum())[:, None]).sum(0)
    _, s, vt = np.linalg.svd((N - nm) * sw[:, None], full_matrices=False)
    if s[0] <= 0 or s[1] < 1e-5 * s[0]:
        return None
    a = vt[-1]
    sval = float(((N @ a) * W).sum() / W.sum())
    if abs(sval) < 2e-4 or abs(sval) > 0.99999:
        return None
    A = N * sw[:, None]
    b = np.einsum("ij,ij->i", N, C) * sw
    try:
        apex, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3 or sv[-1] < 1e-7 * sv[0]:
        return None
    if ((C - apex) @ a).mean() < 0:
        a = -a
    return Cone(apex, a, math.asin(abs(sval)))


def hyp_torus(C, N, W, P):
    """Axis from the line complex of the facet normals (every normal of a surface of revolution meets the
    axis). On a thin tube several motions are nearly equivalent, so each eigen-direction is refined on the
    vertices and the best one is returned."""
    c0 = C.mean(0)
    Cc = C - c0
    w = W / W.sum()
    m = np.cross(Cc, N)
    A = (m * w[:, None]).T @ m
    B = (m * w[:, None]).T @ N
    Cm = (N * w[:, None]).T @ N
    try:
        if np.linalg.cond(Cm) > 1e10:
            return None
        Ci = np.linalg.inv(Cm)
    except np.linalg.LinAlgError:
        return None
    S = A - B @ Ci @ B.T
    ev, evec = np.linalg.eigh(0.5 * (S + S.T))
    best = None
    for k in range(3):
        a = evec[:, k]
        abar = -Ci @ B.T @ a
        p0 = np.cross(a, abar) + c0
        v = P - p0
        h = v @ a
        rho = np.linalg.norm(v - h[:, None] * a, axis=1)
        fit = circle2d(np.c_[rho, h])
        if fit is None:
            continue
        (R, h0), r = fit
        R = abs(R)
        if R < 0.05 * r or r <= 0:
            continue
        t = refit(Torus(p0 + h0 * a, a, R, r), P)
        if t is None or t.R <= 1.02 * t.r or t.r <= 0:
            continue
        dev = float(np.abs(t.dist(P)).max())
        if best is None or dev < best[0]:
            best = (dev, t)
    return None if best is None else best[1]

HYP = {"cylinder": hyp_cylinder, "cone": hyp_cone, "sphere": hyp_sphere, "torus": hyp_torus}


# ----------------------------------------------------------------------------- least-squares refits on region vertices
def refit(prim, P):
    P = _sub(P)
    c0 = P.mean(0)
    Q = P - c0
    try:
        if prim.kind == "plane":
            return fit_plane(P)
        if prim.kind == "cylinder":
            def fb(X):
                return _axial(Q, X)[1] - X[:, 6:7]
            x = lm(lambda x: fb(x[None, :])[0], np.r_[prim.p - c0, prim.a, prim.r], batch=fb)
            a = unit(x[3:6]); p = x[:3] - (x[:3] @ a) * a
            return Cylinder(p + c0, a, abs(x[6]))
        if prim.kind == "cone":
            def fb(X):
                h, rho = _axial(Q, X)
                return rho * np.cos(X[:, 6:7]) - h * np.sin(X[:, 6:7])
            x = lm(lambda x: fb(x[None, :])[0], np.r_[prim.p - c0, prim.a, prim.alpha], batch=fb)
            a = unit(x[3:6]); al = x[6]
            if al < 0:
                al = -al
            if ((Q - x[:3]) @ a).mean() < 0:
                a = -a
            return Cone(x[:3] + c0, a, al)
        if prim.kind == "sphere":
            def fb(X):
                v = Q[None, :, :] - X[:, None, :3]
                return np.sqrt(np.einsum("kmj,kmj->km", v, v)) - X[:, 3:4]
            x = lm(lambda x: fb(x[None, :])[0], np.r_[prim.p - c0, prim.r], batch=fb)
            return Sphere(x[:3] + c0, abs(x[3]), prim.a)
        if prim.kind == "torus":
            def fb(X):
                h, rho = _axial(Q, X)
                return np.sqrt((rho - X[:, 6:7]) ** 2 + h * h) - X[:, 7:8]
            x = lm(lambda x: fb(x[None, :])[0], np.r_[prim.p - c0, prim.a, prim.R, prim.r], batch=fb)
            return Torus(x[:3] + c0, unit(x[3:6]), abs(x[6]), abs(x[7]))
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return None
    return None


def sane(prim, diag):
    """Reject numerically meaningless primitives."""
    big = 1e3 * diag
    if prim.kind == "cylinder":
        return 0 < prim.r < big
    if prim.kind == "cone":
        # a cone flatter than this is a plane in disguise, and one this steep is a cylinder
        return math.radians(1.0) < prim.alpha < math.radians(75.0)
    if prim.kind == "sphere":
        return 0 < prim.r < big
    if prim.kind == "torus":
        return prim.r > 0 and prim.R > 1.02 * prim.r and prim.R < big
    return True
