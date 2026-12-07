"""Build an OpenCascade B-rep (analytic faces, shared edges) from a segmented triangle mesh."""
import math
import os
import numpy as np

from OCP.gp import gp_Pnt, gp_Dir, gp_Ax3, gp_Ax2, gp_Circ, gp_Pnt2d, gp_Dir2d
from OCP.Geom2d import Geom2d_Line
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS_Edge
from OCP.Geom import (Geom_Plane, Geom_CylindricalSurface, Geom_ConicalSurface, Geom_SphericalSurface,
                      Geom_ToroidalSurface)
from OCP.GC import GC_MakeArcOfCircle
from OCP.Geom import Geom_BSplineCurve
try:
    from OCP.collections import Array1_gp_Pnt, Array1_double, Array1_int
except ImportError:
    from OCP.TColgp import TColgp_Array1OfPnt as Array1_gp_Pnt
    from OCP.TColStd import TColStd_Array1OfReal as Array1_double, TColStd_Array1OfInteger as Array1_int
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.Geom2dAPI import Geom2dAPI_Interpolate
try:  # OCP >= 7.9 exposes templated collections under OCP.collections
    from OCP.collections import (HArray1_gp_Pnt as TColgp_HArray1OfPnt, HArray1_gp_Pnt2d as TColgp_HArray1OfPnt2d,
                                 HArray1_double as TColStd_HArray1OfReal)
except ImportError:  # older OCP
    from OCP.TColgp import TColgp_HArray1OfPnt, TColgp_HArray1OfPnt2d
    from OCP.TColStd import TColStd_HArray1OfReal
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Wire, TopoDS_Shell, TopoDS_Solid, TopoDS_Compound
from OCP.TopAbs import TopAbs_REVERSED
from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Shape, ShapeFix_ShapeTolerance

from . import prims as pr
from .mesh import components
from .segment import Region

TWO_PI = 2 * math.pi
NB = 720


def P(p):
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def D(d):
    return gp_Dir(float(d[0]), float(d[1]), float(d[2]))


# ----------------------------------------------------------------------------- periodic coverage
def _gap(ang):
    """ang: (n, 3) angles of triangle corners. Returns (centre, width) of the widest uncovered arc, or None."""
    c = np.arctan2(np.sin(ang).sum(1), np.cos(ang).sum(1))
    d = (ang - c[:, None] + math.pi) % TWO_PI - math.pi
    lo = c + d.min(1)
    hi = c + d.max(1)
    lb = np.floor((lo % TWO_PI) / TWO_PI * NB).astype(np.int64) % NB
    span = np.minimum(np.ceil((hi - lo) / TWO_PI * NB).astype(np.int64) + 1, NB)
    arr = np.zeros(2 * NB + 1)
    np.add.at(arr, lb, 1)
    np.add.at(arr, lb + span, -1)
    cov = np.cumsum(arr)[:2 * NB] > 0
    cov = cov[:NB] | cov[NB:]
    if cov.all():
        return None
    if not cov.any():
        return 0.0, TWO_PI
    free = ~cov
    k0 = int(np.argmax(cov))                       # start scanning right after a covered bin
    f = np.roll(free, -k0)
    best_len, best_start, run, start = 0, 0, 0, 0
    for i, v in enumerate(f):
        if v:
            if run == 0:
                start = i
            run += 1
            if run > best_len:
                best_len, best_start = run, start
        else:
            run = 0
    centre = ((best_start + best_len / 2.0 + k0) % NB) / NB * TWO_PI
    return centre, best_len / NB * TWO_PI


def _split_by(mesh, reg, fid, values_fn, parts):
    """Split a region into `parts` angular sectors (by tight-facet centroid so strips stay whole)."""
    t = reg.tris
    f = fid[t]
    uf, inv = np.unique(f, return_inverse=True)
    w = mesh.area[t]
    cen = np.zeros((len(uf), 3))
    np.add.at(cen, inv, mesh.C[t] * np.maximum(w, 1e-300)[:, None])
    ws = np.bincount(inv, weights=np.maximum(w, 1e-300), minlength=len(uf))
    cen /= ws[:, None]
    val = values_fn(cen) % TWO_PI
    sec = np.minimum((val / (TWO_PI / parts)).astype(np.int64), parts - 1)[inv]
    out = []
    for k in range(parts):
        tk = t[sec == k]
        if len(tk):
            out.append(Region(reg.prim, tk, reg.sign, reg.dev))
    return out


_SPHERE_AXES = [pr.unit(v) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1],
                                      [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1])]


def _sphere_axis(mesh, reg):
    Pv = mesh.V[np.unique(mesh.F[reg.tris])]
    best = None
    for a in _SPHERE_AXES:
        s = pr.Sphere(reg.prim.p, reg.prim.r, a)
        lat = np.abs((Pv - s.p) @ s.a) / s.r
        if lat.max() > math.cos(math.radians(8.0)):
            continue
        g = _gap(s.angle(mesh.V[mesh.F[reg.tris]].reshape(-1, 3)).reshape(-1, 3))
        if g is None or g[1] < math.radians(5.0):
            continue
        if best is None or g[1] > best[0]:
            best = (g[1], s, g[0])
    return best


def prepare(mesh, regions, fid):
    """Give every curved region a parametrisation without seams or poles inside it (splitting it if needed).
    Returns the new region list; regions that cannot be parametrised come back as None-prim (to demote)."""
    out = []
    todo = list(regions)
    guard = 0
    while todo:
        reg = todo.pop()
        guard += 1
        k = reg.prim.kind
        if k == "plane":
            out.append(reg)
            continue
        if reg.band:
            # a full turn bounded by coaxial circles: built later as one face with a seam, no splitting
            reg.ucut = 0.0
            if k == "torus":
                gv = _gap(reg.prim.minor_angle(mesh.V[mesh.F[reg.tris]].reshape(-1, 3)).reshape(-1, 3))
                if gv is None:
                    reg.band = False
                else:
                    reg.vcut = gv[0]
            if reg.band:
                out.append(reg)
                continue
        tv = mesh.V[mesh.F[reg.tris]].reshape(-1, 3)
        if k == "sphere":
            got = _sphere_axis(mesh, reg)
            if got is None:
                if reg.cube or guard > 100000:
                    reg.prim = None
                    out.append(reg)
                    continue
                # split by dominant direction of the outward normal (6 patches)
                n = mesh.C[reg.tris] - reg.prim.p
                lab = np.argmax(np.abs(n), axis=1) * 2 + (np.take_along_axis(n, np.argmax(np.abs(n), axis=1)[:, None], 1)[:, 0] < 0)
                for q in range(6):
                    tq = reg.tris[lab == q]
                    if len(tq):
                        todo.append(Region(reg.prim, tq, reg.sign, reg.dev, cube=True))
                continue
            _, s, centre = got
            reg.prim = s
            reg.ucut = centre
            out.append(reg)
            continue
        g = _gap(reg.prim.angle(tv).reshape(-1, 3))
        if g is None or g[1] < math.radians(1.0):
            parts = _split_by(mesh, reg, fid, reg.prim.angle, 2)
            if len(parts) < 2:
                reg.prim = None
                out.append(reg)
            else:
                todo.extend(parts)
            continue
        reg.ucut = g[0]
        if k == "torus":
            gv = _gap(reg.prim.minor_angle(tv).reshape(-1, 3))
            if gv is None or gv[1] < math.radians(1.0):
                parts = _split_by(mesh, reg, fid, reg.prim.minor_angle, 2)
                if len(parts) < 2:
                    reg.prim = None
                    out.append(reg)
                else:
                    todo.extend(parts)
                continue
            reg.vcut = gv[0]
        if k == "cone":
            h = (tv - reg.prim.p) @ reg.prim.a
            if h.min() < 1e-6 * max(mesh.diag, 1e-9):
                reg.prim = None         # apex inside the region: keep it faceted
        out.append(reg)
    return out



class Param:
    """Parametrisation of one region's surface, matching the OpenCascade surface built for it."""

    def __init__(self, mesh, reg):
        self.prim = prim = reg.prim
        self.kind = k = prim.kind
        self.ucut = reg.ucut
        self.vcut = reg.vcut
        if k == "plane":
            self.geom = Geom_Plane(gp_Ax3(P(prim.p), D(prim.n)))
            return
        x = prim.xdir(self.ucut)
        ax = gp_Ax3(P(prim.p), D(prim.a), D(x))
        if k == "cylinder":
            self.geom = Geom_CylindricalSurface(ax, prim.r)
        elif k == "sphere":
            self.geom = Geom_SphericalSurface(ax, prim.r)
        elif k == "torus":
            self.geom = Geom_ToroidalSurface(ax, prim.R, prim.r)
        elif k == "cone":
            h = (mesh.V[np.unique(mesh.F[reg.tris])] - prim.p) @ prim.a
            self.h0 = float(0.5 * (h.min() + h.max()))
            loc = prim.p + self.h0 * prim.a
            self.geom = Geom_ConicalSurface(gp_Ax3(P(loc), D(prim.a), D(x)), prim.alpha, self.h0 * math.tan(prim.alpha))

    def uv(self, Q):
        prim, k = self.prim, self.kind
        u = (prim.angle(Q) - self.ucut) % TWO_PI
        h = (Q - prim.p) @ prim.a
        if k == "cylinder":
            v = h
        elif k == "cone":
            v = (h - self.h0) / math.cos(prim.alpha)
        elif k == "sphere":
            v = np.arcsin(np.clip(h / prim.r, -1, 1))
        else:
            v = self.vcut + (prim.minor_angle(Q) - self.vcut) % TWO_PI
        return np.c_[u, v]


# ----------------------------------------------------------------------------- topology from the labelled mesh
class Chain:
    __slots__ = ("verts", "left", "right", "closed", "edges", "circle", "Q")


def _topology(mesh, rid, pinch=None):
    F, tw = mesh.F, mesh.twin
    nV, nH = len(mesh.V), 3 * len(F)
    hs = np.arange(nH)
    rL = rid[hs // 3]
    rR = np.where(tw >= 0, rid[np.maximum(tw, 0) // 3], -1)
    bnd = rL != rR
    canon = np.nonzero(bnd & ((tw < 0) | (hs < tw)))[0]
    a, b = mesh.he_a[canon], mesh.he_b[canon]
    deg = np.bincount(np.r_[a, b], minlength=nV)
    inc = {}
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        inc.setdefault(x, []).append(i)
        inc.setdefault(y, []).append(i)
    used = np.zeros(len(canon), bool)
    chains = []

    def walk(v0, e0):
        verts = [v0]
        e, v = e0, v0
        while True:
            used[e] = True
            v = int(b[e]) if int(a[e]) == v else int(a[e])
            verts.append(v)
            if deg[v] != 2 or v == v0:
                break
            nxt = [x for x in inc[v] if not used[x]]
            if not nxt:
                break
            e = nxt[0]
        return verts

    def make(verts, e0):
        c = Chain()
        c.verts = verts
        fwd = int(a[e0]) == verts[0]
        h = canon[e0]
        c.left = int(rL[h]) if fwd else int(rR[h])
        c.right = int(rR[h]) if fwd else int(rL[h])
        c.closed = verts[0] == verts[-1]
        c.edges = None
        c.circle = None
        c.Q = None
        chains.append(c)

    for v in np.nonzero((deg > 0) & (deg != 2))[0].tolist():
        for e in inc[v]:
            if not used[e]:
                make(walk(v, e), e)
    for e in range(len(canon)):
        if not used[e]:
            make(walk(int(a[e]), e), e)
    # directed edge -> (chain, direction)
    emap = {}
    for ci, c in enumerate(chains):
        vs = c.verts
        for i in range(len(vs) - 1):
            emap[vs[i] * nV + vs[i + 1]] = (ci, 1)
            emap[vs[i + 1] * nV + vs[i]] = (ci, -1)
    # loops per region by walking boundary half-edges
    loops = {}
    bh = np.nonzero(bnd)[0]
    seen = np.zeros(nH, bool)
    nxt_he = lambda h: 3 * (h // 3) + (h % 3 + 1) % 3
    for h0 in bh.tolist():
        if seen[h0]:
            continue
        r = int(rL[h0])
        seq = []
        h = h0
        guard = 0
        while True:
            seen[h] = True
            seq.append(emap[int(mesh.he_a[h]) * nV + int(mesh.he_b[h])])
            h2 = nxt_he(h)
            while not bnd[h2]:
                h2 = nxt_he(int(tw[h2]))
                guard += 1
                if guard > 10 * nH:
                    raise RuntimeError("sinir dongusu kapanmadi")
            h = h2
            if h == h0:
                break
        # collapse consecutive identical chain references
        k0 = 0
        for i in range(len(seq)):
            if seq[i] != seq[i - 1]:
                k0 = i
                break
        seq = seq[k0:] + seq[:k0]
        loop = [seq[0]]
        for s in seq[1:]:
            if s != loop[-1]:
                loop.append(s)
        # A boundary that passes through the same vertex twice (a hole touching the outer edge at a point,
        # or two lobes meeting at a point) is not a simple closed curve. Cut it there into simple loops.
        def start_of(el):
            c = chains[el[0]]
            return c.verts[0] if el[1] > 0 else c.verts[-1]
        path, pos = [], {}
        for el in loop:
            s = start_of(el)
            if s in pos:
                if pinch is not None:
                    pinch.append(int(s))
                j = pos[s]
                sub = path[j:]
                for e in sub:
                    pos.pop(start_of(e), None)
                path = path[:j]
                if sub:
                    loops.setdefault(r, []).append(sub)
            pos[s] = len(path)
            path.append(el)
        if path:
            loops.setdefault(r, []).append(path)
    return chains, loops


# ----------------------------------------------------------------------------- curves
def _refine(pts, primA, primB, k, tol=0.0):
    n = len(pts) - 1
    t = np.linspace(0, 1, k + 1)[:-1]
    Q = (pts[:-1, None, :] * (1 - t)[None, :, None] + pts[1:, None, :] * t[None, :, None]).reshape(-1, 3)
    Q = np.vstack([Q, pts[-1:]])
    Q0 = Q.copy()
    for _ in range(15):
        if primA is not None:
            Q[1:-1] = primA.project(Q[1:-1])
        if primB is not None and primB is not primA:
            Q[1:-1] = primB.project(Q[1:-1])
    # pulling points onto both surfaces only makes sense where the surfaces really cross near the mesh
    # edge; if a point runs away (nearly parallel or badly fitted surfaces) keep the mesh path instead
    seg = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).max()) if len(pts) > 1 else 0.0
    lim = max(4.0 * tol, 0.3 * seg)
    if not np.isfinite(Q).all() or float(np.linalg.norm(Q - Q0, axis=1).max()) > lim:
        return Q0
    return Q


def _seg_dist(Q, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    if L2 <= 0:
        return np.linalg.norm(Q - a, axis=1)
    t = np.clip((Q - a) @ ab / L2, 0, 1)
    return np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)


def _circle3d(Q):
    c = Q.mean(0)
    _, s, vt = np.linalg.svd(Q - c, full_matrices=False)
    n = vt[2]
    e1, e2 = vt[0], vt[1]
    q = np.c_[(Q - c) @ e1, (Q - c) @ e2]
    fit = pr.circle2d(q)
    if fit is None:
        return None
    c2, r = fit
    cen = c + c2[0] * e1 + c2[1] * e2
    res = np.sqrt((np.linalg.norm(q - c2, axis=1) - r) ** 2 + ((Q - c) @ n) ** 2).max()
    return cen, n, r, float(res)


def _same_prim(a, b):
    """True if two primitives are one and the same surface (the same object, or a sector's copy of it)."""
    if a is b:
        return True
    if a.kind != b.kind or a.describe() != b.describe():
        return False
    if not np.allclose(a.p, b.p, rtol=0, atol=1e-12):
        return False
    return a.kind == "sphere" or np.allclose(a.a, b.a, rtol=0, atol=1e-12)


def _harr(pts):
    arr = TColgp_HArray1OfPnt(1, len(pts))
    for i, p in enumerate(pts):
        arr.SetValue(i + 1, P(p))
    return arr


class Builder:
    def __init__(self, mesh, regions, rid, tol, log=None, sag=None):
        self.mesh, self.regions, self.rid, self.tol = mesh, regions, rid, float(tol)
        # an edge may sit this far from the surfaces it bounds; beyond it the faces are not trusted
        self.edge_cap = max(4.0 * float(tol), 1.5 * float(sag if sag else tol))
        self.overtol = set()
        self.log = log or (lambda *a: None)
        self.B = BRep_Builder()
        self.eps = max(0.02 * self.tol, 2e-6 * mesh.diag)
        self.stats = {"line": 0, "arc": 0, "circle": 0, "spline": 0}

    # ---- vertices
    def _vertex_points(self, chains):
        m = self.mesh
        around = {}
        for c in chains:
            for v in (c.verts[0], c.verts[-1]):
                s = around.setdefault(v, set())
                for r in (c.left, c.right):
                    if r >= 0:
                        s.add(r)
        # A corner is pulled to where the surfaces around it meet. Next to a needle facet (one or two thin
        # triangles left between other faces) that pull can be as large as the needle is wide, which flattens
        # it to nothing; there the corner may move only a fraction of the needle's width.
        thin = {}
        for reg in self.regions:
            if reg.prim is not None and reg.prim.kind == "plane" and len(reg.tris) <= 2:
                tv = m.V[m.F[reg.tris]]
                longest = np.linalg.norm(tv[:, [1, 2, 0]] - tv, axis=2).max(1)
                alt = 2.0 * m.area[reg.tris] / np.maximum(longest, 1e-300)
                for t, a_ in zip(reg.tris.tolist(), alt.tolist()):
                    for v in m.F[t].tolist():
                        if a_ < thin.get(v, np.inf):
                            thin[v] = a_
        pos = {}
        for v, rs in around.items():
            p0 = m.V[v].copy()
            ps = []
            seen = []
            for r in rs:
                pm = self.regions[r].prim
                if not any(pm is q for q in seen):
                    seen.append(pm)
            p = p0[None, :].copy()
            for _ in range(40):
                for pm in seen:
                    p = pm.project(p)
            p = p[0]
            ok = np.isfinite(p).all() and np.linalg.norm(p - p0) <= min(4 * self.tol, 0.25 * thin.get(v, np.inf))
            pos[v] = p if ok else p0
        return pos

    # ---- one chain -> list of (TopoDS_Edge) in walk order
    def _chain_edges(self, c, vpos, vtop):
        m = self.mesh
        A = self.regions[c.left].prim if c.left >= 0 else None
        Bp = self.regions[c.right].prim if c.right >= 0 else None
        pts = m.V[c.verts].copy()
        pts[0] = vpos[c.verts[0]]
        pts[-1] = vpos[c.verts[-1]]
        nseg = len(pts) - 1
        both_planes = (A is None or A.kind == "plane") and (Bp is None or Bp.kind == "plane")
        if both_planes and not c.closed:
            return self._polyline_or_line(c, pts, vtop)
        if A is not None and Bp is not None and A.kind != "plane" and not c.closed and _same_prim(A, Bp):
            es = self._iso_edge(c, pts, vtop)
            if es:
                return es
        k = max(1, int(math.ceil(12.0 / nseg)))
        if self._inscribed(A, Bp, pts):
            # a flat facet lying *in* a curved surface (an unrecognised or demoted piece of it) does not cut
            # that surface along its own edge; pulling the edge onto "both" would wrap it round the plane's
            # section of the surface. The mesh edge itself is the honest boundary there.
            t_ = np.linspace(0, 1, k + 1)[:-1]
            Q = (pts[:-1, None, :] * (1 - t_)[None, :, None] + pts[1:, None, :] * t_[None, :, None]).reshape(-1, 3)
            Q = np.vstack([Q, pts[-1:]])
        else:
            Q = _refine(pts, A, Bp, k, self.tol)
        if not c.closed:
            V1, V2 = vtop[c.verts[0]], vtop[c.verts[-1]]
            if np.linalg.norm(pts[-1] - pts[0]) > 1e-9 and _seg_dist(Q, pts[0], pts[-1]).max() <= self.eps:
                e = BRepBuilderAPI_MakeEdge(V1, V2)
                if e.IsDone():
                    self.stats["line"] += 1
                    return [e.Edge()]
            if len(Q) >= 4:
                fit = _circle3d(Q)
                if fit is not None and fit[3] <= self.eps and self._real_arc(Q, fit[2]):
                    try:
                        arc = GC_MakeArcOfCircle(P(Q[0]), P(Q[len(Q) // 2]), P(Q[-1]))
                        if arc.IsDone():
                            e = BRepBuilderAPI_MakeEdge(arc.Value(), V1, V2)
                            if e.IsDone():
                                self.stats["arc"] += 1
                                return [e.Edge()]
                    except Exception:
                        pass
            # Where two surfaces meet tangentially (a fillet running into a flat) the mesh boundary wanders
            # inside the band where both fit, so it is neither straight nor round. Any curve lying on both
            # surfaces within the tolerance is an equally valid boundary there, so prefer the clean one.
            # ... unless the clean curve would swallow a face: a small facet whose two-edge side is replaced
            # by the chord between its ends has no area left (see _swallows).
            prims = [p_ for p_ in (A, Bp) if p_ is not None]
            if prims and np.linalg.norm(pts[-1] - pts[0]) > 1e-9:
                S = pts[0] + np.linspace(0, 1, 17)[:, None] * (pts[-1] - pts[0])
                if (max(float(np.abs(p_.dist(S)).max()) for p_ in prims) <= self.tol
                        and not self._swallows(c, pts, _seg_dist(pts, pts[0], pts[-1]))):
                    e = BRepBuilderAPI_MakeEdge(V1, V2)
                    if e.IsDone():
                        self.stats["line"] += 1
                        return [e.Edge()]
            if prims and len(Q) >= 4:
                fit = _circle3d(Q)
                if fit is not None and self._real_arc(Q, fit[2]):
                    cen, nrm, rad, _ = fit
                    d0 = Q[len(Q) // 2] - cen
                    d0 = d0 - (d0 @ nrm) * nrm
                    if np.linalg.norm(d0) > 1e-12:
                        pm_ = cen + rad * d0 / np.linalg.norm(d0)
                        try:
                            arc = GC_MakeArcOfCircle(P(Q[0]), P(pm_), P(Q[-1]))
                            if arc.IsDone():
                                cv = arc.Value()
                                ts = np.linspace(cv.FirstParameter(), cv.LastParameter(), 17)
                                S = np.array([[q.X(), q.Y(), q.Z()] for q in (cv.Value(float(u)) for u in ts)])
                                dev_ = np.sqrt((np.linalg.norm((pts - cen) - ((pts - cen) @ nrm)[:, None] * nrm, axis=1) - rad) ** 2
                                               + ((pts - cen) @ nrm) ** 2)
                                if (max(float(np.abs(p_.dist(S)).max()) for p_ in prims) <= self.tol
                                        and not self._swallows(c, pts, dev_)):
                                    e = BRepBuilderAPI_MakeEdge(cv, V1, V2)
                                    if e.IsDone():
                                        self.stats["arc"] += 1
                                        return [e.Edge()]
                        except Exception:
                            pass
            # Two surfaces that all but coincide along the chain (one surface recognised as two, say) have no
            # real intersection: the mesh boundary between them is an arbitrary zig-zag, and a curve through
            # it loops over itself. If a smooth curve between the same ends lies on both surfaces and is
            # clearly shorter than the mesh path, it is the boundary.
            if len(prims) == 2 and len(pts) >= 4:
                path = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                chord = float(np.linalg.norm(pts[-1] - pts[0]))
                if chord > 1e-9 and path > 1.2 * chord:
                    S = _refine(np.array([pts[0], pts[-1]]), A, Bp, 16, self.tol)
                    smooth = float(np.linalg.norm(np.diff(S, axis=0), axis=1).sum())
                    if (path > 1.2 * smooth
                            and max(float(np.abs(p_.dist(S)).max()) for p_ in prims) <= self.tol
                            and max(float(np.abs(p_.dist(pts)).max()) for p_ in prims) <= self.tol):
                        dev_ = np.min(np.stack([_seg_dist(pts, S[i], S[i + 1]) for i in range(len(S) - 1)]), axis=0)
                        # (the smooth curve hands the strip between it and the mesh path to the other face;
                        # that must stay a small share of either of them)
                        swept_ = float((0.5 * (dev_[:-1] + dev_[1:]) * np.linalg.norm(np.diff(pts, axis=0), axis=1)).sum())
                        self._swallows(c, pts, dev_)
                        if swept_ <= 0.15 * min(self._rarea[r_] for r_ in (c.left, c.right)):
                            self.stats["smoothed"] = self.stats.get("smoothed", 0) + 1
                            return self._spline(S, V1, V2)
            return self._spline(Q, V1, V2)
        # closed chain
        fit = self._closed_circle(c, Q)
        if fit is not None:
            cen, n, r = fit
            x = pr.perp_basis(n)[0]          # start point (and vertex) where coaxial surfaces have their seam
            circ = gp_Circ(gp_Ax2(P(cen), D(n), D(x)), float(r))
            e = BRepBuilderAPI_MakeEdge(circ)
            if e.IsDone():
                self.stats["circle"] += 1
                c.circle = (cen, n, r)
                return [e.Edge()]
        # split a closed non-circular chain in two halves joined at a new vertex
        mid = len(Q) // 2
        V1 = vtop[c.verts[0]]
        Vm = BRepBuilderAPI_MakeVertex(P(Q[mid])).Vertex()
        return self._spline(Q[:mid + 1], V1, Vm) + self._spline(Q[mid:], Vm, V1)

    def _iso_edge(self, c, pts, vtop):
        """Boundary between two pieces of one and the same surface (a full turn cut into sectors). The mesh
        path between them is an arbitrary zig-zag along facet edges; any curve on the surface will do, so
        take the straight line in the surface's own (u, v) between the two ends: a ruling, a circle of
        the surface, or a gentle helix."""
        try:
            par = Param(self.mesh, self.regions[c.left])
            uv = par.uv(pts)
            u = uv[0, 0] + np.r_[0.0, np.cumsum((np.diff(uv[:, 0]) + math.pi) % TWO_PI - math.pi)]
            v = uv[:, 1].copy()
            if par.kind == "torus":
                v = uv[0, 1] + np.r_[0.0, np.cumsum((np.diff(uv[:, 1]) + math.pi) % TWO_PI - math.pi)]
            turn = abs(u[-1] - u[0]) + (abs(v[-1] - v[0]) if par.kind in ("torus", "sphere") else 0.0)
            n = int(min(49, max(9, 3 + math.ceil(turn / math.radians(8.0)))))
            t_ = np.linspace(0.0, 1.0, n)
            S = np.array([[q.X(), q.Y(), q.Z()] for q in (
                par.geom.Value(float(u[0] + s * (u[-1] - u[0])), float(v[0] + s * (v[-1] - v[0]))) for s in t_)])
            if not np.isfinite(S).all() or max(np.linalg.norm(S[0] - pts[0]), np.linalg.norm(S[-1] - pts[-1])) > 4 * self.tol:
                return None
            S[0], S[-1] = pts[0], pts[-1]
            dev = np.min(np.stack([_seg_dist(pts, S[i], S[i + 1]) for i in range(n - 1)]), axis=0)
            self._swallows(c, pts, dev)                       # (fills self._rarea)
            swept = float((0.5 * (dev[:-1] + dev[1:]) * np.linalg.norm(np.diff(pts, axis=0), axis=1)).sum())
            if swept > 0.15 * min(self._rarea[c.left], self._rarea[c.right]):
                return None
            V1, V2 = vtop[c.verts[0]], vtop[c.verts[-1]]
            if np.linalg.norm(S[-1] - S[0]) > 1e-9 and _seg_dist(S, S[0], S[-1]).max() <= self.eps:
                e = BRepBuilderAPI_MakeEdge(V1, V2)
                if e.IsDone():
                    self.stats["line"] += 1
                    return [e.Edge()]
            fit = _circle3d(S)
            if fit is not None and fit[3] <= self.eps and self._real_arc(S, fit[2]):
                arc = GC_MakeArcOfCircle(P(S[0]), P(S[n // 2]), P(S[-1]))
                if arc.IsDone():
                    e = BRepBuilderAPI_MakeEdge(arc.Value(), V1, V2)
                    if e.IsDone():
                        self.stats["arc"] += 1
                        return [e.Edge()]
            return self._spline(S, V1, V2)
        except Exception:
            return None

    def _swallows(self, c, pts, dev):
        """True if replacing the mesh path `pts` by a curve that lies `dev` away from its points would take
        a real share of the area of one of the two faces it separates."""
        if getattr(self, "_rarea", None) is None:
            self._rarea = np.array([float(self.mesh.area[r.tris].sum()) for r in self.regions])
        L = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        swept = float((0.5 * (dev[:-1] + dev[1:]) * L).sum())
        # (only a facet of a few triangles can vanish this way; on larger faces the clean curve is what makes
        # a wandering tangent boundary buildable at all)
        sides = [self._rarea[r] for r in (c.left, c.right) if r >= 0 and len(self.regions[r].tris) <= 4]
        return bool(sides) and swept > 0.2 * min(sides)

    @staticmethod
    def _inscribed(A, Bp, pts):
        """True if one side is a plane whose normal is nearly the other (curved) side's normal along the
        chain: the plane is then a facet of that surface (or tangent to it), not a face cutting through it."""
        if A is None or Bp is None or (A.kind == "plane") == (Bp.kind == "plane"):
            return False
        pl, cv = (A, Bp) if A.kind == "plane" else (Bp, A)
        return float(np.abs(cv.normal(pts) @ pl.n).min()) > math.cos(math.radians(25.0))

    @staticmethod
    def _real_arc(Q, radius):
        """An arc only if it visibly bends: a 'circle' of enormous radius through nearly straight points is a
        line with bad numerics (its angular range is a rounding error)."""
        length = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
        return radius > 0 and length / radius >= 0.02

    def _polyline_or_line(self, c, pts, vtop):
        V1, V2 = vtop[c.verts[0]], vtop[c.verts[-1]]
        # straighten only what is straight to rounding accuracy: the faces on both sides must keep exactly the
        # same border, or a thin face ends up with edges that cross each other
        if np.linalg.norm(pts[-1] - pts[0]) > 1e-9 and _seg_dist(pts, pts[0], pts[-1]).max() <= max(2e-6 * self.mesh.diag, 1e-7):
            e = BRepBuilderAPI_MakeEdge(V1, V2)
            if e.IsDone():
                self.stats["line"] += 1
                return [e.Edge()]
        # two flat faces can only share a jagged border where they are (nearly) coplanar neighbours; keep that
        # border exactly as the mesh has it rather than smoothing it into a curve that might cross itself
        return self._polyline(pts, V1, V2) or self._spline(pts, V1, V2)

    def _polyline(self, Q, V1, V2):
        keep = [0]
        for i in range(1, len(Q)):
            if np.linalg.norm(Q[i] - Q[keep[-1]]) > 1e-7:
                keep.append(i)
        Q = Q[keep]
        if len(Q) < 3:
            return None
        try:
            n = len(Q)
            poles = Array1_gp_Pnt(1, n)
            for i, p in enumerate(Q):
                poles.SetValue(i + 1, P(p))
            kn = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            knots = Array1_double(1, n)
            mults = Array1_int(1, n)
            for i in range(n):
                knots.SetValue(i + 1, float(kn[i]))
                mults.SetValue(i + 1, 2 if i in (0, n - 1) else 1)
            e = BRepBuilderAPI_MakeEdge(Geom_BSplineCurve(poles, knots, mults, 1), V1, V2)
            if e.IsDone():
                self.stats["polyline"] = self.stats.get("polyline", 0) + 1
                return [e.Edge()]
        except Exception:
            pass
        return None

    def _spline(self, Q, V1, V2):
        # Interpolating through unevenly spaced points makes a spline ring (and cross its neighbours), so
        # resample the path at even steps first; the points stay on the path, only their spacing changes.
        seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        total = float(seg.sum())
        if len(Q) > 4 and total > 0:
            n_s = int(min(max(8, len(Q) // 2), 40))
            s = np.r_[0.0, np.cumsum(seg)]
            t_ = np.linspace(0.0, total, n_s)
            R = np.stack([np.interp(t_, s, Q[:, k]) for k in range(3)], axis=1)
            R[0], R[-1] = Q[0], Q[-1]
            Q = R
        keep = [0]
        for i in range(1, len(Q)):
            if np.linalg.norm(Q[i] - Q[keep[-1]]) > 1e-7:
                keep.append(i)
        Q = Q[keep]
        if len(Q) >= 3:
            span = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).max())
            try:
                it = GeomAPI_Interpolate(_harr(Q), False, 1e-9)
                it.Perform()
                if it.IsDone():
                    cv = it.Curve()
                    # an interpolating spline can overshoot wildly between unevenly spaced points: accept it
                    # only if it stays near the polyline through the same points
                    ts = np.linspace(cv.FirstParameter(), cv.LastParameter(), 4 * len(Q))
                    S = np.array([[p.X(), p.Y(), p.Z()] for p in (cv.Value(float(u)) for u in ts)])
                    far = np.min(np.stack([_seg_dist(S, Q[i], Q[i + 1]) for i in range(len(Q) - 1)]), axis=0).max()
                    if far <= 0.35 * span + 2 * self.tol:
                        e = BRepBuilderAPI_MakeEdge(cv, V1, V2)
                        if e.IsDone():
                            self.stats["spline"] += 1
                            return [e.Edge()]
            except Exception:
                pass
            # safe fallback: the polyline itself as one degree-1 curve
            try:
                n = len(Q)
                poles = Array1_gp_Pnt(1, n)
                for i, p in enumerate(Q):
                    poles.SetValue(i + 1, P(p))
                kn = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
                knots = Array1_double(1, n)
                mults = Array1_int(1, n)
                for i in range(n):
                    knots.SetValue(i + 1, float(kn[i]))
                    mults.SetValue(i + 1, 2 if i in (0, n - 1) else 1)
                e = BRepBuilderAPI_MakeEdge(Geom_BSplineCurve(poles, knots, mults, 1), V1, V2)
                if e.IsDone():
                    self.stats["polyline"] = self.stats.get("polyline", 0) + 1
                    return [e.Edge()]
            except Exception:
                pass
        e = BRepBuilderAPI_MakeEdge(V1, V2)
        if e.IsDone():
            self.stats["line"] += 1
            return [e.Edge()]
        return []
    # ---- pcurve of an edge on a curved face
    def _pcurve(self, edge, face, par):
        ad = BRepAdaptor_Curve(edge)
        f, l = ad.FirstParameter(), ad.LastParameter()
        n = 25
        ts = np.linspace(f, l, n)
        Q = np.array([[p.X(), p.Y(), p.Z()] for p in (ad.Value(float(t)) for t in ts)])
        uv = par.uv(Q)
        # keep u continuous along the edge (it never crosses the seam, but round-off at the cut can flip it)
        du = np.diff(uv[:, 0])
        jump = np.abs(du) > math.pi
        if jump.any():
            uv[:, 0] = np.r_[uv[0, 0], uv[0, 0] + np.cumsum((du + math.pi) % TWO_PI - math.pi)]
        dv = np.diff(uv[:, 1])
        if par.kind == "torus" and (np.abs(dv) > math.pi).any():
            uv[:, 1] = np.r_[uv[0, 1], uv[0, 1] + np.cumsum((dv + math.pi) % TWO_PI - math.pi)]
        arr = TColgp_HArray1OfPnt2d(1, n)
        prm = TColStd_HArray1OfReal(1, n)
        for i in range(n):
            arr.SetValue(i + 1, gp_Pnt2d(float(uv[i, 0]), float(uv[i, 1])))
            prm.SetValue(i + 1, float(ts[i]))
        it = Geom2dAPI_Interpolate(arr, prm, False, 1e-10)
        it.Perform()
        if not it.IsDone():
            return False
        self.B.UpdateEdge(edge, it.Curve(), face, 1e-7)
        self.B.SameParameter(edge, False)
        return True

    # ---- honest tolerances: how far each edge really is from the two surfaces it bounds
    def _set_tolerances(self, c, vtop):
        prims = [self.regions[r].prim for r in (c.left, c.right) if r >= 0]
        worst = 0.0
        for e in c.edges:
            e = TopoDS.Edge(e)
            try:
                ad = BRepAdaptor_Curve(e)
                ts = np.linspace(ad.FirstParameter(), ad.LastParameter(), 9)
                Q = np.array([[p.X(), p.Y(), p.Z()] for p in (ad.Value(float(t)) for t in ts)])
            except Exception:
                continue
            d = max(float(np.abs(pm.dist(Q)).max()) for pm in prims) if prims else 0.0
            # (a face that took in a speck beyond the tolerance has a recorded deviation; its edges there
            # are that far off by design)
            cap = max(self.edge_cap, 1.5 * max((self.regions[r].dev for r in (c.left, c.right) if r >= 0), default=0.0))
            if d > cap:
                if os.environ.get("STL2STEP_DEBUG") == "2":
                    self.log("  kenar yuzeyden uzak: %.4f > %.4f | %s | sol %s (%d ucgen, sapma %.4f) sag %s (%d ucgen, sapma %.4f) | zincir %d nokta" % (
                        d, cap, BRepAdaptor_Curve(TopoDS.Edge(e)).GetType().name[8:],
                        *[x for r in (c.left, c.right) for x in ((self.regions[r].prim.kind, len(self.regions[r].tris), self.regions[r].dev) if r >= 0 else ("-", 0, 0.0))],
                        len(c.verts)))
                # never hide a real mismatch behind a huge tolerance: report the faces instead
                self.overtol.update(r for r in (c.left, c.right) if r >= 0)
                d = cap
            worst = max(worst, d)
            if d > 5e-8:
                self.B.UpdateEdge(e, 1.5 * d + 1e-7)
        if worst > 5e-8:
            for v in (c.verts[0], c.verts[-1]):
                if v in vtop:
                    self.B.UpdateVertex(vtop[v], 1.5 * worst + 1e-7)

    # ---- closed chains that are circles

    def _closed_circle(self, c, Q=None):
        """(centre, normal oriented along the walk, radius) if the closed chain is a circle, else None."""
        if Q is None:
            m = self.mesh
            A = self.regions[c.left].prim if c.left >= 0 else None
            Bp = self.regions[c.right].prim if c.right >= 0 else None
            pts = m.V[c.verts].copy()
            Q = _refine(pts, A, Bp, max(1, int(math.ceil(12.0 / (len(pts) - 1)))), self.tol)
        if len(Q) < 5:
            return None
        fit = _circle3d(Q[:-1])
        if fit is None or fit[3] > self.eps:
            return None
        cen, n, r, _ = fit
        s = np.cross(Q[:-1] - cen, np.roll(Q[:-1], -1, axis=0) - cen).sum(0)
        if s @ n < 0:
            n = -n
        return cen, n, r

    def _band_circles(self, r, loops, chains):
        """Circles bounding region r if it is a full turn between coaxial circles (or a spherical cap)."""
        reg = self.regions[r]
        prim = reg.prim
        k = prim.kind
        if k == "plane" or not loops or any(len(lp) != 1 for lp in loops):
            return None
        want = (1, 2) if k == "sphere" else (2,)
        if len(loops) not in want:
            return None
        lim = max(20 * self.eps, 1e-6 * self.mesh.diag)
        out = []
        axis = None
        for lp in loops:
            c = chains[lp[0][0]]
            if not c.closed:
                return None
            circ = c.circle if c.circle is not None else self._closed_circle(c)
            if circ is None:
                return None
            cen, n, rc = circ
            if k == "sphere":
                if axis is None:
                    axis = n
                if abs(abs(n @ axis) - 1) > 1e-6 or np.linalg.norm(np.cross(cen - prim.p, axis)) > lim:
                    return None
            else:
                if abs(abs(n @ prim.a) - 1) > 1e-6:
                    return None
                v = cen - prim.p
                if np.linalg.norm(v - (v @ prim.a) * prim.a) > lim:
                    return None
            out.append((c, cen, n, rc))
        return out, axis

    def pinch_regions(self):
        """Faces that meet at a corner where an outline touches itself."""
        if not getattr(self, "pinch", None):
            return set()
        mark = np.zeros(len(self.mesh.V), bool)
        mark[np.array(self.pinch, dtype=np.int64)] = True
        return set(int(r) for r in np.unique(self.rid[mark[self.mesh.F].any(1)]))

    def find_bands(self):
        chains, loops = _topology(self.mesh, self.rid)
        return [r for r in range(len(self.regions)) if self._band_circles(r, loops.get(r), chains) is not None]

    def _seam_pcurves(self, edge, par, F, flip=False):
        """Two pcurves (u = 2*pi and u = 0) for a seam edge whose v runs along the edge."""
        ad = BRepAdaptor_Curve(edge)
        f, l = ad.FirstParameter(), ad.LastParameter()
        n = 25
        ts = np.linspace(f, l, n)
        Q = np.array([[p.X(), p.Y(), p.Z()] for p in (ad.Value(float(t)) for t in ts)])
        v = par.uv(Q)[:, 1]
        if par.kind == "torus":
            v = np.r_[v[0], v[0] + np.cumsum((np.diff(v) + math.pi) % TWO_PI - math.pi)]
        curves = []
        for u in (TWO_PI, 0.0):
            arr = TColgp_HArray1OfPnt2d(1, n)
            prm = TColStd_HArray1OfReal(1, n)
            for i in range(n):
                arr.SetValue(i + 1, gp_Pnt2d(u, float(v[i])))
                prm.SetValue(i + 1, float(ts[i]))
            it = Geom2dAPI_Interpolate(arr, prm, False, 1e-10)
            it.Perform()
            if not it.IsDone():
                return False
            curves.append(it.Curve())
        self.B.UpdateEdge(edge, curves[0], curves[1], F, 1e-7)
        return True

    def _band_face(self, r, loops, chains):
        """One periodic face with a seam, the way CAD systems represent holes, shafts, rings and ball ends."""
        dbg = self.log if os.environ.get("STL2STEP_DEBUG") else (lambda *a: None)
        got = self._band_circles(r, loops, chains)
        if got is None:
            dbg("  bant %d: sinirlar es eksenli cember degil" % r)
            return None
        circles, axis = got
        reg = self.regions[r]
        if reg.prim.kind == "sphere":
            reg.prim = pr.Sphere(reg.prim.p, reg.prim.r, axis)
        prim = reg.prim
        k = prim.kind
        reg.ucut = 0.0
        par = Param(self.mesh, reg)
        e1 = prim.xdir(0.0)
        flip = reg.sign < 0
        B = self.B
        items = []          # (v, edge, plus_u, vertex, point)
        for c, cen, n, rc in circles:
            E = TopoDS.Edge(c.edges[0])
            p0 = cen + rc * pr.perp_basis(n)[0]
            v = float(par.uv(p0[None, :])[0, 1])
            items.append((v, E, bool(n @ prim.a > 0), TopExp.FirstVertex_s(E), p0))
        pole = None
        if len(items) == 1:      # spherical cap: the other end is a pole
            hv = (self.mesh.V[np.unique(self.mesh.F[reg.tris])] - prim.p) @ prim.a
            hc = float((circles[0][1] - prim.p) @ prim.a)
            north = float(hv.mean()) > hc
            pp = prim.p + (prim.r if north else -prim.r) * prim.a
            Vp = BRepBuilderAPI_MakeVertex(P(pp)).Vertex()
            Ed = TopoDS_Edge()
            B.MakeEdge(Ed)
            B.Add(Ed, Vp)
            B.Add(Ed, TopoDS.Vertex(Vp.Reversed()))
            B.Degenerated(Ed, True)
            pole = (math.pi / 2 if north else -math.pi / 2, Ed, True, Vp, pp)
            items.append(pole)
        items.sort(key=lambda it: it[0])
        lo, hi = items
        if hi[0] - lo[0] < 1e-9:
            dbg("  bant %d (%s): iki cember ayni v'de: %.6f / %.6f, cember yaricaplari %s" % (r, prim.describe(), lo[0], hi[0], [round(float(c_[3]), 4) for c_ in circles]))
            return None
        # seam from the low circle's vertex to the high one's
        if k in ("cylinder", "cone"):
            mk = BRepBuilderAPI_MakeEdge(lo[3], hi[3])
        else:
            vm = 0.5 * (lo[0] + hi[0])
            if k == "torus":
                pm = prim.p + (prim.R + prim.r * math.cos(vm)) * e1 + prim.r * math.sin(vm) * prim.a
            else:
                pm = prim.p + prim.r * (math.cos(vm) * e1 + math.sin(vm) * prim.a)
            arc = GC_MakeArcOfCircle(P(lo[4]), P(pm), P(hi[4]))
            if not arc.IsDone():
                dbg("  bant %d: dikis yayi kurulamadi" % r)
                return None
            mk = BRepBuilderAPI_MakeEdge(arc.Value(), lo[3], hi[3])
        if not mk.IsDone():
            dbg("  bant %d: dikis kenari kurulamadi" % r)
            return None
        Es = mk.Edge()
        F = TopoDS_Face()
        B.MakeFace(F, par.geom, 1e-7)
        # pcurves
        for (v, E, plus_u, _, _), is_pole in ((lo, lo is pole), (hi, hi is pole)):
            if plus_u:
                line = Geom2d_Line(gp_Pnt2d(0.0, v), gp_Dir2d(1.0, 0.0))
            else:
                line = Geom2d_Line(gp_Pnt2d(TWO_PI, v), gp_Dir2d(-1.0, 0.0))
            B.UpdateEdge(E, line, F, 1e-7)
            if is_pole:
                B.Range(E, F, 0.0, TWO_PI)
        # the forward use of the seam is the u = 2*pi side, unless the whole wire is mirrored (flip)
        if k in ("cylinder", "cone"):
            c_hi = Geom2d_Line(gp_Pnt2d(TWO_PI, lo[0]), gp_Dir2d(0.0, 1.0))
            c_lo = Geom2d_Line(gp_Pnt2d(0.0, lo[0]), gp_Dir2d(0.0, 1.0))
            B.UpdateEdge(Es, c_hi, c_lo, F, 1e-7)
        elif not self._seam_pcurves(Es, par, F):
            dbg("  bant %d: dikis parametre egrisi kurulamadi" % r)
            return None
        # pcurves were added by hand: let SameParameter measure them and set honest tolerances
        for E in (lo[1], hi[1], Es):
            if E is not (pole[1] if pole else None):
                B.SameParameter(E, False)
        if os.environ.get("STL2STEP_DEBUG"):
            self.log("  bant %s: v_alt %.4f v_ust %.4f +u %s/%s flip %s kutup %s" % (prim.describe(), lo[0], hi[0], lo[2], hi[2], flip, pole is not None))
        # wire: bottom (+u), seam up, top (-u), seam down
        seq = [(lo[1], lo[2]), (Es, True), (hi[1], not hi[2]), (Es, False)]
        W = TopoDS_Wire()
        B.MakeWire(W)
        # the wire is laid out counter-clockwise in the surface's own (u, v); for a hole only the face is
        # reversed, which turns normal and edge directions together
        for E, fwd in seq:
            B.Add(W, TopoDS.Edge(E if fwd else E.Reversed()))
        W.Closed(True)
        B.Add(F, W)
        return TopoDS.Face(F.Reversed()) if flip else F

    # ---- faces
    def _face(self, r, loops, chains):
        reg = self.regions[r]
        par = Param(self.mesh, reg)
        flip = reg.sign < 0 and par.kind != "plane"
        F = TopoDS_Face()
        self.B.MakeFace(F, par.geom, 1e-7)
        used = []
        for loop in loops:
            W = TopoDS_Wire()
            self.B.MakeWire(W)
            n_e = 0
            for ci, d in loop:
                es = chains[ci].edges
                seq = es if d > 0 else [e.Reversed() for e in reversed(es)]
                for e in seq:
                    e = TopoDS.Edge(e.Reversed()) if flip else TopoDS.Edge(e)
                    self.B.Add(W, e)
                    used.append(e)
                    n_e += 1
            if n_e == 0:
                return None
            W.Closed(True)
            self.B.Add(F, W)
        if par.kind != "plane":
            done = []
            for e in used:
                if any(e.IsSame(x) for x in done):
                    continue
                done.append(e)
                try:
                    if not self._pcurve(e, F, par):
                        return None
                except Exception:
                    return None
        return TopoDS.Face(F.Reversed()) if flip else F

    def build(self):
        """Returns (shape, list of region indices whose face could not be built)."""
        m = self.mesh
        self.pinch = []                     # corners where an outline touches itself (see _topology)
        chains, loops = _topology(m, self.rid, self.pinch)
        self.neighbours = {}
        for c in chains:
            if c.left >= 0 and c.right >= 0:
                self.neighbours.setdefault(c.left, set()).add(c.right)
                self.neighbours.setdefault(c.right, set()).add(c.left)
        vpos = self._vertex_points(chains)
        vtop = {v: BRepBuilderAPI_MakeVertex(P(p)).Vertex() for v, p in vpos.items()}
        for c in chains:
            c.edges = self._chain_edges(c, vpos, vtop)
            self._set_tolerances(c, vtop)
        shell = TopoDS_Shell()
        self.B.MakeShell(shell)
        failed = []
        faces = {}
        for r in range(len(self.regions)):
            lp = loops.get(r)
            if not lp:
                failed.append(r)
                continue
            if any(len(chains[ci].edges) == 0 for loop in lp for ci, _ in loop):
                failed.append(r)
                if os.environ.get("STL2STEP_DEBUG"):
                    for loop in lp:
                        for ci, _ in loop:
                            if len(chains[ci].edges) == 0:
                                c = chains[ci]
                                pts = m.V[c.verts]
                                self.log("  yuz %d (%s): kenarsiz zincir: %d nokta, kapali %s, uzunluk %.4f, komsular %s/%s, uc mesafesi %.2e" % (
                                    r, self.regions[r].prim.kind, len(c.verts), c.closed, float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()),
                                    self.regions[c.left].prim.kind if c.left >= 0 else None, self.regions[c.right].prim.kind if c.right >= 0 else None,
                                    float(np.linalg.norm(vpos[c.verts[0]] - vpos[c.verts[-1]]))))
                continue
            try:
                F = self._band_face(r, lp, chains) if self.regions[r].band else self._face(r, lp, chains)
            except Exception as ex:
                F = None
                if os.environ.get("STL2STEP_DEBUG"):
                    import traceback
                    self.log("  yuz %d (%s, bant %s) istisna: %s" % (r, self.regions[r].prim.kind, self.regions[r].band, traceback.format_exc(limit=3).strip().splitlines()[-3:]))
            if F is None and os.environ.get("STL2STEP_DEBUG"):
                self.log("  yuz %d (%s, bant %s) kurulamadi; dongu sayisi %d" % (r, self.regions[r].prim.kind, self.regions[r].band, len(lp)))
            if F is None:
                failed.append(r)
                continue
            faces[r] = F
        return faces, failed, shell

    def assemble(self, faces):
        shell = TopoDS_Shell()
        self.B.MakeShell(shell)
        for F in faces.values():
            self.B.Add(shell, F)
        try:
            BRepLib.SameParameter_s(shell, 1e-6, True)
        except Exception:
            pass
        try:
            # make vertex >= edge >= face tolerances consistent, otherwise faces fail the check for no reason
            BRepLib.UpdateTolerances_s(shell, True)
        except Exception:
            pass
        try:
            # nothing in a mesh-derived model is exact below the mesh's own rounding: give every vertex, edge and
            # face at least that much tolerance, or a corner a few millionths of a mm off its plane fails the check
            ShapeFix_ShapeTolerance().LimitTolerance(shell, max(1e-5, 2e-7 * self.mesh.diag))
        except Exception:
            pass
        if self.mesh.closed:
            shell.Closed(True)
            solid = TopoDS_Solid()
            self.B.MakeSolid(solid)
            self.B.Add(solid, shell)
            return solid
        return shell


def face_ok(F):
    try:
        return BRepCheck_Analyzer(F).IsValid()
    except Exception:
        return False
