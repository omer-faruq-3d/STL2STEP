"""v2: rule-based idealisation of the recognised surfaces.

A mesh that comes from several slightly misplaced parts, or from a sloppy export, gives surfaces that are
almost-but-not-quite parallel, coaxial, equal or coplanar. This module snaps those near-relations to exact
ones, as a designer would, and records every change. Nothing here guesses: a snap is applied only if every
triangle corner of the affected face stays within the idealisation tolerance, otherwise it is undone.
"""
import math
import numpy as np
from . import prims as pr
from .mesh import components

AXES = np.eye(3)


class Change:
    __slots__ = ("kind", "what", "amount", "unit", "dev", "status", "regions", "id", "shift")

    def __init__(self, kind, what, amount, unit, regions):
        self.kind, self.what, self.amount, self.unit = kind, what, float(amount), unit
        self.regions = list(regions)
        self.dev = 0.0
        self.status = "uygulandi"
        self.id = None
        self.shift = 0.0

    def as_dict(self):
        return dict(id=self.id, tur=self.kind, aciklama=self.what, miktar=round(self.amount, 6), birim=self.unit,
                    en_buyuk_sapma_mm=round(self.dev, 6), durum=self.status, yuz_sayisi=len(self.regions))


def _direction(prim):
    if prim.kind == "plane":
        return prim.n
    if prim.kind in ("cylinder", "cone", "torus"):
        return prim.a
    return None


def _with_direction(prim, d, P):
    """Same kind of surface with its direction forced to d, refitted to the points P."""
    d = pr.unit(d)
    c = P.mean(0)
    if prim.kind == "plane":
        return pr.Plane(c, d if d @ prim.n >= 0 else -d)
    if d @ prim.a < 0:
        d = -d
    Ps = P if len(P) <= 600 else P[:: int(math.ceil(len(P) / 600))]
    Q = Ps - c
    if prim.kind == "cylinder":
        e1, e2 = pr.perp_basis(d)
        fit = pr.circle2d(np.c_[Q @ e1, Q @ e2])
        if fit is None:
            return None
        (cx, cy), r = fit

        def f(x):
            return np.hypot(Q @ e1 - x[0], Q @ e2 - x[1]) - x[2]
        x = pr.lm(f, np.array([cx, cy, r]), iters=15)
        return pr.Cylinder(c + x[0] * e1 + x[1] * e2, d, abs(x[2]))
    if prim.kind == "cone":
        def f(x):
            v = Q - x[:3]
            h = v @ d
            return np.linalg.norm(v - h[:, None] * d, axis=1) * math.cos(x[3]) - h * math.sin(x[3])
        x = pr.lm(f, np.r_[prim.p - c, prim.alpha], iters=20)
        return pr.Cone(x[:3] + c, d, abs(x[3]))
    if prim.kind == "torus":
        def f(x):
            v = Q - x[:3]
            h = v @ d
            rho = np.linalg.norm(v - h[:, None] * d, axis=1)
            return np.sqrt((rho - x[3]) ** 2 + h * h) - x[4]
        x = pr.lm(f, np.r_[prim.p - c, prim.R, prim.r], iters=20)
        return pr.Torus(x[:3] + c, d, abs(x[3]), abs(x[4]))
    return None


def _drifted(old, new, dist, angle_deg):
    if old is None or new is None or old.kind != new.kind:
        return False
    if old.kind == "cylinder":
        return abs(old.r - new.r) > dist
    if old.kind == "torus":
        return abs(old.R - new.R) > dist or abs(old.r - new.r) > dist
    if old.kind == "cone":
        return abs(old.alpha - new.alpha) > math.radians(angle_deg)
    return False


def tangent_faces(mesh, regions, deg=8.0):
    """Indices of the faces that run smoothly into a neighbouring face somewhere (fillets and whatever they
    blend into). Where two surfaces meet tangentially their common edge is ill-defined: move one of them by
    a few hundredths and the edge travels far, or the surfaces stop meeting at all. Such faces can therefore
    only be moved together with their neighbours, not one by one."""
    vs, ks, ns = [], [], []
    for k, r in enumerate(regions):
        if r.prim is None:
            continue
        v = np.unique(mesh.F[r.tris])
        vs.append(v); ks.append(np.full(len(v), k, np.int64))
    if not vs:
        return set()
    v = np.concatenate(vs); kk = np.concatenate(ks)
    cnt = np.bincount(v, minlength=len(mesh.V))
    m = cnt[v] > 1                                          # corners shared by two or more faces
    v, kk = v[m], kk[m]
    if not len(v):
        return set()
    N = np.zeros((len(v), 3))
    for k in np.unique(kk).tolist():
        sel = np.nonzero(kk == k)[0]
        N[sel] = regions[k].sign * regions[k].prim.normal(mesh.V[v[sel]])
    order = np.argsort(v, kind="stable")
    v, kk, N = v[order], kk[order], N[order]
    lim = math.cos(math.radians(deg))
    out = set()
    for step in (1, 2, 3):
        if len(v) <= step:
            break
        same = (v[step:] == v[:-step]) & (kk[step:] != kk[:-step])
        hit = same & (np.einsum("ij,ij->i", N[step:], N[:-step]) > lim)
        out.update(kk[step:][hit].tolist()); out.update(kk[:-step][hit].tolist())
    return out


def _nice(value, window):
    """Roundest number within `window` of value (1, 0.5, 0.1, 0.05, 0.01 steps), or None."""
    for g in (1.0, 0.5, 0.1, 0.05, 0.01):
        r = round(value / g) * g
        if abs(r - value) <= window and r > 0:
            return r
    return None


def _cluster_1d(values, weights, width):
    """Greedy 1-D clustering: returns list of index arrays whose values lie within `width` of each other."""
    order = np.argsort(values)
    groups, cur = [], [int(order[0])]
    for i in order[1:]:
        i = int(i)
        if values[i] - values[cur[0]] <= width:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return groups


class Regularizer:
    def __init__(self, mesh, seg, regions, angle_deg=0.5, dist=0.05, log=None, round_values=True, policy=None, hard=3.0):
        # policy(key, change, deviation, auto_verdict) -> True / False / None lets a person or an AI overrule the
        # automatic verdict for one change, but never beyond hard times the idealisation distance
        self.policy, self.hard = policy, float(hard)
        self.m, self.seg, self.regions = mesh, seg, regions
        self.cos_a = math.cos(math.radians(angle_deg))
        self.angle_deg = float(angle_deg)
        self.dist = float(dist)
        self.round_values = round_values
        self.log = log or (lambda *a: None)
        self.changes = []
        self.pts = [mesh.V[np.unique(mesh.F[r.tris])] for r in regions]
        self.area = np.array([float(mesh.area[r.tris].sum()) for r in regions])
        self.orig = [r.prim for r in regions]
        self.undo = {}
        self.tangent = tangent_faces(mesh, regions)
        self.soft = max(seg.tol, 0.2 * self.dist)

    def key(self, change):
        """Stable identity of a change across two runs on the same mesh (rule + the faces it touches)."""
        return (change.kind, change.what.replace(" [karar ile]", ""), tuple(sorted(int(self.regions[k].tris.min()) for k in change.regions)))

    def _dev(self, k, prim=None):
        return float(np.abs((prim or self.regions[k].prim).dist(self.pts[k])).max())

    def _apply(self, change, new_prims):
        """Install new primitives for the regions of one change; undo all of them if any face moves too far."""
        worst = 0.0
        for k, p in new_prims.items():
            if p is None or not pr.sane(p, self.m.diag):
                change.status = "reddedildi (oturtulamadi)"
                self.changes.append(change)
                return False
            worst = max(worst, self._dev(k, p))
        change.dev = worst
        # A curved face that covers only a small part of its surface can be refitted to quite different
        # radii and still pass through its own corners; that would break its tangent joins, so it is refused.
        for k, p in new_prims.items():
            if _drifted(self.regions[k].prim, p, self.dist, self.angle_deg):
                change.status = "reddedildi (yuzey bicimi degisirdi)"
                self.changes.append(change)
                return False
        limit = self.dist
        # a face that blends smoothly into a neighbour may only be nudged (see tangent_faces); faces that
        # were put there to touch another part are the exception the user asked for
        if change.kind != "temas":
            for k, p in new_prims.items():
                if k in self.tangent and self._dev(k, p) > self.soft:
                    change.status = "reddedildi (teget komsusu var: sapma %.4g mm > %.4g mm)" % (self._dev(k, p), self.soft)
                    self.changes.append(change)
                    return False
        verdict = worst <= limit
        decided = None
        if self.policy is not None:
            decided = self.policy(self.key(change), change, worst, verdict)
            if decided is not None:
                verdict = bool(decided)
        if worst > self.hard * self.dist:
            verdict = False
        if not verdict:
            if decided is False and worst <= self.dist:
                change.status = "reddedildi (karar)"
            else:
                change.status = "reddedildi (sapma %.4g mm > %.4g mm)" % (worst, limit)
            self.changes.append(change)
            return False
        if decided is True and worst > limit:
            change.status = "uygulandi"
            change.what += " [karar ile]"
        for k, p in new_prims.items():
            old = self.regions[k].prim
            # remember what the surface was, so the change can be taken back if the face cannot be built
            self.undo[id(p)] = (p, self.undo.get(id(old), (old, old))[1])
            self.regions[k].prim = p
            self.regions[k].dev = max(self.regions[k].dev, self._dev(k, p))
        self.changes.append(change)
        return True

    # ------------------------------------------------------------------ 1) directions
    def directions(self):
        idx = [k for k, r in enumerate(self.regions) if _direction(r.prim) is not None]
        if not idx:
            return
        D = np.array([_direction(self.regions[k].prim) for k in idx])
        w = self.area[idx]
        order = np.argsort(-w)
        used = np.zeros(len(idx), bool)
        clusters = []
        for i in order:
            if used[i]:
                continue
            ref = D[i]
            dots = D @ ref
            mem = np.nonzero((np.abs(dots) >= self.cos_a) & ~used)[0]
            used[mem] = True
            s = np.sign(dots[mem]); s[s == 0] = 1
            mean = pr.unit((D[mem] * (s * w[mem])[:, None]).sum(0))
            clusters.append([mean, mem])
        # snap the cluster directions to the global axes, then to each other (parallel / perpendicular)
        clusters.sort(key=lambda c: -w[c[1]].sum())
        fixed = []
        for c in clusters:
            d = c[0]
            target, why = None, None
            for ax, name in zip(AXES, "XYZ"):
                if abs(d @ ax) >= self.cos_a:
                    target, why = ax * np.sign(d @ ax), "%s eksenine hizalandi" % name
                    break
            if target is None:
                for f in fixed:
                    if abs(d @ f) <= math.sin(math.radians(self.angle_deg)):
                        t = pr.unit(d - (d @ f) * f)
                        target, why = t, "baskin yone dik yapildi"
                        d = t
                if target is None and len(c[1]) > 1:
                    target, why = d, "ortak yone toplandi"
            if target is None:
                continue
            target = pr.unit(target)
            fixed.append(target)
            members = [idx[j] for j in c[1]]
            moved = [k for k in members if abs(_direction(self.regions[k].prim) @ target) < 1 - 1e-12]
            if not moved:
                continue
            ang = max(math.degrees(math.acos(min(1.0, abs(float(_direction(self.regions[k].prim) @ target))))) for k in moved)
            # each face is checked on its own: one stubborn face must not block the others
            done = []
            for k in moved:
                p = _with_direction(self.regions[k].prim, target, self.pts[k])
                ch = Change("yon", why, math.degrees(math.acos(min(1.0, abs(float(_direction(self.regions[k].prim) @ target))))), "derece", [k])
                if self._apply(ch, {k: p}):
                    done.append(k)
            self._fold("yon", why, ang, "derece")

    def _fold(self, kind, what, amount, unit):
        """Collapse the per-face entries just added for one rule into a single readable line."""
        tail = []
        while self.changes and self.changes[-1].kind == kind and self.changes[-1].what == what and len(self.changes[-1].regions) == 1:
            tail.append(self.changes.pop())
        if not tail:
            return
        ok = [c for c in tail if c.status == "uygulandi"]
        no = [c for c in tail if c.status != "uygulandi"]
        if ok:
            c = Change(kind, what, max(x.amount for x in ok), unit, [r for x in ok for r in x.regions])
            c.dev = max(x.dev for x in ok)
            self.changes.append(c)
        if no:
            c = Change(kind, what, max(x.amount for x in no), unit, [r for x in no for r in x.regions])
            c.dev = max(x.dev for x in no)
            by_choice = [x for x in no if x.status == "reddedildi (karar)"]
            worst_no = max(no, key=lambda x: x.dev)
            c.status = "reddedildi (karar)" if len(by_choice) == len(no) else worst_no.status
            self.changes.append(c)

    # ------------------------------------------------------------------ 2) coplanar planes
    def coplanar(self):
        planes = [k for k, r in enumerate(self.regions) if r.prim.kind == "plane"]
        groups = {}
        for k in planes:
            n = self.regions[k].prim.n
            key = tuple(np.round(n, 9))
            groups.setdefault(key, []).append(k)
        for key, mem in groups.items():
            if len(mem) < 2:
                continue
            n = np.array(key)
            off = np.array([self.regions[k].prim.p @ n for k in mem])
            w = self.area[mem]
            for g in _cluster_1d(off, w, self.dist):
                if len(g) < 2 or np.ptp(off[g]) < 1e-9:
                    continue
                o = float((off[g] * w[g]).sum() / w[g].sum())
                ks = [mem[i] for i in g]
                new = {k: pr.Plane(self.regions[k].prim.p + (o - self.regions[k].prim.p @ n) * n, n) for k in ks}
                self._apply(Change("esduzlem", "ayni duzleme toplandi", float(np.ptp(off[g])), "mm", ks), new)

    # ------------------------------------------------------------------ 3) coaxial axes
    def coaxial(self):
        ax = [k for k, r in enumerate(self.regions) if r.prim.kind in ("cylinder", "cone", "torus")]
        groups = {}
        for k in ax:
            a = self.regions[k].prim.a
            j = int(np.argmax(np.abs(a)))
            a = a if a[j] > 0 else -a
            groups.setdefault(tuple(np.round(a, 9)), []).append(k)
        for key, mem in groups.items():
            if len(mem) < 2:
                continue
            a = np.array(key)
            e1, e2 = pr.perp_basis(a)
            xy = np.array([[self.regions[k].prim.p @ e1, self.regions[k].prim.p @ e2] for k in mem])
            w = self.area[mem]
            left = list(np.argsort(-w))
            while left:
                i = left.pop(0)
                near = [j for j in left if np.linalg.norm(xy[j] - xy[i]) <= self.dist]
                if not near:
                    continue
                g = [i] + near
                left = [j for j in left if j not in near]
                c = (xy[g] * w[g][:, None]).sum(0) / w[g].sum()
                spread = float(max(np.linalg.norm(xy[j] - c) for j in g))
                if spread < 1e-9:
                    continue
                new = {}
                for j in g:
                    k = mem[j]
                    p0 = self.regions[k].prim
                    shift = (c[0] - xy[j][0]) * e1 + (c[1] - xy[j][1]) * e2
                    new[k] = self._moved_axis(p0, p0.p + shift, k)
                self._apply(Change("esmerkez", "ayni eksene toplandi", spread, "mm", [mem[j] for j in g]), new)

    def _moved_axis(self, prim, p, k):
        P = self.pts[k]
        if prim.kind == "cylinder":
            v = P - p
            rho = np.linalg.norm(v - (v @ prim.a)[:, None] * prim.a, axis=1)
            return pr.Cylinder(p, prim.a, float(rho.mean()))
        if prim.kind == "cone":
            return pr.Cone(p, prim.a, prim.alpha)
        return pr.Torus(p, prim.a, prim.R, prim.r)

    # ------------------------------------------------------------------ 4) equal / round radii
    def radii(self):
        cyl = [k for k, r in enumerate(self.regions) if r.prim.kind == "cylinder"]
        if not cyl:
            return
        rad = np.array([self.regions[k].prim.r for k in cyl])
        w = self.area[cyl]
        for g in _cluster_1d(rad, w, self.dist):
            r = float((rad[g] * w[g]).sum() / w[g].sum())
            what = "esit yaricap"
            if self.round_values:
                nice = _nice(r, 0.5 * self.dist)
                if nice is not None and abs(nice - r) > 1e-9:
                    r, what = nice, "yaricap yuvarlandi (R%g)" % nice
                elif nice is not None:
                    r = nice
            ks = [cyl[i] for i in g if abs(rad[i] - r) > 1e-9]
            if not ks:
                continue
            for k in ks:
                p0 = self.regions[k].prim
                self._apply(Change("yaricap", what, abs(p0.r - r), "mm", [k]), {k: pr.Cylinder(p0.p, p0.a, r)})
            self._fold("yaricap", what, float(np.abs(rad[g] - r).max()), "mm")

    # ------------------------------------------------------------------ 5) merge faces that became one surface
    def merge_same(self):
        seg, regions = self.seg, self.regions
        freg = np.full(seg.nf, -1, np.int64)
        for k, r in enumerate(regions):
            freg[seg.fid[r.tris]] = k
        ptr, idx = seg.adj_all
        src = np.repeat(np.arange(seg.nf), np.diff(ptr))
        a, b = freg[src], freg[idx]
        m = (a < b) & (a >= 0)
        pairs = np.unique(np.c_[a[m], b[m]], axis=0)
        ei, ej = [], []
        for i, j in pairs.tolist():
            if _same(regions[i], regions[j]):
                ei.append(i); ej.append(j)
        if not ei:
            return 0
        lab = components(len(regions), ei, ej)
        out, merged = [], 0
        for c in range(lab.max() + 1):
            mem = np.nonzero(lab == c)[0]
            first = regions[mem[0]]
            if len(mem) > 1:
                big = regions[mem[int(np.argmax(self.area[mem]))]]
                first = big
                first.tris = np.concatenate([regions[q].tris for q in mem])
                first.dev = max(regions[q].dev for q in mem)
                merged += len(mem) - 1
            out.append(first)
        self.regions = out
        if merged:
            c = Change("birlesim", "ayni yuzeye dusen komsu yuzler birlestirildi", merged, "yuz", [])
            self.changes.append(c)
        return merged

    # ------------------------------------------------------------------ 5) features that shrank to nothing
    def collapse_small(self, passes=6):
        """After snapping, a step or sliver smaller than the idealisation distance has every corner on a
        neighbouring surface. Such a face no longer has any extent of its own, so it joins that neighbour
        (which usually lets the faces on either side of it merge into one)."""
        seg, m = self.seg, self.m
        ptr, idx = seg.adj_all
        removed = 0
        for _ in range(passes):
            regions = self.regions
            freg = np.full(seg.nf, -1, np.int64)
            for k, r in enumerate(regions):
                freg[seg.fid[r.tris]] = k
            area = np.array([float(m.area[r.tris].sum()) for r in regions])
            target = {}
            busy = set()
            for k in np.argsort(area).tolist():
                if k in busy:
                    continue
                r = regions[k]
                fs = np.unique(seg.fid[r.tris])
                cnt = ptr[fs + 1] - ptr[fs]
                start = np.repeat(ptr[fs], cnt)
                off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                nb_all = [int(q) for q in np.unique(freg[idx[start + off]]) if q != k and q >= 0]
                nb = [q for q in nb_all if q not in target and area[q] > area[k]]
                if not nb:
                    continue
                P = m.V[np.unique(m.F[r.tris])]
                for q in sorted(nb, key=lambda q: -area[q]):
                    d = float(np.abs(regions[q].prim.dist(P)).max())
                    if d <= self.dist and self._can_meet(regions[q].prim, [regions[n].prim for n in nb_all if n != q], P):
                        target[k] = (q, d)
                        busy.add(q)
                        break
            if not target:
                break
            worst = 0.0
            for k, (q, d) in target.items():
                regions[q].tris = np.concatenate([regions[q].tris, regions[k].tris])
                regions[q].dev = max(regions[q].dev, d)
                worst = max(worst, d)
            self.regions = [r for k, r in enumerate(regions) if k not in target]
            removed += len(target)
            c = Change("kucuk yuz", "tolerans altina dusen yuz komsusuna katildi", len(target), "yuz", [])
            c.dev = worst
            self.changes.append(c)
        return removed

    def _can_meet(self, pq, others, P):
        """Removing a face makes its neighbours touch each other. That only works if their surfaces really
        cross there; two parallel faces a step apart, for instance, need the step face between them."""
        P = P if len(P) <= 40 else P[:: int(math.ceil(len(P) / 40))]
        lim = max(self.seg.tol, 0.25 * self.dist)
        for pn in others:
            if pn is pq:
                continue
            # only the corners where the removed face actually touches this neighbour matter
            near = np.abs(pn.dist(P)) <= self.dist + self.seg.tol
            if not near.any():
                continue
            X = P[near].copy()
            P0 = X.copy()
            for _ in range(20):
                X = pn.project(pq.project(X))
            if not np.isfinite(X).all():
                return False
            if float(np.abs(pq.dist(X)).max()) > lim or float(np.linalg.norm(X - P0, axis=1).max()) > 4 * self.dist + lim:
                return False
        return True

    def run(self):
        self.directions()
        self.coplanar()
        self.coaxial()
        self.radii()
        self.collapse_small()
        self.area = np.array([float(self.m.area[r.tris].sum()) for r in self.regions])
        self.merge_same()
        for i, c in enumerate(self.changes):
            c.id = i + 1
        return self.regions, self.changes


def _same(r1, r2, eps=1e-7):
    p, q = r1.prim, r2.prim
    if p is q:
        return True
    if p.kind != q.kind or r1.sign != r2.sign:
        return False
    if p.kind == "plane":
        return float(p.n @ q.n) > 1 - 1e-12 and abs(float((p.p - q.p) @ p.n)) < eps
    if p.kind == "cylinder":
        if abs(abs(float(p.a @ q.a)) - 1) > 1e-12 or abs(p.r - q.r) > eps:
            return False
        v = q.p - p.p
        return float(np.linalg.norm(v - (v @ p.a) * p.a)) < eps
    return False

# ----------------------------------------------------------------------------- several bodies at once
class _Joint(Regularizer):
    """The direction / coplanar / coaxial / radius rules applied to the faces of several bodies together, so
    that parts of one assembly end up aligned with each other and not only within themselves."""

    def __init__(self, items, angle_deg, dist, log, round_values, policy):
        self.items = items
        self.m = type("M", (), {"diag": max(it[0].diag for it in items)})()
        self.seg = None
        self.regions, self.pts, self.owner = [], [], []
        for b, (mesh, seg, regions) in enumerate(items):
            for r in regions:
                self.regions.append(r)
                self.pts.append(mesh.V[np.unique(mesh.F[r.tris])])
                self.owner.append(b)
        self.area = np.array([float(items[b][0].area[r.tris].sum()) for b, r in zip(self.owner, self.regions)])
        self.cos_a = math.cos(math.radians(angle_deg))
        self.angle_deg, self.dist = float(angle_deg), float(dist)
        self.round_values = round_values
        self.log = log or (lambda *a: None)
        self.policy, self.hard = policy, 3.0
        self.changes = []
        self.undo = {}
        self.tangent, base = set(), 0
        for mesh, seg, regions in items:
            self.tangent.update(base + k for k in tangent_faces(mesh, regions))
            base += len(regions)
        self.soft = max(max(it[1].tol for it in items), 0.2 * self.dist)

    def key(self, change):
        return (change.kind, change.what.replace(" [karar ile]", ""),
                tuple(sorted((self.owner[k], int(self.regions[k].tris.min())) for k in change.regions)))

    def mating(self, gap):
        """Flat faces of two different bodies that face each other less than `gap` apart are put on one
        common plane, so the bodies touch exactly and can be joined into one solid."""
        if gap <= 0:
            return
        planes = [k for k, r in enumerate(self.regions) if r.prim.kind == "plane"]
        order = sorted(planes, key=lambda k: -self.area[k])
        used = set()
        keep_dist = self.dist
        self.dist = max(self.dist, gap)
        try:
            for i in order:
                if i in used:
                    continue
                pi = self.regions[i].prim
                e1, e2 = pr.perp_basis(pi.n)
                Ai = np.c_[self.pts[i] @ e1, self.pts[i] @ e2]
                lo_i, hi_i = Ai.min(0), Ai.max(0)
                best = None
                for j in order:
                    if j == i or j in used or self.owner[j] == self.owner[i]:
                        continue
                    pj = self.regions[j].prim
                    if float(pi.n @ pj.n) > -self.cos_a:
                        continue
                    g = (self.pts[j] - pi.p) @ pi.n            # how far body j's face stands off face i
                    if g.max() > gap or g.min() < -gap:
                        continue
                    Aj = np.c_[self.pts[j] @ e1, self.pts[j] @ e2]
                    lo_j, hi_j = Aj.min(0), Aj.max(0)
                    if (lo_j > hi_i).any() or (lo_i > hi_j).any():
                        continue
                    ov = np.prod(np.minimum(hi_i, hi_j) - np.maximum(lo_i, lo_j))
                    if best is None or ov > best[1]:
                        best = (j, ov, float(np.abs(g).max()))
                if best is None:
                    continue
                j, _, gmax = best
                pj = self.regions[j].prim
                n = pr.unit(pi.n - pj.n)
                wi, wj = self.area[i], self.area[j]
                off = (float(self.pts[i].mean(0) @ n) * wi + float(self.pts[j].mean(0) @ n) * wj) / (wi + wj)
                ci, cj = self.pts[i].mean(0), self.pts[j].mean(0)
                new = {i: pr.Plane(ci + (off - ci @ n) * n, n), j: pr.Plane(cj + (off - cj @ n) * n, -n)}
                if self._apply(Change("temas", "karsilikli yuzler ortak duzleme alindi", gmax, "mm", [i, j]), new):
                    used.update((i, j))
        finally:
            self.dist = keep_dist


def _rotated(prim, R, c):
    p = c + R @ (prim.p - c)
    if prim.kind == "plane":
        return pr.Plane(p, R @ prim.n)
    if prim.kind == "cylinder":
        return pr.Cylinder(p, R @ prim.a, prim.r)
    if prim.kind == "cone":
        return pr.Cone(p, R @ prim.a, prim.alpha)
    if prim.kind == "sphere":
        return pr.Sphere(p, prim.r, R @ prim.a)
    return pr.Torus(p, R @ prim.a, prim.R, prim.r)


def _best_turn(D, E, W):
    """Smallest rotation that takes the directions D onto the axis directions E (weighted)."""
    H = (D * W[:, None]).T @ E
    U, S, Vt = np.linalg.svd(H)
    if S[1] > 1e-9 * S[0]:
        dsign = np.sign(np.linalg.det(Vt.T @ U.T))
        return Vt.T @ np.diag([1.0, 1.0, dsign]) @ U.T
    w = (np.cross(D, E) * W[:, None]).sum(0) / W.sum()      # all usable directions parallel: shortest turn
    th = np.linalg.norm(w)
    if th < 1e-15:
        return None
    kx = w / th
    K = np.array([[0, -kx[2], kx[1]], [kx[2], 0, -kx[0]], [-kx[1], kx[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def contact_groups(items, margin):
    """Bodies whose bounding boxes come within `margin` of each other belong to one assembly."""
    n = len(items)
    lo = np.array([it[0].V.min(0) - margin for it in items])
    hi = np.array([it[0].V.max(0) + margin for it in items])
    ei, ej = [], []
    for i in range(n):
        hit = np.nonzero(((lo[i] <= hi[i + 1:]) & (lo[i + 1:] <= hi[i])).all(1))[0]
        ei.extend([i] * len(hit)); ej.extend((hit + i + 1).tolist())
    lab = components(n, ei, ej) if ei else np.arange(n)
    return [np.nonzero(lab == c)[0].tolist() for c in range(int(lab.max()) + 1)]


def align_group(group, angle_deg, dist):
    """Turn a whole assembly (bodies that touch each other), rigidly and as one piece, so that its faces and
    axes line up with X/Y/Z when it is only slightly off. Nothing changes shape and nothing moves relative
    to anything else, so tangent joins inside a part and contacts between parts are kept exactly.
    Returns a Change, or None if the assembly is already aligned or too far off to be meant that way."""
    lim = math.cos(math.radians(angle_deg))
    D, E, W = [], [], []
    for mesh, seg, regions in group:
        for r in regions:
            d = _direction(r.prim)
            if d is None:
                continue
            k = int(np.argmax(np.abs(d)))
            if abs(d[k]) < lim:
                continue
            e = np.zeros(3)
            e[k] = 1.0 if d[k] > 0 else -1.0
            D.append(d); E.append(e); W.append(float(mesh.area[r.tris].sum()))
    if not D:
        return None
    D, E, W = np.array(D), np.array(E), np.array(W)
    if float(np.abs(np.einsum("ij,ij->i", D, E)).min()) > 1 - 1e-13:
        return None
    R = _best_turn(D, E, W)
    if R is None:
        return None
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    if ang < 1e-4 or ang > angle_deg:      # below that it is round-off, not a tilt
        return None
    allv = np.vstack([mesh.V for mesh, _, _ in group])
    c = 0.5 * (allv.min(0) + allv.max(0))                   # turning about the middle moves the ends least
    # the measure is the same as for every other rule: how far do the original corners end up from the
    # surface that now stands for them
    worst = 0.0
    for mesh, seg, regions in group:
        for r in regions:
            P = mesh.V[np.unique(mesh.F[r.tris])]
            if len(P) > 300:
                P = P[:: int(math.ceil(len(P) / 300))]
            worst = max(worst, float(np.abs(_rotated(r.prim, R, c).dist(P)).max()))
    ch = Change("govde", "parca kati cisim olarak eksenlere hizalandi", ang, "derece",
                list(range(sum(len(regions) for _, _, regions in group))))
    ch.dev = worst
    ch.shift = float(np.linalg.norm((allv - c) @ R.T - (allv - c), axis=1).max())     # how far any corner travels
    if worst > dist:
        ch.status = "reddedildi (sapma %.4g mm > %.4g mm)" % (worst, dist)
        return ch
    for mesh, seg, regions in group:
        mesh.V[:] = c + (mesh.V - c) @ R.T
        mesh._build()
        seg.fN = seg.fN @ R.T
        seg.fC = c + (seg.fC - c) @ R.T
        for r in regions:
            r.prim = _rotated(r.prim, R, c)
    return ch

def align_assemblies(items, angle_deg, dist, gap=0.0):
    """Rigid axis alignment of every assembly in the file. Returns the Change records."""
    out = []
    for g in contact_groups(items, max(gap, dist)):
        ch = align_group([items[i] for i in g], angle_deg, dist)
        if ch is not None:
            out.append(ch)
    return out


def regularize_joint(items, angle_deg=0.5, dist=0.05, gap=0.0, ideal=True, log=None, round_values=True, policy=None,
                     undo=None, align=True):
    """items: list of [mesh, segmenter, regions] (one per body); regions are updated in place.
    Returns the list of Change objects (ids assigned)."""
    pre_changes = []
    if ideal and align:
        pre_changes = align_assemblies(items, angle_deg, dist, gap)
    import os
    rules = os.environ.get("STL2STEP_RULES", "dparcs")      # debugging aid: switch single rules off
    J = _Joint(items, angle_deg, dist, log, round_values, policy)
    if ideal:
        # face-by-face turning is only for rounding-level leftovers: each face is refitted on its own, so a
        # real turn would pull neighbouring faces apart. Whole bodies were handled above.
        if "d" in rules: J.directions()
        if "p" in rules: J.coplanar()
        if "a" in rules: J.coaxial()
        if "r" in rules: J.radii()
    J.mating(gap)
    if undo is not None:
        undo.update(J.undo)
    changes = pre_changes + list(J.changes)
    if ideal:
        for it in items:
            mesh, seg, regions = it
            R = Regularizer(mesh, seg, regions, angle_deg, dist, log, round_values)
            if "c" in rules: R.collapse_small()
            R.area = np.array([float(mesh.area[r.tris].sum()) for r in R.regions])
            if "s" in rules: R.merge_same()
            it[2] = R.regions
            changes.extend(R.changes)
    for i, c in enumerate(changes):
        c.id = i + 1
    return changes
