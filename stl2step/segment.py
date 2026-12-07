"""Split a triangle mesh into regions, each lying on one analytic surface within a tolerance."""
import math
import time
import numpy as np
from .mesh import components
from . import prims as pr

MIN_FACETS = {"cylinder": 3, "cone": 5, "sphere": 6, "torus": 8}
MIN_VERTS = {"cylinder": 7, "cone": 9, "sphere": 7, "torus": 12}
# (follow long edges only?, ring depth) tried in order for each surface kind
DEPTHS = {"cylinder": ((True, 1), (True, 2), (False, 1), (False, 2)),
          "cone": ((True, 2), (True, 3), (False, 1), (False, 2)),
          "sphere": ((False, 1), (False, 2)),
          "torus": ((False, 3), (False, 5), (True, 3))}
KINDS = ("cylinder", "cone", "sphere", "torus")
KIND_ORDER = {"plane": 0, "cylinder": 1, "cone": 2, "sphere": 2, "torus": 4}


class Region:
    __slots__ = ("prim", "tris", "sign", "dev", "ucut", "vcut", "cube", "band")

    def __init__(self, prim, tris, sign, dev, ucut=0.0, vcut=0.0, cube=False, band=False):
        self.prim, self.tris, self.sign, self.dev = prim, tris, sign, dev
        self.ucut, self.vcut, self.cube, self.band = ucut, vcut, cube, band


class Segmenter:
    def __init__(self, mesh, tol, smooth_deg=32.0, normal_deg=20.0, log=None, max_seconds=None, sag=None):
        self.max_seconds = max_seconds
        # largest allowed gap between a fitted surface and the flat triangles themselves (not just their
        # corners): keeps deliberately faceted shapes faceted. Default scales with the part size.
        self.sag = float(sag) if sag else max(float(tol), 0.002 * mesh.diag)
        self.m = mesh
        self.tol = float(tol)
        self.smooth = math.radians(smooth_deg)
        self.cos_n = math.cos(math.radians(normal_deg))
        self.log = log or (lambda *a: None)
        self._facets()

    # ------------------------------------------------------------------ tight coplanar facets
    def _facets(self):
        m = self.m
        V, F, N, area, tw = m.V, m.F, m.N, m.area, m.twin
        nF = len(F)
        d_tight = max(1e-6 * m.diag, 1e-12)
        h = np.nonzero(tw > np.arange(3 * nF))[0]
        t = tw[h]
        f, g = h // 3, t // 3
        Ff = F.ravel()
        va = V[Ff[h]]
        vb = V[m.he_b[h]]
        opp_f = V[Ff[f * 3 + (h % 3 + 2) % 3]]
        opp_g = V[Ff[g * 3 + (t % 3 + 2) % 3]]
        ang = np.arccos(np.clip(np.einsum("ij,ij->i", N[f], N[g]), -1, 1))
        d_fg = np.abs(np.einsum("ij,ij->i", opp_g - va, N[f]))
        d_gf = np.abs(np.einsum("ij,ij->i", opp_f - va, N[g]))
        d = np.where(area[f] >= area[g], d_fg, d_gf)
        elen = np.linalg.norm(vb - va, axis=1)
        alt = 2 * np.minimum(area[f], area[g]) / np.maximum(elen, 1e-300)
        copl = (d < d_tight) & ((ang < math.radians(1.0)) | (alt < 20 * d_tight))
        lab = components(nF, f[copl], g[copl])
        # planarity check: explode facets that drifted
        nf = lab.max() + 1
        w = area[:, None] * N
        fn = np.zeros((nf, 3)); np.add.at(fn, lab, w)
        fa = np.bincount(lab, weights=area, minlength=nf)
        fc = np.zeros((nf, 3)); np.add.at(fc, lab, area[:, None] * m.C)
        fc = fc / np.maximum(fa, 1e-300)[:, None]
        ln = np.linalg.norm(fn, axis=1)
        fn = fn / np.maximum(ln, 1e-300)[:, None]
        dev = np.abs(np.einsum("ijk,ik->ij", V[F] - fc[lab][:, None, :], fn[lab])).max(1)
        fdev = np.zeros(nf); np.maximum.at(fdev, lab, dev)
        bad = (fdev > 4 * d_tight) & (np.bincount(lab, minlength=nf) > 1)
        if bad.any():
            tb = bad[lab]
            lab = lab.copy()
            lab[tb] = nf + np.arange(tb.sum())
            _, lab = np.unique(lab, return_inverse=True)
            nf = lab.max() + 1
            fn = np.zeros((nf, 3)); np.add.at(fn, lab, w)
            fa = np.bincount(lab, weights=area, minlength=nf)
            fc = np.zeros((nf, 3)); np.add.at(fc, lab, area[:, None] * m.C)
            fc = fc / np.maximum(fa, 1e-300)[:, None]
            ln = np.linalg.norm(fn, axis=1)
            fn = fn / np.maximum(ln, 1e-300)[:, None]
        self.fid, self.nf, self.fN, self.fA, self.fC = lab, nf, fn, fa, fc
        # triangles per facet (CSR)
        order = np.argsort(lab, kind="stable")
        self.f_tri = order
        self.f_ptr = np.r_[0, np.cumsum(np.bincount(lab, minlength=nf))]
        # facet adjacency
        fa_, fb_ = lab[f], lab[g]
        diff = fa_ != fb_
        a2, b2 = np.minimum(fa_[diff], fb_[diff]), np.maximum(fa_[diff], fb_[diff])
        if len(a2):
            pair, pinv = np.unique(a2.astype(np.int64) * nf + b2, return_inverse=True)
            pa, pb = pair // nf, pair % nf
            plen = np.bincount(pinv, weights=elen[diff], minlength=len(pair))
        else:
            pa = pb = np.zeros(0, np.int64)
            plen = np.zeros(0)
        pang = np.arccos(np.clip(np.einsum("ij,ij->i", fn[pa], fn[pb]), -1, 1))
        self.adj_all = self._csr(pa, pb, nf)
        sm = pang < self.smooth
        self.adj_smooth = self._csr(pa[sm], pb[sm], nf)
        src = np.r_[pa[sm], pb[sm]]
        self.adj_smooth_w = np.r_[plen[sm], plen[sm]][np.argsort(src, kind="stable")]
        self.pair_angle = (pa, pb, pang)
        self.sliver = area < 1e-10 * max(m.diag, 1e-12) ** 2
        self._stamp = np.zeros(nf, np.int64)
        self._tick = 0
        self._comp = None
        self._vd = np.zeros(len(m.V), bool)
        self._okf = np.zeros(nf, bool)

    @staticmethod
    def _csr(a, b, n):
        src = np.r_[a, b]
        dst = np.r_[b, a]
        order = np.argsort(src, kind="stable")
        ptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n))]
        return ptr, dst[order]

    def tris_of(self, facets):
        p, t = self.f_ptr, self.f_tri
        if len(facets) == 1:
            return t[p[facets[0]]:p[facets[0] + 1]]
        return np.concatenate([t[p[k]:p[k + 1]] for k in facets])

    # ------------------------------------------------------------------ helpers
    def _ring(self, seed, depth, avail, cap=160, major=False):
        """Facets within depth smooth steps of the seed. major=True follows only the long shared edges,
        which keeps a strip-like facet's hypothesis on its own surface (short ends touch other surfaces)."""
        ptr, idx = self.adj_smooth
        wts = self.adj_smooth_w
        self._tick += 1
        st, tk = self._stamp, self._tick
        st[seed] = tk
        cur = [seed]
        out = [seed]
        for _ in range(depth):
            nxt = []
            for a in cur:
                nbs = idx[ptr[a]:ptr[a + 1]]
                if major and len(nbs):
                    w = wts[ptr[a]:ptr[a + 1]]
                    nbs = nbs[w >= 0.5 * w.max()]
                for b in nbs:
                    if st[b] != tk and avail[b]:
                        st[b] = tk
                        nxt.append(int(b))
            out.extend(nxt)
            cur = nxt
            if len(out) >= cap or not nxt:
                break
        return out

    def _grow(self, seed, okf, adj):
        ptr, idx = adj
        self._tick += 1
        st, tk = self._stamp, self._tick
        st[seed] = tk
        stack = [seed]
        out = [seed]
        while stack:
            a = stack.pop()
            for b in idx[ptr[a]:ptr[a + 1]]:
                if st[b] != tk and okf[b]:
                    st[b] = tk
                    stack.append(int(b))
                    out.append(int(b))
        return np.array(sorted(out), dtype=np.int64)

    def _seed_sign(self, prim, seed):
        t = self.tris_of([seed])
        t = t[np.argmax(self.m.area[t])]
        d = float(prim.normal(self.m.C[t:t + 1])[0] @ self.m.N[t])
        return 1.0 if d >= 0 else -1.0

    def _gather_tris(self, facets):
        ptr = self.f_ptr
        cnt = ptr[facets + 1] - ptr[facets]
        tot = int(cnt.sum())
        start = np.repeat(ptr[facets], cnt)
        off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return self.f_tri[start + off], np.repeat(np.arange(len(facets)), cnt)

    def _facets_ok(self, prim, sign, facets):
        """Vectorised test of a batch of facets: vertices within tol and normals agreeing."""
        m = self.m
        t, owner = self._gather_tris(facets)
        fv = m.F[t]
        d = np.abs(prim.dist(m.V[fv.ravel()])).reshape(-1, 3)
        tok = (d <= self.tol).all(1)
        chk = tok & ~self.sliver[t]
        if chk.any():
            dots = np.einsum("ij,ij->i", prim.normal(m.C[t[chk]]), m.N[t[chk]]) * sign
            tok[np.nonzero(chk)[0][dots < self.cos_n]] = False
        return np.bincount(owner[~tok], minlength=len(facets)) == 0

    def _region(self, prim, seed, avail, lazy_cap=500):
        """Facets reachable from the seed over smooth edges that lie on prim. Grows locally (cost ~ region
        size); switches to one whole-mesh evaluation when the region gets large."""
        sign = self._seed_sign(prim, seed)
        ptr, idx = self.adj_smooth
        self._tick += 1
        st, tk = self._stamp, self._tick
        st[seed] = tk
        frontier = np.array([seed], dtype=np.int64)
        parts = []
        total = 0
        first = True
        while len(frontier):
            ok = self._facets_ok(prim, sign, frontier)
            if first:
                if not ok[0]:
                    return None, sign
                first = False
            acc = frontier[ok]
            if not len(acc):
                break
            parts.append(acc)
            total += len(acc)
            if total > lazy_cap:
                return self._region_full(prim, seed, avail, sign), sign
            cnt = ptr[acc + 1] - ptr[acc]
            start = np.repeat(ptr[acc], cnt)
            off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            nb = np.unique(idx[start + off])
            nb = nb[(st[nb] != tk) & avail[nb]]
            st[nb] = tk
            frontier = nb
        return np.sort(np.concatenate(parts)), sign

    def _component(self, seed):
        """Triangles and vertices of the smooth-connected patch containing the seed (cached). A surface
        never crosses a sharp edge, so nothing outside this patch has to be evaluated."""
        if self._comp is None:
            ptr, idx = self.adj_smooth
            src = np.repeat(np.arange(self.nf), np.diff(ptr))
            self._comp = components(self.nf, src, idx)
            self._comp_cache = {}
        c = int(self._comp[seed])
        got = self._comp_cache.get(c)
        if got is None:
            fmask = self._comp == c
            tris = np.nonzero(fmask[self.fid])[0]
            got = (tris, np.unique(self.m.F[tris]), np.nonzero(fmask)[0])
            self._comp_cache[c] = got
        return got

    def _region_full(self, prim, seed, avail, sign):
        m = self.m
        tris, verts, facets = self._component(seed)
        vd = self._vd
        vd[verts] = np.abs(prim.dist(m.V[verts])) <= self.tol
        tok = vd[m.F[tris]].all(1)
        chk = np.nonzero(tok & ~self.sliver[tris])[0]
        if len(chk):
            ct = tris[chk]
            dots = np.einsum("ij,ij->i", prim.normal(m.C[ct]), m.N[ct]) * sign
            tok[chk[dots < self.cos_n]] = False
        okf = self._okf
        okf[facets] = avail[facets]
        okf[self.fid[tris[~tok]]] = False
        R = self._grow(seed, okf, self.adj_smooth)
        okf[facets] = False
        return R
    def _converge(self, prim, seed, avail, kind):
        """Alternate growing and refitting until the region is stable. Returns (prim, R, sign) or None."""
        m = self.m
        R, sign = self._region(prim, seed, avail)
        if R is None:
            return None
        for _ in range(8):
            if len(R) < MIN_FACETS[kind]:
                return None
            P = m.V[np.unique(m.F[self.tris_of(R)])]
            if len(P) < MIN_VERTS[kind]:
                return None
            ad = np.abs(prim.dist(P))
            core = ad <= max(np.quantile(ad, 0.7), 1e-9 * m.diag)   # trimmed fit: ignore bleed onto tangent neighbours
            p2 = pr.refit(prim, P[core] if core.sum() >= MIN_VERTS[kind] else P)
            if p2 is None or not pr.sane(p2, m.diag):
                return None
            R2, sign = self._region(p2, seed, avail)
            if R2 is None:
                return None
            prim = p2
            same = len(R2) == len(R) and np.array_equal(R2, R)
            R = R2
            if same:
                break
        if len(R) < MIN_FACETS[kind]:
            return None
        return prim, R, sign

    def _accept(self, prim, R, kind):
        m = self.m
        P = m.V[np.unique(m.F[self.tris_of(R)])]
        if len(P) < MIN_VERTS[kind]:
            return None
        dev = float(np.abs(prim.dist(P)).max())
        if dev > self.tol:
            return None
        if float(np.abs(pr.fit_plane(P).dist(P)).max()) <= self.tol:
            return None          # flat within tolerance: a plane, not a huge-radius curved surface
        if float(self.fA[R].max()) > 0.7 * float(self.fA[R].sum()):
            return None          # one flat facet dominates: a plane with a few neighbours, not a curved surface
        if kind == "cylinder" and len(np.unique(np.round(prim.angle(P) / 1e-4))) < 4:
            return None          # fewer than 4 distinct rulings cannot define a cylinder
        t = self.tris_of(R)
        t = t[~self.sliver[t]]
        if len(t):
            fv = m.V[m.F[t]]
            mid = np.concatenate([(fv[:, 0] + fv[:, 1]) / 2, (fv[:, 1] + fv[:, 2]) / 2, (fv[:, 2] + fv[:, 0]) / 2, fv.mean(1)])
            sag = np.abs(prim.dist(mid)).reshape(4, -1).max(0)
            fs = np.zeros(self.nf); np.maximum.at(fs, self.fid[t], sag)
            fs = fs[R]
            if fs.max() > max(self.tol, 30.0 * float(np.median(fs))):
                return None      # one facet bulging far more than the rest: not a tessellation of this surface
            if fs.max() > self.sag:
                return None      # the surface would leave the triangles by more than the allowed sag
        if kind == "sphere":
            nn = self.fN[R]
            if float((nn @ nn[np.argmax(self.fA[R])]).min()) > math.cos(math.radians(25.0)):
                return None      # too small a cap to tell a sphere from any smooth surface
        return dev

    def _local(self, kind, seed, avail):
        """Hypothesis from the facets around the seed."""
        m = self.m
        P1 = m.V[np.unique(m.F[self.tris_of([seed])])]
        tried = set()
        for major, depth in DEPTHS[kind]:
            H = self._ring(seed, depth, avail, major=major)
            key = tuple(sorted(H))
            if len(H) < MIN_FACETS[kind] or key in tried:
                continue
            tried.add(key)
            t = self.tris_of(H)
            t = t[~self.sliver[t]]
            if len(t) < 3:
                continue
            P = m.V[np.unique(m.F[t])]
            Hn = np.array([k for k in H if self.fA[k] > 0], dtype=np.int64)
            prim = pr.HYP[kind](self.fC[Hn], self.fN[Hn], self.fA[Hn], P)
            if prim is None:
                continue
            if kind != "torus":
                if float(np.abs(prim.dist(P1)).max()) > 8 * self.tol:
                    continue     # hopeless: skip the expensive refinement
                prim = pr.refit(prim, P) or prim
            if not pr.sane(prim, m.diag):
                continue
            res = self._converge(prim, seed, avail, kind)
            if res is None:
                continue
            prim, R, sign = res
            sp, si = self.adj_smooth
            nb = si[sp[seed]:sp[seed + 1]]
            ww = self.adj_smooth_w[sp[seed]:sp[seed + 1]]
            use = avail[nb]
            if ww[use & np.isin(nb, R)].sum() < 0.8 * ww[use].sum():
                continue         # a band that leaves out the seed's main neighbours is not a real surface
            dev = self._accept(prim, R, kind)
            if dev is None:
                continue
            return prim, R, sign, dev, float(self.fA[R].sum())
        return None

    def _torus_from_cylinder(self, cyl, t):
        """Initial torus for a pipe-like region found as a short cylinder: bend the axis through 3 chunks."""
        m = self.m
        h = (m.C[t] - cyl.p) @ cyl.a
        q = np.quantile(h, [1 / 3, 2 / 3])
        pts = []
        for lo, hi in ((-np.inf, q[0]), (q[0], q[1]), (q[1], np.inf)):
            s = t[(h >= lo) & (h <= hi)]
            if len(s) < 4:
                return None
            P = m.V[np.unique(m.F[s])]
            c = pr.hyp_cylinder(m.C[s], m.N[s], m.area[s], P)
            if c is None:
                return None
            c = pr.refit(c, P) or c
            g = P.mean(0)
            pts.append(c.p + ((g - c.p) @ c.a) * c.a)
        a, b, c = pts
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-14:
            return None
        n = n / ln
        e1 = pr.unit(b - a)
        e2 = np.cross(n, e1)
        fit = pr.circle2d(np.array([[0.0, 0.0], [(b - a) @ e1, (b - a) @ e2], [(c - a) @ e1, (c - a) @ e2]]))
        if fit is None:
            return None
        c2, R = fit
        if R <= 1.02 * cyl.r:
            return None
        return pr.Torus(a + c2[0] * e1 + c2[1] * e2, n, R, cyl.r)

    def _escalate(self, best, seed, avail):
        """Try higher-order surfaces fitted to the region found so far; keep whichever covers more area."""
        m = self.m
        for _ in range(4):
            prim, R, sign, dev, area = best
            t = self.tris_of(R)
            t = t[~self.sliver[t]]
            P = m.V[np.unique(m.F[t])]
            cands = []
            for kind in KINDS:
                if KIND_ORDER[kind] <= KIND_ORDER[prim.kind]:
                    continue
                if len(R) < MIN_FACETS[kind] or len(P) < MIN_VERTS[kind]:
                    continue
                inits = []
                h0 = pr.HYP[kind](self.fC[R], self.fN[R], self.fA[R], P)
                if h0 is not None:
                    inits.append(h0)
                if kind == "torus" and prim.kind == "cylinder":
                    h1 = self._torus_from_cylinder(prim, t)
                    if h1 is not None:
                        inits.append(h1)
                got = None
                for h0 in inits:
                    p2 = pr.refit(h0, P)
                    if p2 is None or not pr.sane(p2, m.diag):
                        continue
                    if float(np.abs(p2.dist(P)).max()) > self.tol:
                        continue
                    res = self._converge(p2, seed, avail, kind)
                    if res is None:
                        continue
                    p3, R3, s3 = res
                    d3 = self._accept(p3, R3, kind)
                    if d3 is None:
                        continue
                    a3 = float(self.fA[R3].sum())
                    if got is None or a3 > got[4]:
                        got = (p3, R3, s3, d3, a3)
                if got is not None:
                    cands.append(got)
            if not cands:
                return best
            top = max(cands, key=lambda c: c[4])
            if top[4] <= area * 1.05:
                return best
            best = top
        return best

    def _best_at(self, seed, avail):
        best = None
        for kind in KINDS:
            res = self._local(kind, seed, avail)
            if res is not None and (best is None or res[4] > best[4] * 1.02):
                best = res
        if best is None:
            return None
        return self._escalate(best, seed, avail)

    def _try_seed(self, seed, avail):
        """Best surface through the seed. A result is only kept if seeds inside it cannot do better, which
        stops a poorly placed seed from carving a fragment out of a larger surface."""
        best = self._best_at(seed, avail)
        if best is None:
            return None
        probed = {seed}
        for _ in range(3):
            R = best[1]
            cen = (self.fC[R] * self.fA[R][:, None]).sum(0) / max(self.fA[R].sum(), 1e-300)
            cands = [int(R[np.argmin(np.linalg.norm(self.fC[R] - cen, axis=1))]), int(R[np.argmax(self.fA[R])])]
            improved = False
            for s in cands:
                if s in probed:
                    continue
                probed.add(s)
                res = self._best_at(s, avail)
                if res is not None and res[4] > best[4] * 1.05:
                    best = res
                    improved = True
                    break
            if not improved:
                break
        return best
    # ------------------------------------------------------------------ main
    def _flat_patch(self, seed, avail):
        """Facets reachable from `seed` that are truly coplanar with it: normals within half a degree and
        corners within a fifth of the tolerance of its plane. (Deliberately much stricter than the plane
        merging below: the facets of a gently curved surface must not count as flat here.)"""
        m = self.m
        ptr, idx = self.adj_all
        cos_p = math.cos(math.radians(0.5))
        lim = 0.2 * self.tol
        n0, c0 = self.fN[seed], self.fC[seed]
        if not np.isfinite(n0).all() or np.linalg.norm(n0) < 0.5:
            return [seed]
        self._tick += 1
        st, tk = self._stamp, self._tick
        st[seed] = tk
        stack, R = [seed], [seed]
        while stack:
            a = stack.pop()
            for b in idx[ptr[a]:ptr[a + 1]]:
                b = int(b)
                if st[b] == tk or not avail[b]:
                    continue
                st[b] = tk
                if self.fN[b] @ n0 < cos_p:
                    continue
                tb = self.f_tri[self.f_ptr[b]:self.f_ptr[b + 1]]
                if np.abs((m.V[m.F[tb]].reshape(-1, 3) - c0) @ n0).max() > lim:
                    continue
                stack.append(b)
                R.append(b)
        return R

    def run(self, curved=True):
        """curved=False is the safe mode: no surface fitting at all, one planar region per coplanar facet."""
        m = self.m
        nf = self.nf
        avail = np.ones(nf, bool)
        ptr, _ = self.adj_smooth
        nsm = np.diff(ptr)
        regions = []
        order = np.argsort(-self.fA, kind="stable")
        done_area = 0.0
        t_start = time.time()
        fails = 0
        flat = np.zeros(nf, bool)           # facets of a flat patch on which a curved fit already failed
        timed_out = False
        for seed in order:
            seed = int(seed)
            if not curved:
                break
            if not avail[seed] or nsm[seed] < 2 or flat[seed]:
                continue
            if self.max_seconds is not None and time.time() - t_start > self.max_seconds:
                self.log("  sure siniri (%.0f sn) doldu: kalan bolgeler duz faset olarak birakildi" % self.max_seconds)
                timed_out = True
                break
            best = self._try_seed(seed, avail)
            if best is None:
                # No curved surface starts here. The facets lying in this one's plane would only repeat the
                # same failed search (a flat face triangulated as a fan has hundreds of them), so they are
                # not tried again; facets of a curved surface next to it are not in that plane and still are.
                patch = self._flat_patch(seed, avail)
                if len(patch) >= 3:
                    flat[patch] = True
                continue
            prim, R, sign, dev, a = best
            avail[R] = False
            regions.append(Region(prim, self.tris_of(R), sign, dev))
            done_area += a
        self.log("  egri yuzey bolgesi: %d (alanin %%%.1f'i)" % (len(regions), 100 * done_area / max(self.fA.sum(), 1e-300)))
        # planes: merge leftover facets that are coplanar within the tolerance
        ptr, idx = self.adj_all
        cos_p = math.cos(math.radians(3.0))
        tol = self.tol
        if timed_out:
            # What is left may be curved surface that was never looked at. Merging its facets into planes
            # "within the tolerance" gives overlapping strips that cannot be built; only facets that are
            # truly coplanar are merged then, the rest stay as they are.
            cos_p = math.cos(math.radians(0.5))
            tol = 0.2 * self.tol
        for seed in order:
            seed = int(seed)
            if not avail[seed]:
                continue
            n0, c0 = self.fN[seed], self.fC[seed]
            if not np.isfinite(n0).all() or np.linalg.norm(n0) < 0.5:
                # degenerate facet: own region
                avail[seed] = False
                t = self.tris_of([seed])
                regions.append(Region(pr.Plane(c0, np.array([0, 0, 1.0])), t, 1.0, 0.0))
                continue
            self._tick += 1
            st, tk = self._stamp, self._tick
            st[seed] = tk
            stack = [seed]
            R = [seed]
            while stack:
                a = stack.pop()
                for b in idx[ptr[a]:ptr[a + 1]]:
                    b = int(b)
                    if st[b] == tk or not avail[b]:
                        continue
                    st[b] = tk
                    if not curved or self.fN[b] @ n0 < cos_p:
                        continue
                    tb = self.f_tri[self.f_ptr[b]:self.f_ptr[b + 1]]
                    if np.abs((m.V[m.F[tb]].reshape(-1, 3) - c0) @ n0).max() > tol:
                        continue
                    stack.append(b)
                    R.append(b)
            t = self.tris_of(R)
            P = m.V[np.unique(m.F[t])]
            prim = pr.Plane(c0, n0)
            if len(R) > 1:
                p2 = pr.fit_plane(P)
                if p2.n @ n0 < 0:
                    p2 = pr.Plane(p2.p, -p2.n)
                if np.abs(p2.dist(P)).max() <= np.abs(prim.dist(P)).max():
                    prim = p2
            avail[R] = False
            regions.append(Region(prim, t, 1.0, float(np.abs(prim.dist(P)).max())))
        return regions


def relax_boundaries(seg, regions, passes=12):
    """Move facets across region boundaries to whichever neighbouring surface fits them clearly better.
    Growth stops where the tolerance runs out, which is slightly past a tangent junction; this puts the
    boundary back on the true junction so that edges come out as clean lines and circles."""
    m = seg.m
    tol = seg.tol
    freg = np.full(seg.nf, -1, np.int64)
    for k, r in enumerate(regions):
        freg[seg.fid[r.tris]] = k
    ptr, idx = seg.adj_all
    fverts = {}

    def fit(f, k):
        v = fverts.get(f)
        if v is None:
            t = seg.f_tri[seg.f_ptr[f]:seg.f_ptr[f + 1]]
            v = (np.unique(m.F[t]), t[~seg.sliver[t]])
            fverts[f] = v
        prim = regions[k].prim
        d = float(np.abs(prim.dist(m.V[v[0]])).max())
        if d > tol:
            return None
        if len(v[1]):
            dots = np.einsum("ij,ij->i", prim.normal(m.C[v[1]]), m.N[v[1]]) * regions[k].sign
            if dots.min() < seg.cos_n:
                return None
            if prim.kind != "plane":
                fv = m.V[m.F[v[1]]]
                mid = np.concatenate([(fv[:, 0] + fv[:, 1]) / 2, (fv[:, 1] + fv[:, 2]) / 2, (fv[:, 2] + fv[:, 0]) / 2, fv.mean(1)])
                if float(np.abs(prim.dist(mid)).max()) > seg.sag:
                    return None      # the surface would bulge away from this flat facet
        return d

    floor = 1e-7 * max(m.diag, 1e-9)
    moved_total = 0
    for _ in range(passes):
        moved = 0
        src = np.repeat(np.arange(seg.nf), np.diff(ptr))
        cross = freg[src] != freg[idx]
        cand = np.unique(src[cross])
        for f in cand.tolist():
            k0 = int(freg[f])
            d0 = fit(f, k0)
            best_k, best_d = k0, d0 if d0 is not None else np.inf
            for g in idx[ptr[f]:ptr[f + 1]].tolist():
                k1 = int(freg[g])
                if k1 == k0 or k1 == best_k:
                    continue
                d1 = fit(f, k1)
                if d1 is not None and d1 < 0.5 * best_d - floor:
                    best_k, best_d = k1, d1
            if best_k != k0:
                freg[f] = best_k
                moved += 1
        moved_total += moved
        if not moved:
            break
    if moved_total:
        tri_reg = freg[seg.fid]
        order = np.argsort(tri_reg, kind="stable")
        cuts = np.r_[0, np.cumsum(np.bincount(tri_reg, minlength=len(regions)))]
        out = []
        for k, r in enumerate(regions):
            t = order[cuts[k]:cuts[k + 1]]
            if len(t):
                r.tris = t
                out.append(r)
        regions = out
    return regions, moved_total


def absorb_slivers(seg, regions, passes=6):
    """Needle-thin triangles cannot carry a face of their own (their plane is undefined). A region made only
    of such triangles is merged into the largest neighbour whose surface it lies on (within the tolerance;
    failing that, the closest one within five tolerances). A needle that fits no neighbour stays."""
    m = seg.m
    edge = m.V[m.F[:, [1, 2, 0]]] - m.V[m.F]
    longest = np.linalg.norm(edge, axis=2).max(1)
    # the same width below which the builder would straighten the boundary and leave the face with no area
    thin = 2 * m.area / np.maximum(longest, 1e-300) < 0.1 * seg.tol
    if not thin.any():
        return regions, 0
    ptr, idx = seg.adj_all
    merged = 0
    for _ in range(passes):
        freg = np.full(seg.nf, -1, np.int64)
        for k, r in enumerate(regions):
            freg[seg.fid[r.tris]] = k
        areas = np.array([m.area[r.tris].sum() for r in regions])
        is_thin = np.array([bool(thin[r.tris].all()) for r in regions])
        if not is_thin.any():
            break
        target = {}
        for k in np.nonzero(is_thin)[0].tolist():
            fs = np.unique(seg.fid[regions[k].tris])
            cnt = ptr[fs + 1] - ptr[fs]
            start = np.repeat(ptr[fs], cnt)
            off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            nb = np.unique(freg[idx[start + off]])
            nb = nb[(nb != k) & (nb >= 0)]
            nb = nb[~is_thin[nb]] if len(nb) else nb
            if len(nb):
                # the neighbour the needle lies on, not simply the largest: a needle standing upright in a
                # wall has its ends on two different faces (top and floor), and joining it to either of them
                # would make those two touch
                P = m.V[np.unique(m.F[regions[k].tris])]
                dq = np.array([float(np.abs(regions[int(q)].prim.dist(P)).max()) for q in nb])
                fits = dq <= seg.tol
                if fits.any():
                    cand = nb[fits]
                    target[k] = int(cand[np.argmax(areas[cand])])
                elif dq.min() <= 5.0 * seg.tol:
                    target[k] = int(nb[np.argmin(dq)])
        if not target:
            break
        for k, j in target.items():
            regions[j].tris = np.concatenate([regions[j].tris, regions[k].tris])
        regions = [r for k, r in enumerate(regions) if k not in target]
        merged += len(target)
    return regions, merged


def absorb_specks(seg, regions, passes=4):
    """A speck (a handful of leftover triangles) whose every corner already lies on a neighbouring surface
    within the tolerance belongs to that surface; only an unreliable normal kept it apart. Left alone it
    becomes a needle face touching its neighbour's border at a point, which breaks that neighbour."""
    m = seg.m
    tol = seg.tol
    total = float(m.area.sum())
    ptr, idx = seg.adj_all
    merged = 0
    for _ in range(passes):
        freg = np.full(seg.nf, -1, np.int64)
        for k, r in enumerate(regions):
            freg[seg.fid[r.tris]] = k
        areas = np.array([m.area[r.tris].sum() for r in regions])
        target = {}
        taken = set()
        for k, r in enumerate(regions):
            if len(r.tris) > 24 and areas[k] > 1e-4 * total:
                continue
            fs = np.unique(seg.fid[r.tris])
            cnt = ptr[fs + 1] - ptr[fs]
            start = np.repeat(ptr[fs], cnt)
            off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            nb = np.unique(freg[idx[start + off]])
            nb = [int(q) for q in nb if q != k and q >= 0 and q not in target and areas[q] > 20 * areas[k]]
            if not nb:
                continue
            P = m.V[np.unique(m.F[r.tris])]
            best = None
            for q in sorted(nb, key=lambda q: -areas[q]):
                if float(np.abs(regions[q].prim.dist(P)).max()) <= tol:
                    best = q
                    break
            if best is not None and k not in taken:
                target[k] = best
                taken.add(best)
        if not target:
            break
        for k, j in target.items():
            regions[j].tris = np.concatenate([regions[j].tris, regions[k].tris])
        regions = [r for k, r in enumerate(regions) if k not in target]
        merged += len(target)
    return regions, merged


def split_connected(mesh, regions):
    """Make every region edge-connected; returns (rid per triangle, list of regions)."""
    nF = len(mesh.F)
    rid = np.full(nF, -1, np.int64)
    for k, r in enumerate(regions):
        rid[r.tris] = k
    h = np.nonzero(mesh.twin >= 0)[0]
    f, g = h // 3, mesh.twin[h] // 3
    same = rid[f] == rid[g]
    lab = components(nF, f[same], g[same])
    out = []
    new = np.full(nF, -1, np.int64)
    order = np.argsort(lab, kind="stable")
    cuts = np.r_[0, np.cumsum(np.bincount(lab))]
    for k in range(len(cuts) - 1):
        t = order[cuts[k]:cuts[k + 1]]
        src = regions[rid[t[0]]]
        new[t] = len(out)
        out.append(Region(src.prim, t, src.sign, src.dev, src.ucut, src.vcut, src.cube, src.band))
    return new, out
