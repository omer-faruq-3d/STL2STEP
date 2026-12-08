"""STL reading (3MF: see threemf.py), vertex welding and half-edge connectivity (numpy only)."""
import re
import struct
import numpy as np


def read_stl(path):
    """Return triangles as an (n, 3, 3) float64 array. Handles binary and ASCII STL."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if n > 0 and len(data) == 84 + 50 * n:
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            arr = np.frombuffer(data, dtype=dt, count=n, offset=84)
            return arr["v"].astype(np.float64)
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    if not nums:
        raise ValueError("STL dosyasi okunamadi (ne ikili ne de ASCII bicimde ucgen bulundu)")
    return np.array(nums, dtype=np.float64).reshape(-1, 3, 3)


def weld(tris):
    """Merge identical vertices; drop degenerate and duplicate triangles. Returns (V, F)."""
    pts = tris.reshape(-1, 3)
    lo = pts.min(0)
    diag = float(np.linalg.norm(pts.max(0) - lo))
    eps = max(diag * 1e-7, 1e-12)
    q = np.round((pts - lo) / eps).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    V = pts[idx]
    F = inv.reshape(-1, 3)
    good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = F[good]
    # duplicate triangles (same vertex set)
    key = np.sort(F, axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    F = F[np.sort(first)]
    return V, F


def components(n, ei, ej):
    """Connected-component label (0..k-1) for n nodes joined by edges (ei, ej). Vectorised union-find."""
    parent = np.arange(n, dtype=np.int64)
    ei = np.asarray(ei, dtype=np.int64)
    ej = np.asarray(ej, dtype=np.int64)
    if len(ei):
        while True:
            pi, pj = parent[ei], parent[ej]
            m = pi != pj
            if not m.any():
                break
            lo = np.minimum(pi[m], pj[m])
            hi = np.maximum(pi[m], pj[m])
            np.minimum.at(parent, hi, lo)
            while True:
                gp = parent[parent]
                if np.array_equal(gp, parent):
                    break
                parent = gp
    _, lab = np.unique(parent, return_inverse=True)
    return lab


class Mesh:
    """Indexed triangle mesh with half-edge twins. Half-edge h = 3*f + k runs F[f, k] -> F[f, (k+1) % 3]."""

    def __init__(self, V, F):
        self.V = np.ascontiguousarray(V, dtype=np.float64)
        self.F = np.ascontiguousarray(F, dtype=np.int64)
        self._build()

    def _build(self):
        V, F = self.V, self.F
        nV = len(V)
        a = F.ravel()
        b = F[:, [1, 2, 0]].ravel()
        self.he_a, self.he_b = a, b
        key = a * nV + b
        rkey = b * nV + a
        order = np.argsort(key, kind="stable")
        ks = key[order]
        pos = np.minimum(np.searchsorted(ks, rkey), len(ks) - 1)
        hit = ks[pos] == rkey
        twin = np.where(hit, order[pos], -1)
        # An edge must be shared by exactly two triangles running in opposite directions. Anything else
        # (three or more triangles on an edge, flipped neighbours) is treated as an open boundary, so
        # the rest of the pipeline only ever sees a manifold surface, possibly with holes.
        ukey = np.minimum(a, b) * nV + np.maximum(a, b)
        _, uinv, ucnt = np.unique(ukey, return_inverse=True, return_counts=True)
        twin = np.where(ucnt[uinv] == 2, twin, -1)
        has = twin >= 0
        idx = np.nonzero(has)[0]
        twin[idx[twin[twin[idx]] != idx]] = -1
        has = twin >= 0
        self.twin = twin
        self.nonmanifold_edges = int((ucnt > 2).sum())
        self.manifold = self.nonmanifold_edges == 0
        self.closed = bool(has.all())
        cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        dbl = np.linalg.norm(cr, axis=1)
        self.area = 0.5 * dbl
        with np.errstate(invalid="ignore", divide="ignore"):
            self.N = np.where(dbl[:, None] > 0, cr / dbl[:, None], 0.0)
        self.C = V[F].mean(1)
        self.diag = float(np.linalg.norm(V.max(0) - V.min(0))) if len(V) else 0.0

    def volume(self):
        V, F = self.V, self.F
        return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)

    def split_bodies(self):
        """List of Mesh objects, one per edge-connected component."""
        h = np.nonzero(self.twin >= 0)[0]
        lab = components(len(self.F), h // 3, self.twin[h] // 3)
        out = []
        for k in range(lab.max() + 1 if len(lab) else 0):
            F = self.F[lab == k]
            used, inv = np.unique(F, return_inverse=True)
            out.append(Mesh(self.V[used], inv.reshape(-1, 3)))
        out.sort(key=lambda m: -len(m.F))
        return out


def repair_caps(mesh, eps, passes=12):
    """Remove 'cap' triangles: three corners on (almost) one line, the middle one lying on the long edge.
    They enclose no area, but leave a back-and-forth whisker in the outline of whatever face they end up in.
    The triangle on the other side of the long edge is split at the middle corner instead, so the surface is
    unchanged to within the cap's height (< eps). Returns (mesh, number repaired)."""
    V = mesh.V
    F = mesh.F.copy()
    fixed = 0
    for _ in range(passes):
        P = V[F]
        e = np.stack([np.linalg.norm(P[:, 1] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 1], axis=1),
                      np.linalg.norm(P[:, 0] - P[:, 2], axis=1)], axis=1)
        area2 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        longest = e.max(1)
        alt = area2 / np.maximum(longest, 1e-300)
        bad = np.nonzero((alt < eps) & (e.min(1) > eps))[0]      # caps only; needles (a very short edge) are left
        if not len(bad):
            break
        nV = len(V)
        owner = {}
        for fi, (a, b, c) in enumerate(F.tolist()):
            owner[a * nV + b] = fi
            owner[b * nV + c] = fi
            owner[c * nV + a] = fi
        dead = np.zeros(len(F), bool)
        touched = np.zeros(len(F), bool)
        new = []
        for fi in bad.tolist():
            if touched[fi]:
                continue
            k = int(np.argmax(e[fi]))                 # long edge runs F[fi, k] -> F[fi, k+1]
            p, q, mid = int(F[fi, k]), int(F[fi, (k + 1) % 3]), int(F[fi, (k + 2) % 3])
            gi = owner.get(q * nV + p)
            if gi is None:
                dead[fi] = touched[fi] = True          # on an open border: the cap can simply go
                fixed += 1
                continue
            if touched[gi] or gi == fi:
                continue
            g = F[gi].tolist()
            d = [x for x in g if x != p and x != q]
            if len(d) != 1:
                continue
            d = d[0]
            dead[fi] = dead[gi] = touched[fi] = touched[gi] = True
            new.append((q, mid, d))
            new.append((mid, p, d))
            fixed += 1
        if not dead.any():
            break
        F = np.vstack([F[~dead], np.array(new, dtype=np.int64).reshape(-1, 3)])
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if not fixed:
        return mesh, 0
    used, inv = np.unique(F, return_inverse=True)
    return Mesh(V[used], inv.reshape(-1, 3)), fixed


def is_3mf(path):
    """A 3MF package: by its extension, or (for any other name than *.stl) by being a ZIP archive."""
    low = path.lower()
    if low.endswith(".3mf"):
        return True
    if low.endswith(".stl"):
        return False
    import zipfile
    return zipfile.is_zipfile(path)


def load(path):
    """Mesh of an STL or 3MF file. `note` on the result says what was read, for the log."""
    if not is_3mf(path):
        V, F = weld(read_stl(path))
        mesh = Mesh(V, F)
        mesh.note = "STL okundu"
        return mesh
    from .threemf import read_3mf
    parts, notes = read_3mf(path)
    # every placed object is welded on its own: objects that merely touch stay separate bodies
    Vs, Fs, n = [], [], 0
    for tris in parts:
        V, F = weld(tris)
        if len(F):
            Vs.append(V)
            Fs.append(F + n)
            n += len(V)
    if not Fs:
        raise ValueError("3MF dosyasinda alani olan ucgen bulunamadi")
    mesh = Mesh(np.vstack(Vs), np.vstack(Fs))
    mesh.note = "3MF okundu (%d nesne%s)" % (len(Fs), ", %d yardimci hacim atlandi" % notes["skipped"] if notes["skipped"] else "")
    return mesh
