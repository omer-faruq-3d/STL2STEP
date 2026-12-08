"""STL -> STEP pipeline: load, (optionally) merge bodies, recognise surfaces, build solids, write STEP."""
import os
import time
import numpy as np

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopLoc import TopLoc_Location
from OCP.BRepTools import BRepTools
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.TopAbs import TopAbs_OUT
from OCP.gp import gp_Pnt
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus
from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Face
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_SOLID, TopAbs_WIRE
from OCP.ShapeAnalysis import ShapeAnalysis_Wire
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs, STEPControl_Reader
from OCP.Interface import Interface_Static
from OCP.IFSelect import IFSelect_RetDone

from . import mesh as M
from . import prims as pr
from .segment import Segmenter, Region, split_connected, relax_boundaries, absorb_slivers, absorb_specks
from .brep import Builder, prepare, face_ok, _split_by

KIND_TR = {"plane": "duzlem", "cylinder": "silindir", "cone": "koni", "sphere": "kure", "torus": "torus",
           "other": "diger"}
_GA = {GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder", GeomAbs_Cone: "cone", GeomAbs_Sphere: "sphere",
       GeomAbs_Torus: "torus"}


class Options:
    def __init__(self, tol=0.01, merge=True, gap=0.0, smooth_deg=32.0, unify=True, max_seconds=600.0, sag=None):
        self.max_seconds = max_seconds
        self.sag = sag            # None/0 = automatic (0.2 % of the part size)
        # v2 idealisation (off by default): snap near-parallel / coaxial / equal / coplanar surfaces
        self.ideal = False
        self.ideal_angle = 0.5    # degrees
        self.ideal_dist = 0.05    # mm: no triangle corner may move further than this
        self.ideal_round = True   # round radii to tidy values when that fits
        self.ai = False           # ask the configured AI service about borderline idealisation changes
        self.tol = float(tol)
        self.merge = bool(merge)
        self.gap = float(gap)
        self.smooth_deg = float(smooth_deg)
        self.unify = bool(unify)


def _explore(shape, kind):
    ex = TopExp_Explorer(shape, kind)
    while ex.More():
        yield ex.Current()
        ex.Next()


def face_kinds(shape):
    out = {}
    for f in _explore(shape, TopAbs_FACE):
        k = _GA.get(BRepAdaptor_Surface(TopoDS.Face(f)).GetType(), "other")
        out[k] = out.get(k, 0) + 1
    return out


def shape_volume(shape):
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


def shape_area(shape):
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return g.Mass()


def _pcurve_gap(F):
    """Largest distance between a face's 3D edges and the image of their parameter curves on its surface."""
    worst = 0.0
    try:
        sf = BRepAdaptor_Surface(F)
        for e in _explore(F, TopAbs_EDGE):
            e = TopoDS.Edge(e)
            if BRep_Tool.Degenerated_s(e):
                continue
            ad = BRepAdaptor_Curve(e)
            c2 = BRepAdaptor_Curve2d(e, F)
            for k in range(9):
                t = ad.FirstParameter() + (ad.LastParameter() - ad.FirstParameter()) * k / 8.0
                q = c2.Value(t)
                worst = max(worst, sf.Value(q.X(), q.Y()).Distance(ad.Value(t)))
    except Exception:
        return float("inf")
    return worst


def _face_report(F):
    """Debugging aid: what exactly does the validity check dislike about a face?"""
    from OCP.BRepCheck import BRepCheck_Face, BRepCheck_Wire
    out = []
    try:
        bf = BRepCheck_Face(F)
        out.append("teller: kesisme %s | sinif %s | yon %s" % (
            bf.IntersectWires(False).name[10:], bf.ClassifyWires(False).name[10:], bf.OrientationOfWires(False).name[10:]))
        sf = BRepAdaptor_Surface(F)
        out.append("yuzey uv: u %.4f..%.4f v %.4f..%.4f" % (sf.FirstUParameter(), sf.LastUParameter(), sf.FirstVParameter(), sf.LastVParameter()))
        an = BRepCheck_Analyzer(F)
        for w in _explore(F, TopAbs_WIRE):
            W = TopoDS.Wire(w)
            kinds, lo, hi, badv, bade = {}, [1e300, 1e300], [-1e300, -1e300], 0, 0
            for e in _explore(W, TopAbs_EDGE):
                e = TopoDS.Edge(e)
                k = BRepAdaptor_Curve(e).GetType().name[8:]
                kinds[k] = kinds.get(k, 0) + 1
                if not an.IsValid(e):
                    bade += 1
                c2 = BRepAdaptor_Curve2d(e, F)
                for i in range(5):
                    q = c2.Value(c2.FirstParameter() + (c2.LastParameter() - c2.FirstParameter()) * i / 4.0)
                    lo = [min(lo[0], q.X()), min(lo[1], q.Y())]
                    hi = [max(hi[0], q.X()), max(hi[1], q.Y())]
            sa = ShapeAnalysis_Wire(W, F, 1e-6)
            bw = BRepCheck_Wire(W)
            try:
                wd = sa.WireData()
                ne = wd.NbEdges()

                def desc(i):
                    ad = BRepAdaptor_Curve(wd.Edge(i))
                    g = GProp_GProps()
                    BRepGProp.LinearProperties_s(wd.Edge(i), g)
                    a_, b_ = ad.Value(ad.FirstParameter()), ad.Value(ad.LastParameter())
                    return "%d:%s L=%.4f (%.3f,%.3f,%.3f)>(%.3f,%.3f,%.3f)" % (
                        i, ad.GetType().name[8:], g.Mass(), a_.X(), a_.Y(), a_.Z(), b_.X(), b_.Y(), b_.Z())
                for i in range(1, ne + 1):
                    if sa.CheckSelfIntersectingEdge(i):
                        out.append("   kenar kendini kesiyor  %s" % desc(i))
                    if ne > 1 and sa.CheckIntersectingEdges(i):
                        out.append("   komsu kenarlar kesisiyor  %s  ||  %s" % (desc(i), desc(i % ne + 1)))
                    for j in range(i + 2, ne + 1):
                        if (i == 1 and j == ne) or ne > 60:
                            continue
                        if sa.CheckIntersectingEdges(i, j):
                            out.append("   uzak kenarlar kesisiyor  %s  ||  %s" % (desc(i), desc(j)))
            except Exception as e:
                out.append("   kenar dokumu alinamadi: %s" % e)
            try:
                from OCP.TopoDS import TopoDS_Edge
                e1_, e2_ = TopoDS_Edge(), TopoDS_Edge()
                st = bw.SelfIntersect(F, e1_, e2_, False)
                out.append("   BRepCheck tel: kapali2d %s | yon %s | kendini kesme %s" % (
                    bw.Closed2d(F, False).name[10:], bw.Orientation(F, False).name[10:], st.name[10:]))
                for e_ in (e1_, e2_):
                    if not e_.IsNull():
                        ad = BRepAdaptor_Curve(e_)
                        a_, b_ = ad.Value(ad.FirstParameter()), ad.Value(ad.LastParameter())
                        c2 = BRepAdaptor_Curve2d(e_, F)
                        q1, q2 = c2.Value(c2.FirstParameter()), c2.Value(c2.LastParameter())
                        out.append("      %s (%.3f,%.3f,%.3f)>(%.3f,%.3f,%.3f) uv (%.4f,%.4f)>(%.4f,%.4f)" % (
                            ad.GetType().name[8:], a_.X(), a_.Y(), a_.Z(), b_.X(), b_.Y(), b_.Z(), q1.X(), q1.Y(), q2.X(), q2.Y()))
            except Exception as e:
                out.append("   BRepCheck dokumu alinamadi: %s" % e)
            out.append("tel: %s | uv u %.4f..%.4f v %.4f..%.4f | gecersiz kenar %d | kendini kesme (SA) %s | kapali %s | BRepCheck tel gecerli %s" % (
                kinds, lo[0], hi[0], lo[1], hi[1], bade, sa.CheckSelfIntersection(), bw.Closed(False).name[10:], an.IsValid(W)))
    except Exception as e:
        out.append("rapor alinamadi: %s" % e)
    return out


def _survives_step(F, defl):
    """Write one face to STEP, read it back: is it still a valid face that can be triangulated, with the
    same area?"""
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".step", prefix="stl2step_")
    os.close(fd)
    try:
        a0 = shape_area(F)
        write_step([F], path)
        rd = STEPControl_Reader()
        if rd.ReadFile(path) != IFSelect_RetDone:
            return False
        rd.TransferRoots()
        back = rd.OneShape()
        faces = list(_explore(back, TopAbs_FACE))
        if len(faces) != 1 or not BRepCheck_Analyzer(back).IsValid():
            return False
        F2 = TopoDS.Face(faces[0])
        return abs(shape_area(F2) - a0) <= 0.01 * abs(a0) + 1e-12 and _meshable(F2, defl) and not _self_intersecting(F2)
    except Exception:
        return False
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _self_intersecting(F):
    """True if a boundary loop of the face crosses itself in the surface's parameter space. Such a face
    can pass the validity check in memory and still fail to display after a STEP round trip."""
    try:
        for w in _explore(F, TopAbs_WIRE):
            if ShapeAnalysis_Wire(TopoDS.Wire(w), F, 1e-6).CheckSelfIntersection():
                return True
    except Exception:
        return True
    return False


def _covers(F, mesh, tris, prim=None, band=0.0, samples=48):
    """True if the face really covers its triangles: their centres must fall inside the trimmed face.
    Catches a face trimmed the wrong way (a missing chunk, or a hole filled in) however small."""
    try:
        t = np.asarray(tris)
        big = t[np.argsort(-mesh.area[t])[:8]]
        step = max(1, len(t) // samples)
        pick = np.unique(np.r_[big, t[::step]])
        pick = pick[mesh.area[pick] > 0]
        # points within and of the outline count as on it: the outline may have shifted by that much
        tol = max(1e-6 * mesh.diag, 1e-7, band)
        out = 0
        pts = mesh.C[pick]
        if prim is not None:
            pts = prim.project(pts)       # an idealised surface no longer passes exactly through the mesh
        for c in pts:
            cls = BRepClass_FaceClassifier(F, gp_Pnt(float(c[0]), float(c[1]), float(c[2])), tol)
            if cls.State() == TopAbs_OUT:
                out += 1
        return out <= 0.03 * len(pick)
    except Exception:
        return True


def _meshable(F, defl):
    """True if the face can be triangulated and the triangles cover about the face's own area."""
    try:
        a = shape_area(F)
        BRepMesh_IncrementalMesh(F, defl, False, 0.2, False)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(F, loc)
        if tri is None or tri.NbTriangles() == 0:
            return False
        P = np.array([[p.X(), p.Y(), p.Z()] for p in (tri.Node(i) for i in range(1, tri.NbNodes() + 1))])
        T = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
        at = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum()
        return abs(a) > 0 and 0.85 <= at / abs(a) <= 1.15
    except Exception:
        return False
    finally:
        # leave no test triangulation behind: OpenCascade would later check the edges against it
        try:
            BRepTools.Clean_s(F)
        except Exception:
            pass


def _demote(seg, regions, bad):
    """Replace regions by one planar region per tight facet (always buildable, zero deviation)."""
    out = []
    for k, r in enumerate(regions):
        if k not in bad and r.prim is not None:
            out.append(r)
            continue
        f = seg.fid[r.tris]
        for fk in np.unique(f):
            n = seg.fN[fk]
            if np.linalg.norm(n) < 0.5:
                n = np.array([0.0, 0.0, 1.0])
            out.append(Region(pr.Plane(seg.fC[fk], n), r.tris[f == fk], 1.0, 0.0))
    return out


def _plausible(mesh, shape, valid, unbuilt=0):
    """Independent sanity check of a finished body against its triangles (area, and volume if closed)."""
    if unbuilt:
        return False, "%d yuz kurulamadi (yuzeyde delik kalir)" % unbuilt
    try:
        am, a_s = float(mesh.area.sum()), shape_area(shape)
        # an open surface has no volume to cross-check, so its area must match much more closely
        lo, hi = (0.85, 1.25) if mesh.closed else (0.985, 1.25)
        if not (lo * am <= a_s <= hi * am):
            return False, "alan %.4g, ucgenlerde %.4g" % (a_s, am)
        if mesh.closed:
            vm, vs = mesh.volume(), shape_volume(shape)
            if abs(vs - vm) > 0.08 * abs(vm) + 1e-9:
                return False, "hacim %.6g, ucgenlerde %.6g" % (vs, vm)
    except Exception as e:
        return False, "olculemedi (%s)" % e
    if not valid:
        return False, "OpenCascade gecerlilik denetimi basarisiz"
    return True, ""


def _ai_policy(items, opt, log):
    """Dry-run the rules, put the borderline groups to the AI service, and return a policy with its answers.
    Borderline = a face would move by more than half of the idealisation distance (accepted automatically but
    worth a second opinion) or up to three times it (rejected automatically but possibly intended)."""
    from . import ai
    from .regularize import _Joint
    cfg = ai.load_config()
    if not ai.configured(cfg):
        log("  AI ayarlari eksik: kararsiz noktalarda varsayilan kurallar kullaniliyor")
        return None
    seen = {}

    def record(key, change, worst, auto):
        seen[key] = (change.amount, change.unit, worst, auto)
        return None

    copy = [[m_, s_, [Region(r.prim, r.tris, r.sign, r.dev, r.ucut, r.vcut, r.cube, r.band) for r in regs]]
            for m_, s_, regs in items]
    J = _Joint(copy, opt.ideal_angle, opt.ideal_dist, None, opt.ideal_round, record)
    J.directions(); J.coplanar(); J.coaxial(); J.radii()
    lo, hi = 0.5 * opt.ideal_dist, 3.0 * opt.ideal_dist
    groups = {}
    for key, (amount, unit, worst, auto) in seen.items():
        if lo < worst <= hi:
            g = groups.setdefault((key[0], key[1], auto), dict(keys=[], amount=0.0, unit=unit, worst=0.0))
            g["keys"].append(key)
            g["amount"] = max(g["amount"], amount)
            g["worst"] = max(g["worst"], worst)
    if not groups:
        log("  AI: kararsiz nokta yok, soru sorulmadi")
        return None
    order = list(groups.items())
    questions = [dict(id=i + 1, kural=k[0], aciklama=k[1], en_buyuk_fark=round(g["amount"], 5), birim=g["unit"],
                      yuzlerin_kayacagi_en_buyuk_mesafe_mm=round(g["worst"], 5), etkilenen_yuz=len(g["keys"]),
                      kural_motorunun_karari="kabul" if k[2] else "ret")
                 for i, (k, g) in enumerate(order)]
    allv = np.vstack([m_.V for m_, _, _ in items])
    context = dict(boyut_mm=(allv.max(0) - allv.min(0)).round(3).tolist(), govde_sayisi=len(items),
                   idealestirme_mesafesi_mm=opt.ideal_dist, idealestirme_acisi_derece=opt.ideal_angle,
                   yuz_sayisi=sum(len(regs) for _, _, regs in items))
    log("  AI'a %d kararsiz grup soruluyor (%s)" % (len(questions), cfg.get("model")))
    answers = ai.decide(questions, context, cfg, log)
    verdict = {}
    for i, (k, g) in enumerate(order):
        if i + 1 in answers:
            for key in g["keys"]:
                verdict[key] = answers[i + 1]
    return (lambda key, change, worst, auto: verdict.get(key)) if verdict else None

def _segment(mesh, opt, log, curved):
    """Recognise the surfaces of one body. Returns (segmenter, regions)."""
    seg = Segmenter(mesh, opt.tol, smooth_deg=opt.smooth_deg, log=log, max_seconds=opt.max_seconds, sag=opt.sag)
    if curved:
        log("  sehim siniri: %.4g mm" % seg.sag)
    regions = seg.run(curved=curved)
    if curved:
        regions, _ = relax_boundaries(seg, regions)
    regions, _ = absorb_slivers(seg, regions)
    if curved:
        regions, _ = absorb_specks(seg, regions)
    return seg, regions


def _micro_edges(shape, eps):
    """How many edges are shorter than eps: slivers a boolean leaves where two parts only just touch."""
    seen, n = set(), 0
    for e in _explore(shape, TopAbs_EDGE):
        h = e.__hash__()
        if h in seen:
            continue
        seen.add(h)
        e = TopoDS.Edge(e)
        if BRep_Tool.Degenerated_s(e):
            continue
        g = GProp_GProps()
        BRepGProp.LinearProperties_s(e, g)
        if g.Mass() < eps:
            n += 1
    return n


def _reads_back_valid(path):
    """STEP keeps no tolerances, so a solid that is valid in memory can come back invalid in a CAD program.
    Read the written file once more and check it the way the receiving program would."""
    try:
        rd = STEPControl_Reader()
        if rd.ReadFile(path) != IFSelect_RetDone:
            return False
        rd.TransferRoots()
        return bool(BRepCheck_Analyzer(rd.OneShape()).IsValid())
    except Exception:
        return False


def _skin_points(shape, n):
    """About n points spread over the faces of a shape (nodes of a coarse triangulation: they lie on it)."""
    BRepMesh_IncrementalMesh(shape, 1e9, False, 0.5, True)
    pts = []
    for f in _explore(shape, TopAbs_FACE):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(TopoDS.Face(f), loc)
        if tri is None:
            continue
        T = loc.Transformation()
        k = tri.NbNodes()
        for i in sorted({1, max(1, k // 3), max(1, 2 * k // 3), k}):
            p = tri.Node(i).Transformed(T)
            pts.append((p.X(), p.Y(), p.Z()))
    BRepTools.Clean_s(shape)
    if len(pts) > n:
        pts = pts[:: int(np.ceil(len(pts) / n))]
    return pts


def _shape_gap(shapes_a, shapes_b, stop):
    """Largest distance found between the skins of two lists of solids (same bodies, built two ways).
    Sampling stops early once the distance exceeds `stop`."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    worst = 0.0
    try:
        for a, b in zip(shapes_a, shapes_b):
            for src, dst in ((a, b), (b, a)):
                for p in _skin_points(src, 250):
                    d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), dst)
                    if d.IsDone():
                        worst = max(worst, float(d.Value()))
                        if worst > stop:
                            return worst
    except Exception:
        return float("inf")
    return worst


def _keeps(res, part, lim, n=60):
    """True if the skin of `part` is still there in the joined solid `res`: every sampled point lies on the
    skin of res or inside it. A boolean that quietly drops one of its operands fails this."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    solids = list(_explore(res, TopAbs_SOLID)) or [res]
    for p in _skin_points(part, n):
        d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), res)
        if d.IsDone() and d.Value() <= lim:
            continue
        if not d.IsDone():
            return False
        # The point is off the skin, so it must be inside. The inside test shoots a ray, and a ray that runs
        # along a face (common on the plane where two parts met) misleads it; so it is asked at three places
        # half-way to the skin, which cannot be on the other side of it.
        votes, h = 0, 0.5 * float(d.Value())
        for dx in ((0.61, 0.52, 0.60), (-0.47, 0.71, -0.52), (0.33, -0.86, 0.39)):
            q = gp_Pnt(p[0] + h * dx[0], p[1] + h * dx[1], p[2] + h * dx[2])
            votes += any(BRepClass3d_SolidClassifier(s, q, 1e-7).State() == TopAbs_IN for s in solids)
        if votes < 2:
            return False
    return True


def _solid_reads_back(shape):
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".step", prefix="stl2step_")
    os.close(fd)
    try:
        write_step([shape], path)
        return _reads_back_valid(path)
    except Exception:
        return False
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _fuse(shapes, ok, log, eps=1e-3, lim=1e-2):
    """Join solids that touch or overlap, the way a CAD user would with a boolean union. Bodies that could not
    be converted reliably, or that do not touch anything, are left as they are."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    solid = [s for s, good in zip(shapes, ok) if good]
    rest = [s for s, good in zip(shapes, ok) if not good]
    if len(solid) < 2:
        return shapes, False, 0
    cur = solid[0]
    left = []
    joined = 0
    micro = _micro_edges(cur, eps)
    for s in solid[1:]:
        try:
            f = BRepAlgoAPI_Fuse(cur, s)
            f.Build()
            if not f.IsDone():
                raise RuntimeError("islem tamamlanamadi")
            res = f.Shape()
            v0, v1, v2 = shape_volume(cur), shape_volume(s), shape_volume(res)
            if not (max(v0, v1) - 1e-6 * (v0 + v1) <= v2 <= v0 + v1 + 1e-6 * (v0 + v1)) or not BRepCheck_Analyzer(res).IsValid():
                raise RuntimeError("sonuc gecersiz")
            # where two parts only just touch (a hole grazing an edge, say) the boolean leaves edges of
            # zero length; such a solid passes here but is rejected by CAD programs on import
            m2, ms = _micro_edges(res, eps), _micro_edges(s, eps)
            if m2 > micro + ms:
                raise RuntimeError("temas noktasinda sifir uzunlukta kenarlar olusuyor")
            # A boolean can quietly drop one of its operands (or a piece of it) and still return a valid
            # solid. The volumes must add up: union = A + B - overlap, the overlap coming from a second,
            # independent boolean.
            vc = None
            try:
                from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
                cm = BRepAlgoAPI_Common(cur, s)
                cm.Build()
                if cm.IsDone():
                    vc = max(0.0, shape_volume(cm.Shape()))
            except Exception:
                vc = None
            if os.environ.get("STL2STEP_DEBUG"):
                log("    [tani] birlesim: A %.3f + B %.3f - ortak %s = %.3f ; sonuc %.3f" % (v0, v1, "%.3f" % vc if vc is not None else "?", v0 + v1 - (vc or 0.0), v2))
            if vc is not None:
                if abs(v2 - (v0 + v1 - vc)) > 0.02 * min(v0, v1) + 1e-6 * (v0 + v1):
                    raise RuntimeError("birlesimin hacmi tutmuyor: parcalardan biri kayboluyor")
            elif not (_keeps(res, s, lim) and _keeps(res, cur, lim)):
                raise RuntimeError("birlesimde parcalardan biri kayboluyor")
            cur, micro = res, m2
            joined += 1
        except Exception as e:
            log("  UYARI: bir govde birlestirilemedi (%s); ayri birakildi" % e)
            left.append(s)
    try:
        u = ShapeUpgrade_UnifySameDomain(cur, True, True, False)
        u.Build()
        s2 = u.Shape()
        v1, v2 = shape_volume(cur), shape_volume(s2)
        a1, a2 = shape_area(cur), shape_area(s2)
        if (abs(v1 - v2) <= 1e-6 * max(abs(v1), 1e-9) and abs(a1 - a2) <= 1e-6 * max(abs(a1), 1e-9)
                and BRepCheck_Analyzer(s2).IsValid()):
            cur = s2
    except Exception:
        pass
    parts = [s for s in _explore(cur, TopAbs_SOLID)] or [cur]
    return parts + left + rest, joined > 0, len(left)


def _roll_back(mesh, regions, which, undo):
    """Give the listed faces back the surface they had before idealisation. Returns how many changed."""
    n = 0
    for k in which:
        r = regions[k]
        ent = undo.get(id(r.prim)) if r.prim is not None else None
        if ent is None or ent[1] is r.prim:
            continue
        r.prim = ent[1]
        r.dev = float(np.abs(r.prim.dist(mesh.V[np.unique(mesh.F[r.tris])])).max())
        n += 1
    return n


def convert_body(mesh, opt, log, pre=None):
    """One connected mesh -> (shape, info). Falls back to plane-only merging when the result cannot be
    trusted, so a wrong solid is never written silently."""
    shape, info = _convert_once(mesh, opt, log, True, pre)
    ok, why = _plausible(mesh, shape, info["valid"], info["unbuilt"])
    info["mode"], info["reliable"] = "analitik", ok
    if ok and info.get("pinch") and not _solid_reads_back(shape):
        log("  sinirina tek noktada degen bir delik var: o noktadaki egri yuzler duz fasetlerle kuruluyor")
        shape2, info2 = _convert_once(mesh, opt, log, True, pre, flat_pinch=True)
        ok2, _ = _plausible(mesh, shape2, info2["valid"], info2["unbuilt"])
        if ok2 and _solid_reads_back(shape2):
            info2["mode"], info2["reliable"] = "analitik", True
            info2["t_total"] += info["t_total"]
            return shape2, info2
    if ok:
        return shape, info
    if pre is not None and len(pre) > 4 and pre[4] and _roll_back(mesh, pre[1], range(len(pre[1])), pre[4]):
        log("  sonuc guvenilir degil (%s); idealestirme bu govdede geri alinip yeniden kuruluyor" % why)
        t_first = info["t_total"]
        shape, info = _convert_once(mesh, opt, log, True, (pre[0], pre[1], pre[2], pre[3], {}))
        ok, why = _plausible(mesh, shape, info["valid"], info["unbuilt"])
        info["mode"], info["reliable"] = "analitik", ok
        info["t_total"] += t_first
        if ok:
            return shape, info
    log("  sonuc guvenilir degil (%s); yalnizca duzlem birlestirme ile yeniden kuruluyor" % why)
    shape2, info2 = _convert_once(mesh, opt, log, False)
    ok2, why2 = _plausible(mesh, shape2, info2["valid"], info2["unbuilt"])
    info2["mode"], info2["reliable"] = "yalnizca duzlem", ok2
    info2["t_total"] += info["t_total"]
    if not ok2:
        log("  UYARI: bu govde guvenilir bicimde donusturulemedi (%s)" % why2)
    return shape2, info2


def _convert_once(mesh, opt, log, curved, pre=None, flat_pinch=False):
    t0 = time.time()
    changes = []
    tol_b = opt.tol
    undo = {}
    # each round sends the faces that failed back to flat facets; the count of failures shrinks round by
    # round, and giving up one round early would throw the whole analytic result away
    rollbacks, last = 0, 13
    had_pinch, pinch_rounds = False, 0
    sectors = {}                            # how often a curved face was already cut into sectors
    loose = [0, 0.0]                        # specks joined to a neighbour beyond the tolerance: count, worst
    if pre is not None and curved:
        # surfaces were recognised (and, with several bodies, idealised together) beforehand
        seg, regions, changes, tol_b = pre[:4]
        undo = pre[4] if len(pre) > 4 else {}
    else:
        seg, regions = _segment(mesh, opt, log, curved)
    rid, regions = split_connected(mesh, regions)
    t_seg = time.time() - t0
    # full turns bounded by coaxial circles become one seamed face instead of being cut along mesh edges
    try:
        for r in (Builder(mesh, regions, rid, tol_b, log).find_bands() if curved else []):
            regions[r].band = True
    except Exception:
        pass
    shape = None
    demoted = 0
    for attempt in range(16):
        regions = prepare(mesh, regions, seg.fid)
        none = {k for k, r in enumerate(regions) if r.prim is None}
        if none:
            demoted += len(none)
            regions = _demote(seg, regions, none)
            regions, _ = absorb_slivers(seg, regions)
        rid, regions = split_connected(mesh, regions)
        if os.environ.get("STL2STEP_DEBUG"):
            kc = {}
            for r in regions:
                kc[r.prim.kind] = kc.get(r.prim.kind, 0) + 1
            log("    [tani] deneme %d: %d bolge %s" % (attempt + 1, len(regions), kc))
        b = Builder(mesh, regions, rid, tol_b, log, sag=seg.sag)
        faces, failed, _ = b.build()
        had_pinch = had_pinch or bool(b.pinch)
        if flat_pinch and b.pinch and pinch_rounds < 3:
            # A hole that touches the outline of its face in one point: its fitted arc crosses the outline
            # by a hair there, which CAD programs reject on import. With flat facets next to that point the
            # edges are straight and meet exactly in the corner.
            at = {r for r in b.pinch_regions() if regions[r].prim.kind != "plane"}
            if at:
                pinch_rounds += 1
                regions = _demote(seg, regions, at)
                regions, _ = absorb_slivers(seg, regions)
                rid, regions = split_connected(mesh, regions)
                continue
        shape = b.assemble(faces)
        # A flat face that fails only on a rounding-level tolerance is repaired in place; without this a
        # perfectly good face would take its curved neighbours down with it.
        mended = False
        for r, F in list(faces.items()):
            if regions[r].prim.kind == "plane" and not face_ok(F):
                try:
                    fx = ShapeFix_Face(F)
                    fx.Perform()
                    F2 = fx.Face()
                    # (same area as before for a rounding-level repair; or, where a hole's outline was
                    # turned the wrong way, the area of the triangles the face stands for)
                    am_ = float(mesh.area[regions[r].tris].sum())
                    if face_ok(F2) and (abs(shape_area(F2) - shape_area(F)) <= 1e-6 * max(abs(shape_area(F)), 1e-12)
                                        or abs(shape_area(F2) - am_) <= 0.02 * am_):
                        faces[r] = F2
                        mended = True
                except Exception:
                    pass
        if mended:
            shape = b.assemble(faces)
        bad = set(failed) | {r for r, F in faces.items() if not face_ok(F)} | set(b.overtol)
        # An edge is shared by two faces, and SameParameter raises its tolerance to cover the worse of the
        # two. So measure each face by itself: how far does its own parameter curve land from the 3D edge?
        lim = 2.0 * b.edge_cap
        for r, F in faces.items():
            if r in bad or regions[r].prim.kind == "plane":
                continue
            if _pcurve_gap(F) > lim:
                bad.add(r)
        # A face that OpenCascade's own mesher cannot triangulate shows up as a hole in CAD viewers even
        # when it passes the validity check, so it counts as a failure too.
        total_area = float(mesh.area.sum())
        defl = max(2.0 * opt.tol, 2e-4 * mesh.diag)
        for r, F in faces.items():
            if r in bad:
                continue
            am = float(mesh.area[regions[r].tris].sum())
            if am < 1e-6 * total_area:
                continue
            if regions[r].prim.kind == "plane" and len(np.unique(seg.fid[regions[r].tris])) == 1:
                continue
            if not _meshable(F, defl):
                bad.add(r)
            elif _self_intersecting(F) and not _survives_step(F, defl):
                # the outline test is stricter than need be on periodic surfaces; what it guards against is a
                # face that breaks when written to STEP, so that is what decides
                bad.add(r)
        # safety net: a face whose area does not match its triangles was trimmed the wrong way round
        for r, F in faces.items():
            if r in bad:
                continue
            am = float(mesh.area[regions[r].tris].sum())
            try:
                af = shape_area(F)
            except Exception:
                af = -1.0
            # a flat face must reproduce its triangles' area almost exactly; a curved one is larger than its
            # chords by the tessellation error
            flat = regions[r].prim.kind == "plane"
            # (flat faces bounded by arcs legitimately differ from their chord polygons, so their trimming
            # is judged by coverage below, not by area)
            lo_, hi_ = (0.5, 2.0) if flat else (0.8, 1.25)
            if am < 1e-7 * total_area:
                continue
            # (a speck of a face is exempt: its outline may shift by the tolerance, which for a face only a
            # few tolerances across is a large share of it, and breaking it into facets would cost far more)
            speck = am < max(1e-5 * total_area, (30.0 * tol_b) ** 2)
            if (flat and not speck and (lo_ * am - 1e-9 <= af <= hi_ * am + 1e-9)
                    # where the outline is an arc, it stands off the triangles' straight edges by up to the
                    # sag limit, so a triangle centre that close to the outline may fall just outside it
                    and not _covers(F, mesh, regions[r].tris, regions[r].prim, 3.0 * tol_b + seg.sag)):
                log("  kapsama hatasi: %s yuz, %d ucgen, alan %.3f" % (regions[r].prim.kind, len(regions[r].tris), am))
                bad.add(r)
                continue
            if not (lo_ * am - 1e-9 <= af <= hi_ * am + 1e-9):
                log("  alan uyusmazligi: %s yuz %.3f, ucgenler %.3f" % (regions[r].prim.kind, af, am))
                bad.add(r)
        if os.environ.get("STL2STEP_DEBUG"):
            for r in sorted(bad):
                F = faces.get(r)
                why = []
                if r in failed or F is None:
                    why.append("kurulamadi")
                else:
                    if not face_ok(F): why.append("gecersiz")
                    if r in b.overtol: why.append("kenar yuzeyden uzak")
                    if regions[r].prim.kind != "plane" and _pcurve_gap(F) > lim: why.append("pcurve")
                    if _self_intersecting(F): why.append("sinir kendini kesiyor")
                    if not _meshable(F, defl): why.append("ucgenlenemiyor")
                    am = float(mesh.area[regions[r].tris].sum())
                    why.append("alan %.4g/%.4g" % (shape_area(F), am))
                log("    [tani] %s %s, %d ucgen: %s" % (regions[r].prim.kind, regions[r].prim.describe(), len(regions[r].tris), ", ".join(why)))
                if os.environ.get("STL2STEP_DEBUG") == "2" and F is not None and len(regions[r].tris) >= 40:
                    for line_ in _face_report(F):
                        log("        " + line_)
                if os.environ.get("STL2STEP_DEBUG") == "2" and attempt >= 8 and len(regions[r].tris) <= 2:
                    for t_ in regions[r].tris.tolist():
                        log("        ucgen %d: %s" % (t_, np.round(mesh.V[mesh.F[t_]], 4).tolist()))
                    log("        komsular: %s" % [(q, regions[q].prim.kind, len(regions[q].tris)) for q in b.neighbours.get(r, ())])
                    if F is not None:
                        for e_ in _explore(F, TopAbs_EDGE):
                            ad_ = BRepAdaptor_Curve(TopoDS.Edge(e_))
                            p1_, p2_ = ad_.Value(ad_.FirstParameter()), ad_.Value(ad_.LastParameter())
                            log("        kenar %s (%.4f, %.4f, %.4f) -> (%.4f, %.4f, %.4f)" % (
                                ad_.GetType().name[8:], p1_.X(), p1_.Y(), p1_.Z(), p2_.X(), p2_.Y(), p2_.Z()))
        # Idealisation must never cost a face: where a face cannot be built with its tidied-up surface, the
        # change is taken back there (first around the failed faces, then everywhere) and the build repeated.
        if bad and undo and rollbacks < 2 and attempt < last:
            if rollbacks == 0:
                # every face that shares a corner with a failed face: a corner is placed where all the
                # surfaces around it meet, so a face that only touches at a point matters as well
                mark = np.zeros(len(mesh.V), bool)
                for r in bad:
                    mark[mesh.F[regions[r].tris]] = True
                cand = {k for k, rg in enumerate(regions)
                        if rg.prim is not None and id(rg.prim) in undo and mark[mesh.F[rg.tris]].any()}
            else:
                cand = set(range(len(regions)))
            n_back = _roll_back(mesh, regions, cand, undo)
            if n_back:
                rollbacks += 1
                last += 1
                log("  idealestirme %d yuzde geri alindi (yuz o haliyle kurulamadi)" % n_back)
                continue
        # a single flat facet cannot be simplified further; if it is invalid the cause is a curved edge
        # inherited from a neighbour, so the neighbours are what must fall back to facets
        stuck = {r for r in bad if regions[r].prim.kind == "plane" and len(np.unique(seg.fid[regions[r].tris])) == 1}
        bad -= stuck
        for r in stuck:
            for q in b.neighbours.get(r, ()):
                if not (regions[q].prim.kind == "plane" and len(np.unique(seg.fid[regions[q].tris])) == 1):
                    bad.add(q)
        # A stuck facet that is only a speck (a needle left over from a sloppy mesh) and already lies on a
        # neighbouring face within the tolerance is given to that neighbour: nothing visible changes.
        given = {}
        # ... and the same for any small failed face, flat or curved: joining a neighbour it already lies on
        # is far better than shattering it into facets, which then drag their own neighbours down
        for r in sorted(stuck | bad):
            am = float(mesh.area[regions[r].tris].sum())
            if am > (1e-5 if r in stuck else 1e-4) * total_area and len(regions[r].tris) > 24:
                continue
            Pr = mesh.V[np.unique(mesh.F[regions[r].tris])]
            # A speck (a needle or sliver of negligible area, typical of sloppy meshes) that cannot be built
            # may join a neighbour up to five tolerances away. The alternative is to send its neighbours,
            # however large, back to facets on its account. The deviation is recorded and reported.
            # (five times the tolerance the user asked for: the working tolerance of an idealised body is
            # larger, and must not stretch this allowance with it)
            lim_r = max(tol_b, 5.0 * opt.tol) if am <= max(1e-5 * total_area, (30.0 * opt.tol) ** 2) else tol_b
            best = None
            for q in b.neighbours.get(r, ()):
                if q in given or q in stuck or q in bad:
                    continue
                if getattr(regions[r].prim, "sector_depth", 0) and getattr(regions[q].prim, "sector_depth", 0):
                    continue                # joining two sectors would only undo the cut made to save the face
                dq = float(np.abs(regions[q].prim.dist(Pr)).max())
                if dq <= lim_r and (best is None or dq < best[1]):
                    best = (q, dq)
            if best is not None:
                given[r] = best[0]
                if best[1] > tol_b:
                    loose[0] += 1
                    loose[1] = max(loose[1], best[1])
        for r, q in given.items():
            regions[q].tris = np.concatenate([regions[q].tris, regions[r].tris])
            regions[q].dev = max(regions[q].dev, float(np.abs(regions[q].prim.dist(mesh.V[np.unique(mesh.F[regions[r].tris])])).max()))
            # their curved neighbours were only suspected because of this speck
            for q2 in b.neighbours.get(r, ()):
                if q2 in bad and q2 not in failed and face_ok(faces.get(q2)) if faces.get(q2) is not None else False:
                    bad.discard(q2)
        if (not bad and not given) or attempt >= last:
            stats = b.stats
            unbuilt = len(failed)
            break
        if given:
            bad -= set(given)
            keep = [k for k in range(len(regions)) if k not in given]
            remap = {k: i for i, k in enumerate(keep)}
            regions = [regions[k] for k in keep]
            bad = {remap[k] for k in bad if k in remap}
            failed = [remap[k] for k in failed if k in remap]
            if not bad:
                rid, regions = split_connected(mesh, regions)
                continue
        demoted += len(bad)
        kinds = {}
        for r in bad:
            kinds[regions[r].prim.kind] = kinds.get(regions[r].prim.kind, 0) + 1
        log("  kurulamayan yuz (fasete dusuruldu): %s  [kurulamadi %d, gecersiz %d]" % (kinds, len(failed), len(bad) - len(set(failed) & bad)))
        retry = {r for r in bad if regions[r].band}
        for r in retry:
            regions[r].band = False        # try again as ordinary trimmed patches before giving up
        # A large curved face that fails is first cut into angular sectors and tried again: usually only one
        # stretch of its outline is at fault, and sending thousands of triangles back to facets for that
        # would cost most of the simplification.
        for r in sorted(bad - retry):
            reg = regions[r]
            if reg.prim.kind not in ("cylinder", "cone", "torus") or len(reg.tris) < 64:
                continue
            depth = getattr(reg.prim, "sector_depth", 0)
            if depth >= 2:
                continue
            parts = _split_by(mesh, reg, seg.fid, reg.prim.angle, 4 if depth == 0 else 8)
            if len(parts) < 2:
                continue
            import copy
            for p_ in parts:
                p_.prim = copy.copy(reg.prim)      # its own surface object, which remembers it is a sector
                p_.prim.sector_depth = depth + 1
            regions[r] = parts[0]
            regions.extend(parts[1:])
            retry.add(r)
        regions = _demote(seg, regions, bad - retry)
        regions, _ = absorb_slivers(seg, regions)
        rid, regions = split_connected(mesh, regions)
    valid = BRepCheck_Analyzer(shape).IsValid()
    if not valid:
        try:
            fx = ShapeFix_Shape(shape)
            fx.Perform()
            s2 = fx.Shape()
            if BRepCheck_Analyzer(s2).IsValid():
                shape, valid = s2, True
        except Exception:
            pass
    if opt.unify and valid:
        try:
            u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
            u.Build()
            s2 = u.Shape()
            # merged periodic faces can come out valid but wrong, so the solid must be unchanged
            v1, v2 = shape_volume(shape), shape_volume(s2)
            a1, a2 = shape_area(shape), shape_area(s2)
            same = abs(v1 - v2) <= 1e-6 * max(abs(v1), 1e-9) and abs(a1 - a2) <= 1e-6 * max(abs(a1), 1e-9)
            if same and BRepCheck_Analyzer(s2).IsValid():
                shape = s2
        except Exception:
            pass
    dev = max((r.dev for r in regions), default=0.0)
    if loose[0]:
        log("  %d igne yuz (alani ihmal edilebilir, kurulamiyor) komsu yuze katildi; oradaki sapma en cok %.4g mm" % (loose[0], loose[1]))
    curved = sum(mesh.area[r.tris].sum() for r in regions if r.prim.kind != "plane")
    info = dict(tris=len(mesh.F), closed=mesh.closed, valid=bool(valid), kinds=face_kinds(shape), max_dev=float(dev),
                curved_share=float(curved / max(mesh.area.sum(), 1e-300)), demoted=demoted, unbuilt=unbuilt,
                edges=stats, t_seg=t_seg, t_total=time.time() - t0, mesh_volume=mesh.volume() if mesh.closed else None,
                changes=changes, pinch=had_pinch, loose=loose[0], loose_dev=loose[1])
    try:
        info["volume"] = shape_volume(shape) if mesh.closed else None
    except Exception:
        info["volume"] = None
    return shape, info


def write_step(shapes, path, name="part"):
    B = BRep_Builder()
    if len(shapes) == 1:
        top = shapes[0]
    else:
        top = TopoDS_Compound()
        B.MakeCompound(top)
        for s in shapes:
            B.Add(top, s)
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 1)
    w = STEPControl_Writer()
    w.Transfer(top, STEPControl_AsIs)
    if w.Write(path) != IFSelect_RetDone:
        raise RuntimeError("STEP yazilamadi: %s" % path)


def convert(stl_path, step_path, opt=None, log=print):
    """Full conversion. Returns a report dict."""
    opt = opt or Options()
    t0 = time.time()
    mesh = M.load(stl_path)
    log("%s: %d ucgen, %d kose" % (mesh.note, len(mesh.F), len(mesh.V)))
    mesh, ncap = M.repair_caps(mesh, 0.5 * opt.tol)
    if ncap:
        log("Mesh temizligi: %d sifir alanli ucgen onarildi" % ncap)
    bodies = mesh.split_bodies()
    bodies = [M.Mesh(b.V, b.F[:, ::-1]) if (b.closed and b.volume() < 0) else b for b in bodies]
    log("Govde sayisi: %d" % len(bodies))

    # 1) recognise the surfaces of every body; with idealisation or gap closing the bodies are then tidied
    #    up together, so that parts of one assembly line up with each other
    pre = [None] * len(bodies)
    joint = opt.ideal or (opt.merge and opt.gap > 0 and len(bodies) > 1)
    gap = opt.gap if opt.merge else 0.0
    all_changes, align_shift, snap = [], 0.0, None

    def tidy(items, ideal, policy=None):
        from .regularize import regularize_joint
        undo = {}
        ch = regularize_joint(items, opt.ideal_angle, opt.ideal_dist, gap, ideal, log, opt.ideal_round, policy,
                              undo, align=False)
        out = []
        for b, seg, regions in items:
            # the surfaces moved away from the mesh by up to the idealisation distance: build with that slack
            tol_b = max(opt.tol, 1.05 * max((r.dev for r in regions), default=0.0))
            out.append((seg, regions, [], tol_b, undo))
        return ch, out

    def listing(ch):
        done = [c for c in ch if c.status == "uygulandi"]
        log("Idealestirme / bosluk kapama: %d kural uygulandi, %d reddedildi" % (len(done), len(ch) - len(done)))
        for i, c in enumerate(ch):
            c.id = i + 1
            log("  [%d] %s: %s (%.4g %s, %d yuz, sapma %.4g mm) -> %s" % (
                c.id, c.kind, c.what, c.amount, c.unit, len(c.regions), c.dev, c.status))
        return [c.as_dict() for c in ch]

    if joint:
        from .regularize import align_assemblies
        items = []
        for i, b in enumerate(bodies):
            log("Govde %d/%d: yuzeyler taniniyor (%d ucgen)" % (i + 1, len(bodies), len(b.F)))
            seg, regions = _segment(b, opt, log, True)
            items.append([b, seg, regions])
        ch0 = align_assemblies(items, opt.ideal_angle, opt.ideal_dist, gap) if opt.ideal else []
        align_shift = max([c.shift for c in ch0 if c.status == "uygulandi"], default=0.0)
        if opt.ideal:
            # kept in case the tidied-up surfaces turn out to be harder to build or to join than the plain ones
            snap = [[b, seg, [Region(r.prim, r.tris.copy(), r.sign, r.dev, r.ucut, r.vcut, r.cube, r.band) for r in regions]]
                    for b, seg, regions in items]
        policy = _ai_policy(items, opt, log) if (opt.ideal and opt.ai) else None
        ch, pre = tidy(items, opt.ideal, policy)
        all_changes = listing(ch0 + ch)

    # 2) build one solid per body, 3) join the solids that touch or overlap
    raw = []                                # the solids of the last build before joining

    def build(pre):
        shapes, infos = [], []
        for i, b in enumerate(bodies):
            log("Govde %d/%d: %d ucgen%s" % (i + 1, len(bodies), len(b.F), "" if b.closed else " (ACIK YUZEY: kati degil)"))
            shape, info = convert_body(b, opt, log, pre[i])
            shapes.append(shape)
            infos.append(info)
            log("  yuzler: %s | en buyuk sapma %.5f mm | gecerli: %s | %.1f sn" % (
                ", ".join("%d %s" % (v, KIND_TR[k]) for k, v in sorted(info["kinds"].items())), info["max_dev"],
                "evet" if info["reliable"] else "HAYIR", info["t_total"]))
        merged, nfail = None, 0
        raw[:] = shapes
        if opt.merge and len(shapes) > 1:
            good = [inf["reliable"] and inf["closed"] for inf in infos]
            shapes, did, nfail = _fuse(shapes, good, log, 0.1 * opt.tol, max(opt.tol, 1e-6 * mesh.diag))
            merged = dict(done=did, before=len(bodies), after=len(shapes), failed=nfail)
            log("Birlestirme sonrasi kati sayisi: %d" % len(shapes))
        return shapes, infos, merged, nfail

    def score(shapes, infos, nfail):
        nfaces = sum(sum(face_kinds(s).values()) for s in shapes)
        return (sum(1 for inf in infos if not inf["reliable"]), nfail, len(shapes), nfaces)

    shapes, infos, merged, nfail = build(pre)
    if snap is not None:
        # Idealisation must never make the result worse, and "worse" cannot be judged from the rules alone.
        # So the same job is also done with the plain surfaces (alignment and contact faces kept), and the
        # idealised solid is used only if it is no worse on every count and has the same shape.
        raw_i = list(raw)
        log("Karsilastirma icin ayni govdeler idealestirme kurallari olmadan da kuruluyor")
        ch2, pre2 = tidy(snap, False)
        s2, i2, m2, nf2 = build(pre2)
        sc_i, sc_p = score(shapes, infos, nfail), score(s2, i2, nf2)
        lim = 2.0 * opt.ideal_dist + 2.0 * opt.tol
        better = all(a <= b for a, b in zip(sc_i, sc_p))
        off = _shape_gap(raw_i, raw, lim) if better else None
        if better and off <= lim:
            raw[:] = raw_i
            log("  idealestirilmis sonuc kullaniliyor (%d yuz; kuralsiz %d yuz; iki sonuc arasi en buyuk fark %.4g mm)" % (
                sc_i[3], sc_p[3], off))
        else:
            why = ("sekil %.4g mm farkli cikti (sinir %.4g mm)" % (off, lim)) if better else (
                "kuralsiz sonuc daha iyi: idealestirilmis %d kati / %d yuz, kuralsiz %d kati / %d yuz" % (sc_i[2], sc_i[3], sc_p[2], sc_p[3]))
            log("  idealestirme kurallari geri alindi (%s)" % why)
            shapes, infos, merged, nfail = s2, i2, m2, nf2
            for c in all_changes:
                if c["tur"] != "govde" and c["durum"] == "uygulandi":
                    c["durum"] = "geri alindi (%s)" % why
            base = len(all_changes)
            for i, c in enumerate(ch2):
                c.id = base + i + 1
                all_changes.append(c.as_dict())
    meshes = [(b.V, b.F) for b in bodies]
    write_step(shapes, step_path)
    # 4) the file is what counts: read it back and check it as the receiving CAD program would
    reads_ok = _reads_back_valid(step_path)
    if not reads_ok and merged and merged.get("done") and len(raw) > 1:
        log("UYARI: birlestirilmis kati dosyadan geri okundugunda gecersiz; govdeler ayri katilar olarak yaziliyor")
        write_step(raw, step_path)
        if _reads_back_valid(step_path):
            shapes, reads_ok = list(raw), True
            merged = dict(done=False, before=len(bodies), after=len(shapes), failed=len(bodies))
    if not reads_ok:
        log("UYARI: yazilan STEP geri okundugunda gecerlilik denetiminden gecmiyor")
    total = {}
    for s in shapes:
        for k, v in face_kinds(s).items():
            total[k] = total.get(k, 0) + v
    rep = dict(bodies=infos, kinds=total, faces=sum(total.values()), tris=len(mesh.F), solids=len(shapes),
               max_dev=max(i["max_dev"] for i in infos), valid=all(i["reliable"] for i in infos) and reads_ok,
               merged=merged, seconds=time.time() - t0, out=step_path, changes=all_changes, align_shift=align_shift,
               _meshes=meshes)         # the triangles each solid was built from, for checking
    log("STEP yazildi: %s" % step_path)
    changes = all_changes
    if changes:
        import json
        rp = step_path + ".rapor.json"
        with open(rp, "w", encoding="utf-8") as fh:
            json.dump(dict(dosya=stl_path, tolerans_mm=opt.tol, idealestirme_mesafesi_mm=opt.ideal_dist,
                           idealestirme_acisi_derece=opt.ideal_angle, degisiklikler=changes), fh, ensure_ascii=False, indent=2)
        log("Idealestirme raporu: %s" % rp)
    log("OZET: %d ucgen -> %d yuz (%s) | en buyuk sapma %.5f mm | tolerans %.5f mm | %s | %.1f sn" % (
        rep["tris"], rep["faces"], ", ".join("%d %s" % (v, KIND_TR[k]) for k, v in sorted(total.items())),
        rep["max_dev"], opt.tol, "dogrulandi" if rep["valid"] else "GUVENILIR DEGIL: UYARILARA BAKIN", rep["seconds"]))
    if align_shift > 0:
        log("      (parca eksenlere donduruldu: STEP, STL'e gore en cok %.4g mm kaymis durumda)" % align_shift)
    return rep
