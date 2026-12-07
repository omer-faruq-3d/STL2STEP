"""Synthetic CAD test parts, tessellated like an STL export."""
import math
import numpy as np
from OCP.gp import gp_Pnt, gp_Vec, gp_Dir, gp_Ax1, gp_Ax2, gp_Trsf
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere,
                             BRepPrimAPI_MakeCone, BRepPrimAPI_MakeTorus)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Circle


def edges(shape):
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = []
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        if not any(e.IsSame(s) for s in seen):
            seen.append(e)
        ex.Next()
    return seen


def tris_of(shape, lin=0.02, ang=0.2):
    BRepMesh_IncrementalMesh(shape, lin, False, ang, True)
    out = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        T = loc.Transformation()
        P = np.array([[p.X(), p.Y(), p.Z()] for p in (tri.Node(i).Transformed(T) for i in range(1, tri.NbNodes() + 1))])
        rev = f.Orientation().name == "TopAbs_REVERSED"
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            out.append(P[[a - 1, c - 1, b - 1]] if rev else P[[a - 1, b - 1, c - 1]])
        ex.Next()
    return np.array(out, dtype=np.float32).astype(np.float64)   # STL stores float32


def moved(shape, dx=0, dy=0, dz=0, rot=None):
    t = gp_Trsf()
    if rot:
        t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*rot[0])), rot[1])
    t2 = gp_Trsf(); t2.SetTranslation(gp_Vec(dx, dy, dz))
    return BRepBuilderAPI_Transform(shape, t2.Multiplied(t), True).Shape()


def part_block():
    """Box with rounded vertical edges, a through hole, a blind hole and a chamfered top edge."""
    box = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    for e in edges(box):
        c = BRepAdaptor_Curve(e)
        p0, p1 = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
        if abs(p0.Z() - p1.Z()) > 1:
            mk.Add(5.0, e)
    s = mk.Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(12, 15, -1), gp_Dir(0, 0, 1)), 4.0, 22).Shape()
    s = BRepAlgoAPI_Cut(s, hole).Shape()
    blind = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(28, 15, 12), gp_Dir(0, 0, 1)), 3.0, 9).Shape()
    s = BRepAlgoAPI_Cut(s, blind).Shape()
    side = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1, 15, 8), gp_Dir(1, 0, 0)), 2.5, 8).Shape()
    s = BRepAlgoAPI_Cut(s, side).Shape()
    return s


def part_turned():
    """Stepped shaft: cylinder + cone + cylinder, torus fillet, spherical end, chamfer."""
    a = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 12.0, 10).Shape()
    b = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 10), gp_Dir(0, 0, 1)), 12.0, 6.0, 8).Shape()
    c = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 18), gp_Dir(0, 0, 1)), 6.0, 14).Shape()
    d = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 32), 6.0).Shape()
    s = BRepAlgoAPI_Fuse(a, b).Shape()
    s = BRepAlgoAPI_Fuse(s, c).Shape()
    s = BRepAlgoAPI_Fuse(s, d).Shape()
    mk = BRepFilletAPI_MakeFillet(s)
    n = 0
    for e in edges(s):
        cu = BRepAdaptor_Curve(e)
        if cu.GetType() == GeomAbs_Circle and abs(cu.Value(cu.FirstParameter()).Z()) < 1e-6:
            mk.Add(2.0, e); n += 1
    if n:
        s = mk.Shape()
    return s


def part_ring():
    """Torus ring with a flat cut."""
    t = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 20.0, 4.0).Shape()
    box = BRepPrimAPI_MakeBox(gp_Pnt(-30, -30, 2.0), 60, 60, 10).Shape()
    return BRepAlgoAPI_Cut(t, box).Shape()


def part_two_boxes(gap=0.0):
    """Two touching bodies (for the merge option)."""
    a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 20, 10).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(20 + gap, 5, 0), 15, 10, 10).Shape()
    c = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, 8), gp_Dir(0, 0, 1)), 4.0, 8).Shape()
    return [a, b, c]


PARTS = {"block": part_block, "turned": part_turned, "ring": part_ring}


def write_stl(path, tris):
    import struct
    with open(path, "wb") as fh:
        fh.write(b"synthetic".ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(ln > 0, n / np.maximum(ln, 1e-300), 0)
        rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n; rec["v"] = tris
        fh.write(rec.tobytes())
