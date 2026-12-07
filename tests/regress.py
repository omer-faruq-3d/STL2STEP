"""Regression suite: synthetic parts with known answers. Exit code 0 only if every expectation holds."""
import sys, os, math
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[1])
import numpy as np
import synth
from stl2step import convert as C
from OCP.STEPControl import STEPControl_Reader
from OCP.BRepCheck import BRepCheck_Analyzer

out = sys.argv[2]
os.makedirs(out, exist_ok=True)
fails = []


def reread(path):
    rd = STEPControl_Reader(); rd.ReadFile(path); rd.TransferRoots(); s = rd.OneShape()
    return BRepCheck_Analyzer(s).IsValid(), C.face_kinds(s), C.shape_volume(s)


def check(name, stl, opt, kinds=None, max_faces=None, volume=None, bodies=None):
    step = stl[:-4] + "_" + "".join(ch if ch.isalnum() else "_" for ch in name) + ".step"
    rep = C.convert(stl, step, opt, log=lambda s: None)
    ok, k2, vol = reread(step)
    problems = []
    if not rep["valid"]:
        problems.append("not verified")
    if not ok:
        problems.append("re-read invalid")
    if kinds is not None and rep["kinds"] != kinds:
        problems.append("kinds %s != %s" % (rep["kinds"], kinds))
    if max_faces is not None and rep["faces"] > max_faces:
        problems.append("faces %d > %d" % (rep["faces"], max_faces))
    if volume is not None and abs(vol - volume) > 2e-3 * volume:
        problems.append("volume %.3f != %.3f" % (vol, volume))
    if bodies is not None and rep["solids"] != bodies:
        problems.append("solids %d != %d" % (rep["solids"], bodies))
    print("%-34s %s  faces %3d %s" % (name, "ok  " if not problems else "FAIL", rep["faces"], "" if not problems else "; ".join(problems)), flush=True)
    if problems:
        fails.append(name)


# --- single parts, two tessellation densities
for part, kinds, vol in (("block", {"plane": 8, "cylinder": 7}, None), ("ring", {"plane": 1, "torus": 1}, None)):
    for label, lin, ang in (("fine", 0.01, 0.1), ("coarse", 0.1, 0.35)):
        p = os.path.join(out, "%s_%s.stl" % (part, label))
        synth.write_stl(p, synth.tris_of(synth.PARTS[part](), lin, ang))
        check("%s %s" % (part, label), p, C.Options(tol=0.01), kinds=kinds)
p = os.path.join(out, "turned_coarse.stl")
synth.write_stl(p, synth.tris_of(synth.PARTS["turned"](), 0.1, 0.35))
check("turned coarse", p, C.Options(tol=0.01), kinds={"plane": 1, "cylinder": 2, "cone": 1, "sphere": 1, "torus": 1})
p = os.path.join(out, "turned_fine.stl")
synth.write_stl(p, synth.tris_of(synth.PARTS["turned"](), 0.01, 0.1))
check("turned fine", p, C.Options(tol=0.01), max_faces=14)

# --- merge option
for gap_model, gap_opt, merge, nb in ((0.0, 0.0, True, 1), (0.0, 0.0, False, 3), (0.02, 0.0, True, 2), (0.02, 0.05, True, 1)):
    p = os.path.join(out, "two_%s.stl" % gap_model)
    synth.write_stl(p, np.concatenate([synth.tris_of(s, 0.02, 0.2) for s in synth.part_two_boxes(gap_model)]))
    check("merge=%s gap=%s/%s" % (merge, gap_model, gap_opt), p, C.Options(tol=0.01, merge=merge, gap=gap_opt), bodies=nb)

# --- larger tolerance must not turn flats into huge cylinders
p = os.path.join(out, "block_fine.stl")
check("block tol 0.02", p, C.Options(tol=0.02), kinds={"plane": 8, "cylinder": 7})

# --- v2 idealisation on a sloppy assembly
from OCP.gp import gp_Pnt, gp_Dir, gp_Ax2
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut


def holed_box(w, r):
    b = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), w, 20, 10).Shape()
    h = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, -1), gp_Dir(0, 0, 1)), r, 12).Shape()
    return BRepAlgoAPI_Cut(b, h).Shape()


a = holed_box(20, 3.0)
b = synth.moved(holed_box(20, 3.004), dx=20.02, dy=0.01, rot=((0, 0, 1), math.radians(0.1)))
p = os.path.join(out, "sloppy.stl")
synth.write_stl(p, np.concatenate([synth.tris_of(s, 0.01, 0.1) for s in (a, b)]))
o = C.Options(tol=0.01, merge=True, gap=0.1)
check("sloppy, no idealisation", p, o, max_faces=12, bodies=1)
o = C.Options(tol=0.01, merge=True, gap=0.1); o.ideal, o.ideal_dist = True, 0.1
check("sloppy, idealised", p, o, max_faces=11, bodies=1)
o = C.Options(tol=0.01, merge=True, gap=0.1); o.ideal, o.ideal_dist = True, 0.02
check("sloppy, idealised (tight)", p, o, max_faces=12, bodies=1)

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
