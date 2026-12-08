"""3MF input: packages written here (plain, other units, placements, parts in other files, slicer projects)
must load as the same geometry as the STL they were made from. Exit code 0 only if every check holds.

    python tests/threemf.py REPO OUTDIR
"""
import sys, os, math, zipfile
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[1])
import numpy as np
import synth
from stl2step import mesh as M
from stl2step import convert as C

out = sys.argv[2]
os.makedirs(out, exist_ok=True)
fails = []
CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
RELS = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/'
        '3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def mesh_xml(tris, scale=1.0):
    V, F = M.weld(tris)
    v = "".join('<vertex x="%r" y="%r" z="%r"/>' % tuple(p) for p in (V * scale).tolist())
    t = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(f) for f in F.tolist())
    return "<mesh><vertices>%s</vertices><triangles>%s</triangles></mesh>" % (v, t)


def model_xml(resources, build, unit="millimeter"):
    return ('<?xml version="1.0" encoding="UTF-8"?><model unit="%s" xmlns="%s" xmlns:p="%s"><resources>%s</resources>'
            '<build>%s</build></model>' % (unit, CORE, PROD, resources, build))


def write_3mf(name, root, extra=None, rels=True):
    path = os.path.join(out, name)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        if rels:
            z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", root)
        for n, data in (extra or {}).items():
            z.writestr(n, data)
    return path


def mat(lin=None, move=(0, 0, 0)):
    m = np.vstack([np.eye(3) if lin is None else np.asarray(lin, float), np.asarray(move, float)])
    return " ".join("%r" % x for x in m.ravel().tolist())


def expect(name, ok, detail=""):
    print("%-44s %s  %s" % (name, "ok  " if ok else "FAIL", detail), flush=True)
    if not ok:
        fails.append(name)


def bodies_of(path):
    mesh = M.load(path)
    bodies = mesh.split_bodies()
    return mesh, bodies


block = synth.tris_of(synth.PARTS["block"](), 0.02, 0.2)
ring = synth.tris_of(synth.PARTS["ring"](), 0.05, 0.3)
stl = os.path.join(out, "block.stl")
synth.write_stl(stl, block)
ref = M.load(stl)
vol = ref.volume()
near = lambda a, b: abs(a - b) <= 1e-6 * abs(b)

# --- one object, as the STL
p = write_3mf("plain.3mf", model_xml('<object id="1" type="model">%s</object>' % mesh_xml(block), '<item objectid="1"/>'))
m, b = bodies_of(p)
expect("plain", len(m.F) == len(ref.F) and m.closed and near(m.volume(), vol) and len(b) == 1, m.note)

# --- inches, and no relationships part
p = write_3mf("inch.3mf", model_xml('<object id="1">%s</object>' % mesh_xml(block, 1 / 25.4), '<item objectid="1"/>', "inch"),
              rels=False)
m, b = bodies_of(p)
expect("inch, no .rels", m.closed and near(m.volume(), vol), "volume %.3f / %.3f" % (m.volume(), vol))

# --- placements: a group of two copies (one mirrored), the group turned as a whole, plus the object itself
c, s = math.cos(0.3), math.sin(0.3)
turn = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
res = ('<object id="1">%s</object><object id="2"><components><component objectid="1" transform="%s"/>'
       '<component objectid="1" transform="%s"/></components></object>'
       % (mesh_xml(block), mat(move=(60, 0, 0)), mat([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], (-10, 0, 0))))
p = write_3mf("placed.3mf", model_xml(res, '<item objectid="2" transform="%s"/><item objectid="1"/>' % mat(turn, (0, 0, 100))))
m, b = bodies_of(p)
ok = len(b) == 3 and all(x.closed and near(x.volume(), vol) for x in b) and near(m.volume(), 3 * vol)
cen = sorted(tuple(np.round(x.V.mean(0), 2)) for x in b)
c0 = ref.V.mean(0)
exp = sorted(tuple(np.round(q, 2)) for q in (c0, (c0 + [60, 0, 0]) @ np.array(turn) + [0, 0, 100],
                                             (c0 * [-1, 1, 1] + [-10, 0, 0]) @ np.array(turn) + [0, 0, 100]))
expect("placements, mirror, nested turn", ok and np.allclose(cen, exp, atol=0.02), "bodies %d, volume x%.4f" % (len(b), m.volume() / vol))

# --- the mesh in another model part of the package, in centimetres
sub = model_xml('<object id="1">%s</object>' % mesh_xml(block, 0.1), "", "centimeter")
res = '<object id="5"><components><component objectid="1" p:path="/3D/Objects/o_1.model" transform="%s"/></components></object>' % mat(move=(7, 8, 9))
p = write_3mf("production.3mf", model_xml(res, '<item objectid="5"/>'), {"3D/Objects/o_1.model": sub})
m, b = bodies_of(p)
expect("part in another file, other units", m.closed and near(m.volume(), vol) and np.allclose(m.V.mean(0), c0 + [7, 8, 9], atol=1e-6),
       "volume %.3f" % m.volume())

# --- Bambu Studio / OrcaSlicer project: a modifier volume next to the real part
sub = model_xml('<object id="1">%s</object><object id="2">%s</object>' % (mesh_xml(block), mesh_xml(ring)), "")
res = ('<object id="3"><components><component objectid="1" p:path="/3D/Objects/o_1.model"/>'
       '<component objectid="2" p:path="/3D/Objects/o_1.model"/></components></object>')
cfg = ('<?xml version="1.0" encoding="UTF-8"?><config><object id="3"><part id="1" subtype="normal_part"/>'
       '<part id="2" subtype="modifier_part"/></object></config>')
p = write_3mf("bambu.3mf", model_xml(res, '<item objectid="3"/>'), {"3D/Objects/o_1.model": sub, "Metadata/model_settings.config": cfg})
m, b = bodies_of(p)
expect("slicer project: modifier part left out", len(b) == 1 and near(m.volume(), vol) and "atlandi" in m.note, m.note)

# --- PrusaSlicer project: all volumes in one mesh, told apart by triangle ranges
V1, F1 = M.weld(block)
V2, F2 = M.weld(ring)
both = np.concatenate([V1[F1], V2[F2]])
xml = ("<mesh><vertices>%s</vertices><triangles>%s</triangles></mesh>"
       % ("".join('<vertex x="%r" y="%r" z="%r"/>' % tuple(q) for q in both.reshape(-1, 3).tolist()),
          "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % (3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(both)))))
cfg = ('<?xml version="1.0" encoding="UTF-8"?><config><object id="1" instances_count="1">'
       '<volume firstid="0" lastid="%d"><metadata type="volume" key="volume_type" value="ModelPart"/></volume>'
       '<volume firstid="%d" lastid="%d"><metadata type="volume" key="volume_type" value="ParameterModifier"/></volume>'
       '</object></config>' % (len(F1) - 1, len(F1), len(both) - 1))
p = write_3mf("prusa.3mf", model_xml('<object id="1">%s</object>' % xml, '<item objectid="1"/>'), {"Metadata/Slic3r_PE_model.config": cfg})
m, b = bodies_of(p)
expect("slicer project: modifier range left out", len(b) == 1 and len(m.F) == len(F1) and near(m.volume(), vol), m.note)

# --- support objects are not the model; nothing left is an error with a clear message
res = '<object id="1">%s</object><object id="2" type="support">%s</object>' % (mesh_xml(block), mesh_xml(ring))
p = write_3mf("support.3mf", model_xml(res, '<item objectid="1"/><item objectid="2"/>'))
m, b = bodies_of(p)
expect("support object left out", len(b) == 1 and near(m.volume(), vol), m.note)
for name, make in (("empty build", lambda: write_3mf("empty.3mf", model_xml('<object id="1">%s</object>' % mesh_xml(block), ""))),
                   ("not a package", lambda: stl[:-4] + "_copy.3mf")):
    if name == "not a package":
        with open(stl, "rb") as a, open(make(), "wb") as bfh:
            bfh.write(a.read())
    try:
        M.load(make())
        expect(name, False, "no error")
    except ValueError as e:
        expect(name, "3MF" in str(e), str(e))

# --- the whole way to STEP
p = os.path.join(out, "plain.3mf")
rep = C.convert(p, p[:-4] + ".step", C.Options(tol=0.01), log=lambda s: None)
expect("convert: block", rep["valid"] and rep["kinds"] == {"plane": 8, "cylinder": 7}, "faces %d %s" % (rep["faces"], rep["kinds"]))
p = os.path.join(out, "placed.3mf")
rep = C.convert(p, p[:-4] + ".step", C.Options(tol=0.01, merge=False), log=lambda s: None)
expect("convert: three placed copies", rep["valid"] and rep["solids"] == 3 and rep["faces"] == 45, "solids %d faces %d" % (rep["solids"], rep["faces"]))

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
