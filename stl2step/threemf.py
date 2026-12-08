"""3MF reading (standard library + numpy): the meshes of a 3MF package as triangles in millimetres.

A 3MF file is a ZIP archive with one or more XML "model" parts. A model lists objects (a mesh, or a group of
other objects, each with a placement) and the build: which objects are actually printed, and where. What is
read here: the build items with all their components, placements and units, including objects kept in other
model parts of the package (the "production" extension that slicers use for their project files).

Left out: colours and materials, beam lattices, slices, and whatever is not part of the model itself: support
objects and the modifier / negative / support-painting volumes of slicer projects.
"""
import posixpath
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

UNITS = {"micron": 1e-3, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
MAX_PART = 4 << 30             # bytes of one unpacked part; far beyond any real model, stops a zip bomb
MAX_DEPTH = 32                 # nesting of components
SKIPPED_TYPES = ("support", "solidsupport", "other")


class _Object:
    __slots__ = ("type", "V", "F", "comps", "ranges")

    def __init__(self, kind):
        self.type = kind
        self.V = None
        self.F = None
        self.comps = []            # (object id, matrix or None, model part or None)
        self.ranges = None         # triangle ranges that are real model parts (PrusaSlicer); None = all


class _Model:
    __slots__ = ("scale", "objects", "items")

    def __init__(self):
        self.scale = 1.0
        self.objects = {}
        self.items = []            # (object id, matrix or None, model part or None)


def _matrix(text):
    """A 3MF transform: twelve numbers, a 4 x 3 matrix for row vectors (three rows turn, the last one moves)."""
    if not text or not text.strip():
        return None
    m = np.array(text.split(), dtype=np.float64)
    if m.size != 12:
        raise ValueError("3MF: gecersiz donusum matrisi (%d sayi)" % m.size)
    return m.reshape(4, 3)


def _chain(first, then):
    """The placement that applies `first` and then `then`."""
    if first is None:
        return then
    if then is None:
        return first
    return np.vstack([first[:3] @ then[:3], first[3] @ then[:3] + then[3]])


def _prefixed(elem, name):
    """An attribute that lives in an extension namespace (p:path), by its local name."""
    for key, value in elem.attrib.items():
        if key.rsplit("}", 1)[-1] == name:
            return value
    return None


def _part_name(path, base="/"):
    """Name of a part inside the archive, from a reference that may be absolute or relative."""
    return posixpath.normpath(posixpath.join(posixpath.dirname(base), path)).lstrip("/")


def _open(zf, name):
    try:
        info = zf.getinfo(name)
    except KeyError:
        low = {n.lower(): n for n in zf.namelist()}          # part names are case-insensitive
        if name.lower() not in low:
            raise ValueError("3MF: paket icinde '%s' yok" % name)
        info = zf.getinfo(low[name.lower()])
    if info.file_size > MAX_PART:
        raise ValueError("3MF: '%s' cok buyuk" % name)
    return zf.open(info)


def _parse_model(zf, name):
    model = _Model()
    ns = None
    obj = None
    with _open(zf, name) as fh:
        if b"<!DOCTYPE" in fh.read(4096):                     # the format forbids it; entities could explode
            raise ValueError("3MF: '%s' icinde DTD var, okunmadi" % name)
        fh.seek(0)
        for event, el in ET.iterparse(fh, events=("start", "end")):
            if ns is None:                                    # the root element
                if el.tag.rsplit("}", 1)[-1] != "model":
                    raise ValueError("3MF: '%s' bir model dosyasi degil" % name)
                ns = el.tag[:-len("model")]
                unit = el.get("unit", "millimeter")
                if unit not in UNITS:
                    raise ValueError("3MF: bilinmeyen birim '%s'" % unit)
                model.scale = UNITS[unit]
                continue
            if not el.tag.startswith(ns) or ("}" in el.tag[len(ns):]):
                continue                                      # an extension's element
            tag = el.tag[len(ns):]
            if event == "start":
                if tag == "object":
                    obj = _Object(el.get("type", "model"))
                    model.objects[el.get("id")] = obj
                continue
            if tag == "vertices" and obj is not None:
                obj.V = np.array([(v.get("x"), v.get("y"), v.get("z")) for v in el], dtype=np.float64).reshape(-1, 3)
                el.clear()
            elif tag == "triangles" and obj is not None:
                obj.F = np.array([(t.get("v1"), t.get("v2"), t.get("v3")) for t in el], dtype=np.int64).reshape(-1, 3)
                el.clear()
            elif tag == "component" and obj is not None:
                obj.comps.append((el.get("objectid"), _matrix(el.get("transform")), _prefixed(el, "path")))
            elif tag == "item":
                model.items.append((el.get("objectid"), _matrix(el.get("transform")), _prefixed(el, "path")))
            elif tag == "object":
                if obj.F is not None and len(obj.F) and (obj.V is None or obj.F.min() < 0 or obj.F.max() >= len(obj.V)):
                    raise ValueError("3MF: bir ucgen olmayan bir koseyi gosteriyor")
                obj = None
                el.clear()
    if ns is None:
        raise ValueError("3MF: '%s' bos" % name)
    return model


def _root_model(zf):
    """The model part the package points to; the usual name if the relationships are missing."""
    try:
        with _open(zf, "_rels/.rels") as fh:
            for el in ET.parse(fh).getroot():
                if el.get("Type") == MODEL_REL and el.get("Target"):
                    return _part_name(el.get("Target"))
    except (ValueError, ET.ParseError):
        pass
    names = zf.namelist()
    for n in names:
        if n.lower() == "3d/3dmodel.model":
            return n
    models = [n for n in names if n.lower().endswith(".model")]
    if not models:
        raise ValueError("3MF: paket icinde model dosyasi yok")
    return models[0]


def _slicer_notes(zf):
    """What slicer project files say about volumes that are not part of the model.

    Returns (skip, ranges):
      skip    set of (build object id, component object id): Bambu Studio / OrcaSlicer parts that are
              modifiers, negative volumes or support painting helpers
      ranges  {object id: [(first triangle, last triangle), ...]}: PrusaSlicer keeps all volumes of an object
              in one mesh; these are the triangle ranges of its real model parts
    """
    skip, ranges = set(), {}
    low = {n.lower(): n for n in zf.namelist()}

    def root_of(name):
        if name not in low:
            return None
        try:
            with _open(zf, low[name]) as fh:
                if b"<!DOCTYPE" in fh.read(4096):
                    return None
                fh.seek(0)
                return ET.parse(fh).getroot()
        except (ET.ParseError, ValueError):
            return None

    root = root_of("metadata/model_settings.config")
    if root is not None:
        for o in root.iter("object"):
            for p in o.iter("part"):
                if p.get("subtype", "normal_part") != "normal_part":
                    skip.add((o.get("id"), p.get("id")))
    root = root_of("metadata/slic3r_pe_model.config")
    if root is not None:
        for o in root.iter("object"):
            keep, dropped = [], False
            for v in o.iter("volume"):
                meta = {m.get("key"): m.get("value") for m in v.iter("metadata") if m.get("type") == "volume"}
                real = meta.get("volume_type", "ModelPart") == "ModelPart" and meta.get("modifier", "0") != "1"
                try:
                    span = (int(v.get("firstid")), int(v.get("lastid")))
                except (TypeError, ValueError):
                    keep, dropped = [], False
                    break
                if real:
                    keep.append(span)
                else:
                    dropped = True
            if dropped:
                ranges[o.get("id")] = keep
    return skip, ranges


def read_3mf(path):
    """Return (parts, notes): `parts` is a list of (n, 3, 3) float64 triangle arrays in millimetres, one per
    placed mesh, each in its final position; `notes` is a dict of counts for the log."""
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError("3MF dosyasi okunamadi (gecerli bir ZIP paketi degil)")
    with zf:
        root_name = _root_model(zf)
        skip, ranges = _slicer_notes(zf)
        models = {}

        def model_of(name):
            if name not in models:
                models[name] = _parse_model(zf, name)
            return models[name]

        root = model_of(root_name)
        parts = []
        notes = dict(items=0, skipped=0)

        def collect(name, oid, m, depth, owner):
            model = model_of(name)
            obj = model.objects.get(oid)
            if obj is None:
                raise ValueError("3MF: %s numarali nesne bulunamadi" % oid)
            if depth > MAX_DEPTH:
                raise ValueError("3MF: bilesenler ic ice cok derin (dongu olabilir)")
            if obj.type in SKIPPED_TYPES:
                notes["skipped"] += 1
                return
            if obj.V is not None and obj.F is not None and len(obj.F):
                F = obj.F
                spans = ranges.get(oid) if name == root_name else None
                if spans is not None:
                    keep = np.zeros(len(F), bool)
                    for a, b in spans:
                        keep[max(a, 0):b + 1] = True
                    if not keep.all():
                        notes["skipped"] += 1
                    F = F[keep]
                if len(F):
                    T = obj.V[F]
                    if m is not None:
                        T = T @ m[:3] + m[3]
                        if np.linalg.det(m[:3]) < 0:              # a mirror turns every triangle inside out
                            T = T[:, ::-1]
                    parts.append(np.ascontiguousarray(T * root.scale))
            for cid, cm, cpath in obj.comps:
                if (owner or oid, cid) in skip:
                    notes["skipped"] += 1
                    continue
                cname = _part_name(cpath, "/" + name) if cpath else name
                cm = _chain(cm, m)
                sub = model_of(cname)
                if sub.scale != model.scale:                      # a part in other units than the one using it
                    cm = _chain(np.vstack([np.eye(3) * (sub.scale / model.scale), np.zeros(3)]), cm)
                collect(cname, cid, cm, depth + 1, owner or oid)

        for oid, m, ipath in root.items:
            notes["items"] += 1
            name = _part_name(ipath, "/" + root_name) if ipath else root_name
            sub = model_of(name)
            if sub.scale != root.scale:
                m = _chain(np.vstack([np.eye(3) * (sub.scale / root.scale), np.zeros(3)]), m)
            collect(name, oid, m, 0, None)
    if not parts:
        raise ValueError("3MF dosyasinda ucgen bulunamadi (yapi listesi bos ya da yalnizca yardimci hacimler var)")
    notes["parts"] = len(parts)
    return parts, notes
