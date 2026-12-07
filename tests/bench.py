"""Benchmark on real STL files: converts every *.stl in a folder and compares the face counts with the
recorded ones (tests/bench_expected.json). The models themselves are not part of the repository.

    python tests/bench.py FOLDER [--jobs 4] [--timeout 2400] [--only TEXT] [--cache DIR] [--update]

--cache DIR  keeps the recognised surfaces of every body between runs (a test aid: recognition is the slow
             part, so work on the solid-building stage can be repeated in seconds). Delete the folder after
             any change to mesh.py, prims.py or segment.py.
--update     writes the measured face counts as the new expectation.
Exit code 0 only if every file is verified and no file has more than 5 % more faces than recorded.
"""
import sys, os, json, time, subprocess, hashlib, pickle, argparse, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXPECTED = os.path.join(HERE, "bench_expected.json")


def one(path, cache, out):
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, ROOT)
    from stl2step import convert as C
    if cache:
        os.makedirs(cache, exist_ok=True)
        plain = C._segment

        def cached(mesh, opt, log, curved):
            fn = os.path.join(cache, "seg_%d_%s_%s.pkl" % (len(mesh.F), curved, hashlib.md5(mesh.V.tobytes()).hexdigest()[:10]))
            if curved and os.path.exists(fn):
                from stl2step.segment import Segmenter
                seg = Segmenter(mesh, opt.tol, smooth_deg=opt.smooth_deg, log=log, max_seconds=opt.max_seconds, sag=opt.sag)
                with open(fn, "rb") as fh:
                    return seg, pickle.load(fh)
            seg, regions = plain(mesh, opt, log, curved)
            if curved:
                with open(fn, "wb") as fh:
                    pickle.dump(regions, fh)
            return seg, regions
        C._segment = cached
    lines = []
    t0 = time.time()
    rep = C.convert(path, os.path.join(out, os.path.splitext(os.path.basename(path))[0] + ".step"), C.Options(), log=lines.append)
    notes = [l.strip() for l in lines if "UYARI" in l or "guvenilir degil" in l]
    print("BENCH " + json.dumps(dict(faces=rep["faces"], kinds=rep["kinds"], solids=rep["solids"], bodies=len(rep["bodies"]),
                                     valid=bool(rep["valid"]), max_dev=round(rep["max_dev"], 5), tris=rep["tris"],
                                     seconds=round(time.time() - t0, 1), notes=notes[:6])))


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=2400.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--one", default="")
    a = ap.parse_args()
    out = a.out or os.path.join(tempfile.gettempdir(), "stl2step_bench")
    os.makedirs(out, exist_ok=True)
    if a.one:
        return one(a.one, a.cache, out)
    files = sorted(os.path.join(a.folder, f) for f in os.listdir(a.folder)
                   if f.lower().endswith(".stl") and a.only.lower() in f.lower())
    expected = json.load(open(EXPECTED, encoding="utf-8")) if os.path.exists(EXPECTED) else {}

    def run(f):
        cmd = [sys.executable, "-I", "-u", os.path.abspath(__file__), a.folder, "--one", f, "--out", out]
        if a.cache:
            cmd += ["--cache", a.cache]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.timeout)
        except subprocess.TimeoutExpired:
            return f, dict(error="time limit (%.0f s)" % a.timeout)
        for line in p.stdout.splitlines():
            if line.startswith("BENCH "):
                return f, json.loads(line[6:])
        tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
        return f, dict(error="%s (%.0f s)" % (tail[0][:120], time.time() - t0))

    failed = 0
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for f, r in (fu.result() for fu in as_completed([ex.submit(run, f) for f in files])):
            name = os.path.basename(f)
            results[name] = r
            want = expected.get(name, {}).get("faces")
            if "error" in r:
                status = "ERROR " + r["error"]
                if want is not None:
                    failed += 1
            else:
                curved = sum(v for k, v in r["kinds"].items() if k != "plane")
                status = "%6d faces (%5d curved) %d solid(s)/%d  dev %.4f  %6.0f s" % (
                    r["faces"], curved, r["solids"], r["bodies"], r["max_dev"], r["seconds"])
                if not r["valid"]:
                    status += "  NOT VERIFIED"
                    failed += 1
                elif want is not None and r["faces"] > 1.05 * want:
                    status += "  WORSE (recorded %d)" % want
                    failed += 1
                elif want is not None and r["faces"] < 0.95 * want:
                    status += "  better (recorded %d)" % want
                for n in r["notes"]:
                    status += "\n      " + n
            print("%-48s %s" % (name[:48], status), flush=True)
    if a.update:
        for name, r in results.items():
            if "error" not in r and r["valid"]:
                expected[name] = dict(faces=r["faces"], solids=r["solids"])
        with open(EXPECTED, "w", encoding="utf-8") as fh:
            json.dump(expected, fh, indent=1, sort_keys=True, ensure_ascii=False)
        print("recorded:", EXPECTED)
    print("failed: %d" % failed if failed else "all ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
