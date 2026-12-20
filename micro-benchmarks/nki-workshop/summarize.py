"""Collect what run.sh wrote into RESULT_DIR/nki-workshop-result.json and print a short table.

  python3 summarize.py <RESULT_DIR>

Standard library only, so it runs on the host. cases.jsonl and cores.jsonl come from workshop.py, collectives/*.json
from nccom-test; a nccom-test entry without busbw (a size the rank count does not divide) is dropped.
"""
import glob
import json
import os
import sys

d = sys.argv[1]


def lines(name):
    p = os.path.join(d, name)
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


cases, cores = lines("cases.jsonl"), lines("cores.jsonl")
coll = {}
for p in sorted(glob.glob(os.path.join(d, "collectives", "*_r*.json"))):
    op, r = os.path.basename(p)[:-5].rsplit("_r", 1)
    rows = [x for x in json.load(open(p))["results"] if "busbw(GB/s)" in x]
    coll.setdefault(op, {})[int(r)] = [{"bytes": x["size(B)"], "us": x["time:avg(us)"], "busbw_gbps": x["busbw(GB/s)"]} for x in rows]
json.dump({"cases": cases, "cores": cores, "collectives": coll}, open(os.path.join(d, "nki-workshop-result.json"), "w"), indent=1)

bad = [c["case"] for c in cases if not c.get("correct")]
print(f"[INFO] {len(cases) - len(bad)}/{len(cases)} cases match NumPy" + (f"; not matching: {' '.join(bad)}" if bad else ""))
for c in cases:
    print(f"  {c['chapter']:14s} {c['case']:36s} {c.get('device_us_mean', float('nan')):9.1f} us")
for c in cores:
    print(f"  cores {c['case']:22s} {len(c['cores']):3d} cores  slowest {c['max_ms']:.3f} ms per execution")
for op, by in coll.items():
    for r, rows in sorted(by.items()):
        if rows:
            top = rows[-1]
            print(f"  {op:15s} {r:3d} ranks  {top['bytes'] >> 20:5d} MiB  {top['us']:9.1f} us  busbw {top['busbw_gbps']:.1f} GB/s")
print(f"[INFO] wrote {os.path.join(d, 'nki-workshop-result.json')}")
sys.exit(1 if bad else 0)
