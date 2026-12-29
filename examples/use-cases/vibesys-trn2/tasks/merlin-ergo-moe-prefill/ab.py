"""A/B of merlin's moe_ep_prefill: the pristine kernel files (BASE) against a candidate's, with the bench
of micro-benchmarks/merlin-ergo-moe-prefill. Only the files of KERNELS are taken from the candidate;
bench, inputs, table builder and everything else come from BASE."""
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(os.environ.get("MERLIN_BASE_TREE", "/opt/merlin-base"))
BENCH = Path(os.environ.get("MERLIN_BENCH", "/opt/vibesys-trn2/bench.py"))
CACHE = Path(os.environ.get("AB_CACHE", str(Path.home() / "ab-cache")))
OPS = "merlin/serving/ergo/neuron/ops"
KERNELS = ("moe_prefill_nki.py", "moe_prefill_tables_nki.py")


def candidate_tree(candidate):
    """BASE with the candidate's kernel files, in a new directory."""
    tree = Path(tempfile.mkdtemp(prefix="ab-head-")) / "tree"
    shutil.copytree(BASE, tree, symlinks=True)
    for name in KERNELS:
        source = Path(candidate) / OPS / name
        if source.is_symlink() or not source.is_file():
            raise SystemExit(f"refused: {name} is not a regular file")
        shutil.copyfile(source, tree / OPS / name)
    return tree


def cache_dir(side, tree):
    """The compile cache of one side. The NKI cache keys a kernel on the source text of its entry function only, so an
    edit in a helper would silently run the kernel of an earlier candidate: every set of kernel files gets its own."""
    if side == "base":
        return CACHE / side
    h = hashlib.sha256(b"".join((tree / OPS / name).read_bytes() for name in KERNELS))
    return CACHE / f"{side}-{h.hexdigest()[:16]}"


def run(candidate, *, rounds, cases, wfmt, iters, timeout=3000):
    """{config: {base_us, head_us, ..., change_pct, bitwise_equal}} over alternating rounds."""
    import torch

    trees = {"base": BASE, "head": candidate_tree(candidate)}
    work = Path(tempfile.mkdtemp(prefix="ab-"))
    (work / "outs").mkdir()
    medians, equal = {}, {}
    for r in range(rounds):
        for side, tree in trees.items():
            out = work / f"r{r}-{side}.json"
            env = dict(os.environ, PYTHONPATH=str(tree), SIDE=side, OUT=str(out), OUTS_DIR=str(work / "outs"),
                       CASES=cases, WFMT=wfmt, ITERS=str(iters),
                       NEURON_LIBTORCH_CACHE_ROOT=str(cache_dir(side, tree)),
                       NEURON_RT_DISABLE_EXECUTION_BARRIER="1")
            env.setdefault("NEURON_RT_VISIBLE_CORES", "0")
            env.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62182")
            done = subprocess.run([sys.executable, str(BENCH)], env=env, capture_output=True, text=True,
                                  timeout=timeout)
            if done.returncode:
                raise SystemExit(f"{side} bench failed:\n{(done.stderr or done.stdout)[-4000:]}")
            for row in json.loads(out.read_text()):
                medians.setdefault(row["config"], {}).setdefault(side, []).append(row["us_median"])
        for config in medians:
            a, b = (torch.load(work / "outs" / f"{config}-{s}.pt") for s in ("base", "head"))
            same = a.shape == b.shape and bool(torch.equal(a, b))
            equal[config] = equal.get(config, True) and same
    report = {}
    for config, sides in medians.items():
        base, head = statistics.median(sides["base"]), statistics.median(sides["head"])
        report[config] = {"base_us": base, "head_us": head,
                          "base_range_us": [min(sides["base"]), max(sides["base"])],
                          "head_range_us": [min(sides["head"]), max(sides["head"])],
                          "change_pct": round((head / base - 1) * 100, 2), "bitwise_equal": equal[config]}
    return report
