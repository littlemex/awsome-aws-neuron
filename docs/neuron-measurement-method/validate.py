#!/usr/bin/env python3
"""Validate every measurement-method rule record in this directory against
its JSON Schema.

This script has no dependency on Neuron hardware or the Neuron SDK -- it
only parses YAML/JSON and checks shapes. It is meant to run in CI
(.github/workflows/nki-lessons-validate.yml) or on any machine with Python
and the two packages below; it must NOT be treated as a substitute for the
real-hardware verification this repository requires for example code (see
AGENTS.md) -- it only checks that a rule record is well-formed and
internally consistent, not that its claims are true.

Usage:
    pip install pyyaml jsonschema
    python3 docs/neuron-measurement-method/validate.py

Exit code 0 means every record validated; non-zero means at least one did
not, with every failure printed (not just the first).
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml is required (`pip install pyyaml`)", file=sys.stderr)
    sys.exit(2)

try:
    import jsonschema
except ImportError:
    print("ERROR: jsonschema is required (`pip install jsonschema`)", file=sys.stderr)
    sys.exit(2)

HERE = pathlib.Path(__file__).resolve().parent
LESSONS_DIR = HERE.parent / "nki-lessons"

_MS_WORD_RE = re.compile(r"(?<![a-zA-Z])ms(?![a-zA-Z])")


def load_schema(name: str) -> dict:
    with open(HERE / name, "r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path: pathlib.Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _mentions_timing_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    for k in keywords:
        if k == "ms":
            if _MS_WORD_RE.search(text):
                return True
        elif k in text:
            return True
    return False


def check_evidence_sync_method(record: dict, path: pathlib.Path, errors: list[str]) -> None:
    """Same rule as docs/nki-lessons/validate.py's check: any evidence item
    whose how_measured describes a timing/bandwidth number must either name
    a recognizable sync method, or explicitly disclose that the sync method
    is not stated/not reconciled."""
    known_methods = ("tiny-readback", "full-readback", "device-profile", "quoted-spec")
    explicit_gap_disclosures = ("sync method not stated", "sync method is not stated", "not reconciled")
    looks_like_timing = ("ms", "GB/s", "bandwidth", "latency", "GBps")
    for i, ev in enumerate(record.get("evidence", [])):
        how = ev.get("how_measured", "")
        unit = ev.get("unit", "")
        note = ev.get("note", "")
        is_timing_like = _mentions_timing_keyword(unit, looks_like_timing) or _mentions_timing_keyword(
            how, looks_like_timing
        )
        names_method = any(m in how for m in known_methods)
        discloses_gap = any(d in how or d in note for d in explicit_gap_disclosures)
        if is_timing_like and not (names_method or discloses_gap):
            errors.append(
                f"{path.name}: evidence[{i}] looks like a timing/bandwidth number "
                f"(unit={unit!r}) but how_measured={how!r} does not name a known "
                f"sync method ({', '.join(known_methods)}) and does not explicitly "
                "disclose that the sync method is unstated/unreconciled -- refuse "
                "to quote this number until one of those is true."
            )


def known_ids() -> set[str]:
    """A rule's `related` field may point at another rule in this directory
    or at a lesson record in docs/nki-lessons/ -- both are valid targets."""
    ids: set[str] = set()
    for p in sorted(HERE.glob("*.yaml")):
        if p.name == "_template.yaml":
            continue
        ids.add(load_yaml(p)["id"])
    if LESSONS_DIR.exists():
        for p in sorted(LESSONS_DIR.glob("*.yaml")):
            if p.name in ("_template.yaml", "benchmark-result-template.yaml", "general-purpose-knowhow.yaml"):
                continue
            ids.add(load_yaml(p)["id"])
    return ids


def main() -> int:
    schema = load_schema("schema.json")
    errors: list[str] = []
    valid_ids = known_ids()

    for path in sorted(HERE.glob("*.yaml")):
        if path.name == "_template.yaml":
            continue
        record = load_yaml(path)
        try:
            jsonschema.validate(instance=record, schema=schema)
        except jsonschema.ValidationError as e:
            errors.append(f"{path.name}: {e.message} (at {list(e.absolute_path)})")
            continue
        check_evidence_sync_method(record, path, errors)
        for rid in record.get("related", []):
            if rid not in valid_ids:
                errors.append(f"{path.name}: related id {rid!r} does not match any known rule or lesson id")

    if errors:
        print(f"FAILED: {len(errors)} problem(s) found:\n", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("OK: all measurement-method rule records validated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
