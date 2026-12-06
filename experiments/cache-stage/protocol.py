"""Shared identities and paths for the paired cache experiment."""

import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ["CF_ROOT"])
PILOT = ROOT / "runs/segment-pilot-20261124"
HELD = ROOT / "runs/heldout-eval"
OUT = BASE / "output"


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def save(file, data):
    tmp = file.with_suffix(".partial")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(file)


def prompts(split):
    assert split in ("dev", "heldout")
    dev = split == "dev"
    name = "prompts.json" if dev else "prompts_heldout.json"
    rows = read((PILOT if dev else HELD) / name)
    assert rows == read(BASE / "reference" / name)
    if dev:
        assert rows == read(ROOT / "runs/routing-S1/prompts.json")
        assert rows == read(ROOT / "runs/position-A1/prompts.json")
    assert (
        len(rows)
        == len({p["id"] for p in rows})
        == len({p["prompt"] for p in rows})
        == (12 if dev else 20)
    )
    for p in rows:
        assert p["seed"] == (24000 + p["id"] if dev else 48000 + p["source_line"])
    return rows


def reference(split):
    return (PILOT if split == "dev" else HELD / "deep") / "output"


def options(arm):
    parts = arm.split("+")
    ds = [x for x in parts if x in ("D1", "D2")]
    gate = [x for x in parts if x in ("S2", "S2_085")]
    scales = {"C1": 1.15, "C1_110": 1.10, "C1_120": 1.20, "C1_125": 1.25}
    cross = [x for x in parts if x in scales]
    assert (
        len(ds) + len(gate) + len(cross) == len(parts)
        and max(map(len, (ds, gate, cross))) == 1
    )
    return dict(
        ds=bool(ds),
        corrected="D2" in ds,
        threshold=(0.75 if "S2" in gate else 0.85) if gate else None,
        scale=scales[cross[0]] if cross else 1.0,
    )
