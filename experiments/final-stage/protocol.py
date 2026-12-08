"""Identities and pairings fixed before inspecting the new measurements."""

from pathlib import Path
import json
import os

BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["CF_ROOT"])
HELD = ROOT / "runs/heldout-eval"
OLD = ROOT / "runs/cache-stage-20261207"
ARMS = ("D2+C1_120", "D2", "C1_120", "D2+C1_112")
REF = ("causal_sliding", "attention", "capped", "mixture", "causal_official_long")
FACTORS = dict(zip(ARMS, (1.20, 1.0, 1.20, 1.12)), attention=1.0, D1=1.0)
CAMERA = {
    78: ("zoom_in", "log_scale", 8),
    838: ("zoom_out", "log_scale", -8),
    842: ("pull_out", "log_scale", -8),
    252: ("pan_right", "center_dx_px", -8),
    248: ("static", "grid_px", 1),
}
POLICY = dict(
    min_motion_fraction=0.5,
    min_flow=6.0,
    min_videos=18,
    min_mean_flow=20.0,
    max_exact=0,
    min_hits=88,
    max_dit_mib=9500,
    prefix_count=20,
    color_indicators=["extreme_pct", "channel_bias_pct"],
    color_failure="positive lower 95% paired bound on either late color indicator vs attention",
    priority=[["D2+C1_120", 2.0, 0.30], ["D2+C1_112", 1.0, 0.0]],
    fallback="HG3 then max(dino/0.5 + musiq/1.5 + 0.5*clip_margin_x100)",
    draws=20000,
    rng=20261130,
)


def read(filename):
    return Path(filename).read_text(encoding="utf-8-sig")


def load(filename):
    return json.loads(read(filename))


def save(filename, data):
    filename.parent.mkdir(exist_ok=True, parents=True)
    tmp = filename.with_suffix(".part")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp.replace(filename)


def prompts(rep):
    assert rep in (1, 2)
    src = HELD / "prompts_heldout.json"
    assert src.read_bytes() == (BASE / "reference/prompts_heldout.json").read_bytes()
    rows = load(src)
    assert (
        len(rows)
        == len({p["id"] for p in rows})
        == len({p["prompt"] for p in rows})
        == 20
    )
    assert all(
        p["seed"] == 48000 + p["source_line"] and p["id"] == 1000 + p["source_line"]
        for p in rows
    )
    return [dict(p, seed=p["seed"] + (rep - 1) * 10000) for p in rows]


def folder(rep):
    return BASE / f"seed{rep}"


def check_arm(rep, arm):
    if rep == 1:
        assert arm in (*ARMS, "D1")
    else:
        assert rep == 2 and arm in (
            "attention",
            load(BASE / "summary/decision.json")["primary"],
        )


def original(rep):
    return HELD / "deep/output" if rep == 1 else folder(2)


def identity(rep, p, arm):
    return dict(rep=rep, id=p["id"], seed=p["seed"], arm=arm)


def verify(data, p, arm):
    assert (data["id"], data["seed"], data["method"]) == (p["id"], p["seed"], arm)
