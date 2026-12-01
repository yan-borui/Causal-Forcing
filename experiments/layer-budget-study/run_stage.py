import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from generate import generate, load_pipeline, OUT


stage = sys.argv[1]
pilot = Path("../segment-pilot-20261124")
baseline = pilot if stage != "C" else Path("../quota-replication-20261124")
prompts = json.loads((baseline / "prompts.json").read_text())
Path("prompts.json").write_text(json.dumps(prompts))
alloc = {}


def register(name, history, sinks=None):
    history = list(map(int, history))
    sinks = sinks or [10] * 30
    assert len(history) == 30 and all(0 <= h <= 6240 for h in history)
    assert all(1560 * s + 6240 + h <= 28080 for s, h in zip(sinks, history))
    assert sum(history) == (78000 if stage == "A" else 93600)
    alloc[name] = dict(history=history, sinks=sinks)


groups = ["shallow", "mid", "deep"]
if stage == "A":
    for i, group in enumerate(groups):
        register("starve_" + group, [1560 if j // 10 == i else 3120 for j in range(30)])
elif stage == "B":
    rows = sorted(
        (
            r
            for r in csv.DictReader(Path("layer-distribution.csv").open())
            if r["window"] == "20-30s"
        ),
        key=lambda r: int(r["layer"]),
    )
    assert [int(r["layer"]) for r in rows] == list(range(30))
    for name, key in [("entropy", "entropy_norm"), ("coverage", "effective_frames")]:
        x = np.array([float(r[key]) for r in rows])
        d = x - x.mean()
        raw = 3120 + 2080 * d / max(abs(d))
        ints = np.floor(raw).astype(int)
        ints[np.argsort(-(raw - ints), kind="stable")[: 93600 - sum(ints)]] += 1
        register("alloc_" + name, ints)
    effects = json.loads(Path("effects-A.json").read_text())
    diffs = np.array([effects["starve_" + g] for g in groups])
    if np.all(np.abs(diffs) < [0.3, 0.3, 3.0]):
        register(
            "alloc_sink",
            [1560] * 10 + [3120] * 10 + [4680] * 10,
            [11] * 10 + [10] * 10 + [9] * 10,
        )
    else:
        # Scale metrics with the declared non-regression margins. Stable ordering breaks ties.
        rank = np.argsort((diffs / [0.3, 0.3, 3.0]).mean(axis=1), kind="stable")
        register(
            "alloc_causal",
            [
                4680 if j // 10 == rank[0] else 1560 if j // 10 == rank[-1] else 3120
                for j in range(30)
            ],
        )
elif stage == "C":
    winner = Path("winner.txt").read_text().strip()
    alloc[winner] = json.loads(Path("allocations-B.json").read_text())[winner]
else:
    raise ValueError(stage)

for name in ["allocations", "allocations-" + stage]:
    Path(name + ".json").write_text(json.dumps(alloc, indent=2))
Path("methods.json").write_text(json.dumps(list(alloc)))
for name in ("videos", "prefix", "meta", "traces"):
    (OUT / name).mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
pipe, low_memory = load_pipeline()
for i, prompt in enumerate(prompts):
    methods = list(alloc)
    for method in methods[i % len(methods) :] + methods[: i % len(methods)]:
        generate(pipe, low_memory, prompt, method)
        stem = f"{prompt['id']:03d}"
        ref = baseline / "output"

        def prefix(folder, arm):
            return torch.load(
                folder / "prefix" / f"{stem}-{arm}.pt",
                map_location="cpu",
                weights_only=True,
            )

        def meta(folder, arm):
            return json.loads((folder / "meta" / f"{stem}-{arm}.json").read_text())

        new, original = meta(OUT, method), meta(ref, "attention")
        assert (
            new["seed"] == original["seed"] == prompt["seed"] and new["events"] == 510
        )
        assert new["initial_noise_sample"] == original["initial_noise_sample"]
        assert torch.equal(prefix(OUT, method), prefix(ref, "attention"))
        print("PREFIX EXACT", stem, method, flush=True)
