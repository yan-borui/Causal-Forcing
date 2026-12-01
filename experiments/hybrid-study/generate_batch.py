import json
import sys
from pathlib import Path
import torch
from generate import generate, load_pipeline, OUT

seed = int(sys.argv[1])
ref = Path(
    "../" + ("segment-pilot-20261124" if seed == 1 else "quota-replication-20261124")
)
prompts = json.loads((ref / "prompts.json").read_text())
arms = (
    [
        "hybrid_mid_deep",
        "hybrid_mid_only",
        "hybrid_deep_only",
        "funnel_1.5x",
        "funnel_2.0x",
    ]
    if seed == 1
    else json.loads(Path("../hybrid-study/winners.json").read_text())
)
Path("methods.json").write_text(json.dumps(arms))
Path("prompts.json").write_text(json.dumps(prompts))
for name in ["videos", "meta", "prefix", "traces"]:
    (OUT / name).mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
pipe, low = load_pipeline()
for i, p in enumerate(prompts):
    stem = f"{p['id']:03d}"
    original = torch.load(
        ref / "output/prefix" / f"{stem}-attention.pt",
        map_location="cpu",
        weights_only=True,
    )
    meta = json.loads((ref / "output/meta" / f"{stem}-attention.json").read_text())
    for arm in arms[i % len(arms) :] + arms[: i % len(arms)]:
        generate(pipe, low, p, arm)
        row = json.loads((OUT / "meta" / f"{stem}-{arm}.json").read_text())
        assert (
            row["seed"] == meta["seed"] == p["seed"]
            and row["initial_noise_sample"] == meta["initial_noise_sample"]
        )
        assert (
            row["events"] == 510
            and row["old_tokens"] == [3120, 3120]
            and row["cache_tokens"] == [24960, 24960]
        )
        assert torch.equal(
            original,
            torch.load(
                OUT / "prefix" / f"{stem}-{arm}.pt",
                map_location="cpu",
                weights_only=True,
            ),
        )
        print("PAIRED", stem, arm, flush=True)
