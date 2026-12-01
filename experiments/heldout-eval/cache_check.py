"""Repeat the source-frame quota audit on held-out traces using the development definitions."""

import gzip
import json
import sys
from collections import defaultdict

import numpy as np

from summarize import BASE, OUT, read, save

sys.path.insert(0, str(BASE.parent / "cache-analysis"))
from quota_effects import BUDGET, measure


def main():
    prompts = read(BASE / "prompts_heldout.json")
    events, by_video = [], []
    policy = defaultdict(int)
    expected = {(layer, q) for layer in (0, 14, 29) for q in range(21, 123, 6)}
    for prompt in prompts:
        pid, seed = prompt["id"], prompt["seed"]
        stem = f"{pid:03d}-capped"
        meta = read(BASE / "deep/output/meta" / f"{stem}.json")
        if (meta["id"], meta["seed"], meta["method"], meta["policy"]["decisions"]) != (
            pid,
            seed,
            "capped",
            510,
        ):
            raise ValueError(f"Unexpected held-out quota run for {stem}")
        for k, value in meta["policy"].items():
            policy[k] += int(value)
        observed = set()
        windows = defaultdict(list)
        with gzip.open(
            BASE / "deep/output/traces" / f"{stem}.jsonl.gz", "rt"
        ) as stream:
            for line in stream:
                event = json.loads(line)
                uid = event["layer"], event["query"]
                if uid in observed:
                    raise ValueError(f"Repeated compression for {pid} {uid}")
                observed.add(uid)
                start = 10 * (max(0, 4 * event["query"] - 3) // 160)
                stats = measure(event)
                windows[start].append(stats)
                events.append(
                    dict(
                        id=pid,
                        seed=seed,
                        layer=uid[0],
                        query=uid[1],
                        start=start,
                        **stats,
                    )
                )
        if observed != expected:
            raise ValueError(f"Incomplete layer / compression coverage for {stem}")
        for start, data in sorted(windows.items()):
            by_video.append(
                dict(
                    id=pid,
                    seed=seed,
                    start=start,
                    events=len(data),
                    **{key: np.mean([r[key] for r in data]) for key in data[0]},
                )
            )
    save("quota-events.csv", events)
    save("quota-by-video.csv", by_video)
    summary = []
    for start in (0, 10, 20):
        videos = [r for r in by_video if r["start"] == start]
        pool = [r for r in events if r["start"] == start]
        gains = np.array([r["effective_gain"] for r in videos])
        draws = np.random.default_rng(20261130).integers(
            0, len(videos), (20000, len(videos))
        )
        lo, hi = np.quantile(gains[draws].mean(axis=1), [0.025, 0.975])
        moved = sum(r["reassigned_by_frame"] for r in pool)
        newly = sum(r["slots_to_new_sources"] for r in pool)
        summary.append(
            dict(
                start=start,
                n_prompts=len(videos),
                events=len(pool),
                binding=sum(r["binding"] for r in pool),
                raw_effective=np.mean([r["raw_effective"] for r in videos]),
                capped_effective=np.mean([r["capped_effective"] for r in videos]),
                gain=gains.mean(),
                ci_low=lo,
                ci_high=hi,
                positive_prompts=int((gains > 0).sum()),
                moved_slots=moved,
                moved_pct=100 * moved / (len(pool) * BUDGET),
                to_existing_pct=100 * (moved - newly) / moved if moved else "",
                minimum_displacement_events=sum(r["above_minimum"] == 0 for r in pool),
                prefix_violations=sum(
                    r["concentration_prefix_violations"] for r in pool
                ),
            )
        )
    save("quota-summary.csv", summary)
    (OUT / "quota-all-layers.json").write_text(
        json.dumps(dict(policy), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
