"""Generate and score the single uncapped-mixture arm from the frozen independent experiment."""

import argparse
import json
from pathlib import Path
import sys
import time


def read(filename):
    return json.loads(filename.read_text(encoding="utf-8-sig"))


def save(filename, data):
    temporary = filename.with_suffix(".partial")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    temporary.replace(filename)


def compare_prefixes(row, original, output):
    import torch

    pid, seed = row["id"], row["seed"]
    checks = {}
    latents = None
    for method, folder in (
        ("mixture", output),
        ("attention", original),
        ("capped", original),
    ):
        stem = f"{pid:03d}-{method}"
        meta = read(folder / "meta" / f"{stem}.json")
        if (
            (meta["id"], meta["seed"], meta["method"], meta["frames"], meta["events"])
            != (pid, seed, method, 489, 510)
            or meta["cache_tokens"] != [24960, 24960]
            or meta["old_tokens"] != [3120, 3120]
        ):
            raise ValueError(
                f"Unexpected source identity or compression budget for {stem}"
            )
        prefix = torch.load(
            folder / "prefix" / f"{stem}.pt", map_location="cpu", weights_only=True
        )
        if tuple(prefix.shape) != (1, 21, 16, 60, 104):
            raise ValueError(f"Unexpected prefix shape for {stem}: {prefix.shape}")
        if method == "mixture":
            latents, noise = prefix, meta["initial_noise_sample"]
            if meta["policy"]["decisions"] != 0:
                raise ValueError("Uncapped generation applied the quota rule")
        else:
            checks[method] = dict(
                prefix_equal=prefix.dtype == latents.dtype
                and torch.equal(prefix, latents),
                noise_sample_equal=meta["initial_noise_sample"] == noise,
            )
            if not all(checks[method].values()):
                raise ValueError(f"Initial conditions disagree for {stem}")
    save(
        output / "meta" / f"{pid:03d}-pair.json",
        dict(id=pid, seed=seed, checked=checks),
    )
    print(f"PAIRED {pid} vs attention and capped", flush=True)


def generate_arm(rows, reference, output, checkpoint):
    import torch

    sys.path.insert(0, str(reference / "deep"))
    import generate

    if Path.cwd() != reference / "deep":
        raise ValueError(
            "Use the original frozen inference directory for model resources"
        )
    torch.set_grad_enabled(False)
    generate.CHECKPOINT = checkpoint
    generate.OUT = output
    for folder in ("videos", "meta", "prefix", "traces"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    pipe, low = generate.load_pipeline()
    for row in rows:
        generate.generate(pipe, low, row, "mixture")
        compare_prefixes(row, reference / "deep/output", output)


def score_arm(metric, rows, reference, output):
    import cv2
    import torch

    sys.path.insert(0, str(reference))
    from evaluate_segments import model_for, score_images, score_motion

    if Path.cwd() != reference:
        raise ValueError(
            "Use the original scoring directory for DINO, MUSIQ and RAFT weights"
        )
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    destination = output / "scores" / metric
    destination.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        model = model_for(metric)
        for row in rows:
            stem = f"{row['id']:03d}-mixture"
            video = output / "videos" / f"{stem}.mp4"
            filename = destination / f"{stem}.json"
            pair = read(output / "meta" / f"{row['id']:03d}-pair.json")
            if (pair["id"], pair["seed"]) != (
                row["id"],
                row["seed"],
            ) or not video.is_file():
                raise ValueError(f"Unpaired or missing input for {stem}")
            if filename.is_file():
                saved = read(filename)
                if (
                    saved["id"],
                    saved["seed"],
                    saved["method"],
                    len(saved["segments"]),
                ) != (row["id"], row["seed"], "mixture", 3):
                    raise ValueError(f"Conflicting score for {stem}")
                continue
            start = time.monotonic()
            scores = (
                score_motion(model, video)
                if metric == "motion"
                else score_images(metric, model, video)
            )
            scores.update(
                id=row["id"],
                seed=row["seed"],
                method="mixture",
                seconds=time.monotonic() - start,
            )
            save(filename, scores)
            print(metric, stem, round(scores["seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "subject", "quality", "motion"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    reference = args.reference.resolve(strict=True)
    output = args.destination.resolve() / "output"
    rows = read(reference / "prompts_heldout.json")
    if len(rows) != 20 or len({(r["id"], r["seed"], r["prompt"]) for r in rows}) != 20:
        raise ValueError("Expected the full independent manifest")
    if args.stage == "generate":
        generate_arm(
            rows,
            reference,
            output,
            reference.parents[1] / "weights/chunkwise/causal_forcing.pt",
        )
    else:
        score_arm(args.stage, rows, reference, output)
