"""Use each development implementation with the frozen held-out prompt manifest."""

import json
import sys
from pathlib import Path

import torch


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def paired_rows(rows):
    result = []
    for row in rows:
        pid = row["id"]
        ref = read(BASE / "deep/output/meta" / f"{pid:03d}-attention.json")
        if (ref["id"], ref["seed"], ref["method"]) != (pid, row["seed"], "attention"):
            raise ValueError(f"Reference noise identity mismatch for {pid}")
        result.append(
            {
                **row,
                "archive": "deep",
                "initial_noise_sample": ref["initial_noise_sample"],
            }
        )
    return result


def main():
    (branch,) = sys.argv[1:]
    if Path.cwd() != BASE / branch:
        raise ValueError("Use the branch work directory selected by run.sh")
    rows = read(BASE / "prompts_heldout.json")
    if (
        len(rows) != 20
        or len({r["seed"] for r in rows}) != 20
        or len({r["prompt"] for r in rows}) != 20
    ):
        raise ValueError("Incomplete held-out manifest")
    torch.set_grad_enabled(False)
    if branch == "deep":
        import generate
        from paired_run import check_pair

        generate.CHECKPOINT = ROOT / "weights/chunkwise/causal_forcing.pt"
        pipe, low = generate.load_pipeline()
        for i, row in enumerate(rows):
            arms = ["attention", "capped"] if i % 2 == 0 else ["capped", "attention"]
            for arm in arms:
                generate.generate(pipe, low, row, arm)
            check_pair(row, arms, False)
    elif branch == "sliding":
        import generate_sliding

        generate_sliding.WEIGHTS = ROOT / "weights/chunkwise/causal_forcing.pt"
        pipe, low = generate_sliding.load_pipeline()
        for row in paired_rows(rows):
            generate_sliding.generate(pipe, low, row)
            meta = read(Path("output/meta") / f"{row['seed']}.json")
            if (
                meta["id"],
                meta["seed"],
                meta["prefix_exact"],
                meta["window_latents"],
                meta["sink_latents"],
            ) != (row["id"], row["seed"], True, 21, 0):
                raise ValueError(f"Unpaired sliding prefix for {row['id']}")
    elif branch == "official":
        import generate_long

        generate_long.WEIGHTS = ROOT / "weights/chunkwise/longvideo.pt"
        generate_long.cases = lambda: paired_rows(rows)
        generate_long.main()
    else:
        raise ValueError(f"Unknown method group {branch}")


if __name__ == "__main__":
    main()
