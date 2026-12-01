"""Rebuild course tables offline, using an isolated copy of the archived measurements."""

import argparse
import csv
import filecmp
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile

from inputs import cpu_files


ROOT = Path(__file__).resolve().parents[1]


def short_video_table(stage):
    folder = stage / "results"
    prompts = [
        s.strip()
        for s in (folder / "text_align.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if s.strip()
    ]
    prefixes = [s[:100] for s in prompts]
    if len(prompts) != 100 or len(set(prefixes)) != 100:
        raise ValueError("Expected 100 distinct prompt prefixes")
    columns, summary = {}, []
    for group in ("reference", "generated"):
        for model in ("causal-forcing", "self-forcing"):
            filename = folder / "raw" / f"{group}-{model}.json"
            fraction, rows = json.loads(filename.read_text(encoding="utf-8"))[
                "dynamic_degree"
            ]
            by_prompt = {
                PurePosixPath(r["video_path"]).stem: r["video_results"] for r in rows
            }
            if len(rows) != 100 or set(by_prompt) != set(prefixes):
                raise ValueError(f"Prompt identity mismatch in {filename.name}")
            values = [by_prompt[key] for key in prefixes]
            if (
                any(type(v) is not bool for v in values)
                or abs(sum(values) / 100 - fraction) > 1e-9
            ):
                raise ValueError(
                    f"Per-video decisions differ from {filename.name}'s aggregate"
                )
            columns[f"{group}_{model.replace('-', '_')}"] = values
            summary.append((group, model, sum(values), len(values), fraction))
    with (folder / "per-prompt.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["prompt_id", "prompt", *columns])
        for i, prompt in enumerate(prompts):
            writer.writerow([i + 1, prompt, *(int(col[i]) for col in columns.values())])
    with (folder / "short-summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "model", "positive", "n", "dynamic_degree"])
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "recomputed",
        help="Destination for fresh tables",
    )
    output = parser.parse_args().output.resolve()
    if output == ROOT or output in ROOT.parents:
        raise ValueError("Choose a separate output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = set(cpu_files(ROOT))
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryDirectory(
        prefix="course-recompute-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "inputs"
        for rel in inputs:
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
        short_video_table(stage)
        commands = (
            ("scripts/short_pairs.py",),
            ("heldout-eval/sample_prompts.py",),
            ("official-long/summarize.py", "--with-sliding"),
            ("layer-budget-study/effects.py", "A", "--project-layout"),
            ("layer-budget-study/effects.py", "B", "--project-layout"),
            ("layer-budget-study/summarize.py", "--project-layout", "--scores-only"),
            ("hybrid-study/summary.py", "1", "--project-layout"),
            ("cache-analysis/reproduce.py",),
            ("heldout-eval/summarize.py",),
            ("heldout-eval/quota-ablation/paired.py",),
            ("heldout-eval/cache_check.py",),
            ("cache-analysis/diversity_tradeoff.py", "--heldout"),
            ("heldout-eval/motion_checks.py", "--reuse-tracks"),
            ("heldout-eval/capped_motion.py",),
            ("heldout-eval/visibility/analyze.py",),
            ("heldout-eval/text-match/analyze.py",),
        )
        for entry, *args in commands:
            script = stage / entry
            print(f"Recomputing {entry} {' '.join(args)}", flush=True)
            subprocess.run(
                [sys.executable, str(script), *args],
                cwd=script.parent,
                env=env,
                check=True,
            )
        tables = sorted(
            p.relative_to(stage)
            for p in stage.rglob("*")
            if p.suffix in {".csv", ".json"} and p.relative_to(stage) not in inputs
        )
        if output.exists():
            existing = {p.relative_to(output) for p in output.rglob("*") if p.is_file()}
            if existing != set(tables) or any(
                not filecmp.cmp(output / run, stage / run, shallow=False)
                for run in tables
            ):
                raise FileExistsError(
                    f"Output differs from the new calculation. Choose another --output: {output}"
                )
        else:
            ready = Path(temp) / "tables"
            for rel in tables:
                target = ready / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                (stage / rel).rename(target)
            ready.rename(output)
    print(f"{len(tables)} recomputed CSV/JSON files in {output}")


if __name__ == "__main__":
    main()
