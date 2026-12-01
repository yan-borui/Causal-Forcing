"""Files needed to recompute the archived tables or to stage a new inference run."""

from pathlib import Path


BRANCH_SCRIPTS = {
    "deep": ("generate.py", "cache_probe.py", "quota_selection.py", "paired_run.py"),
    "sliding": ("generate_sliding.py", "generate_long.py"),
    "official": ("generate_long.py",),
}


def cpu_files(root):
    patterns = [
        "results/text_align.txt",
        "results/raw/reference-*.json",
        "results/raw/generated-*.json",
        "scripts/short_pairs.py",
        "DeepForcing/prompts/MovieGenVideoBench.txt",
        "segment-diagnostic/prompts.json",
        "quota-study/replicate/prompts.json",
        "official-long/summarize.py",
        "layer-budget-study/allocations-?.json",
        "layer-budget-study/effects.py",
        "layer-budget-study/summarize.py",
        "hybrid-study/methods.json",
        "hybrid-study/summary.py",
        "cache-analysis/output/motion-pairs.csv",
        "heldout-eval/output/tracking-pairs.csv",
        "heldout-eval/output/capped-tracking-pairs.csv",
        "heldout-eval/output/gpu.csv",
        "heldout-eval/phases.tsv",
        "heldout-eval/run.status",
        "heldout-eval/sampling.json",
        "heldout-eval/prompts_heldout.json",
        "heldout-eval/labels.json",
        "heldout-eval/deep/output/traces/*-capped.jsonl.gz",
        "heldout-eval/text-match/evaluate.py",
        "heldout-eval/text-match/analyze.py",
        "heldout-eval/text-match/raw/*.json",
        "heldout-eval/quota-ablation/paired.py",
        "heldout-eval/quota-ablation/output/meta/*-pair.json",
        "heldout-eval/quota-ablation/output/scores/*/*-mixture.json",
    ]
    for script in (
        "reproduce",
        "quota_effects",
        "diversity_tradeoff",
        "coverage_prediction",
        "layer_effects",
        "layer_robustness",
        "future_reads",
        "prefix_drift",
        "prompt_sensitivity",
        "image_motion",
        "motion_examples",
    ):
        patterns.append(f"cache-analysis/{script}.py")
    for script in (
        "summarize",
        "sample_prompts",
        "cache_check",
        "motion_checks",
        "capped_motion",
    ):
        patterns.append(f"heldout-eval/{script}.py")
    for name in (
        "summarize.py",
        "peacock_summary.py",
        "ratings.csv",
        "peacock-ratings.csv",
        "key.csv",
    ):
        patterns.append(f"cache-analysis/action-review/{name}")
    for name in ("panels.py", "analyze.py", "targets.csv", "key.csv", "ratings.csv"):
        patterns.append(f"heldout-eval/visibility/{name}")
    for run in (
        "segment-diagnostic",
        "quota-study/paired",
        "quota-study/replicate",
        "official-long",
        "sliding-baseline",
        "layer-budget-study",
        "hybrid-study",
        "heldout-eval",
    ):
        for metric in ("subject", "quality", "motion"):
            patterns.append(f"{run}/output/scores/{metric}/*.json")
        if run != "heldout-eval":
            patterns.append(f"{run}/output/meta/*.json")
    for branch in BRANCH_SCRIPTS:
        patterns.append(f"heldout-eval/{branch}/output/meta/*.json")
    for run in ("paired", "replicate"):
        patterns.extend(
            (
                f"quota-study/{run}/output/traces/*-capped.jsonl.gz",
                f"quota-study/{run}/output/per_prompt.csv",
            )
        )
    patterns.extend(
        (
            "quota-study/weight-015/output/meta/*-capped_015.json",
            "quota-study/weight-015/output/traces/*-capped_015.jsonl.gz",
        )
    )
    for seed in (24017, 34001, 34017, 34079):
        for name in (
            "case.json",
            "source-attention.jsonl.gz",
            "attention.csv",
            "traces/*-attention.jsonl.gz",
        ):
            patterns.append(f"attention-audit/output/{seed}/{name}")
    files = set()
    for pattern in patterns:
        matches = [
            file.relative_to(root) for file in root.glob(pattern) if file.is_file()
        ]
        if not matches:
            raise FileNotFoundError(f"No archived inputs match {pattern}")
        files.update(matches)
    return sorted(files)


def inference_files(branch_root):
    branch = branch_root.name
    folders = ["configs", "model", "pipeline", "trainer", "utils", "wan"]
    if branch != "official":
        folders.append("demo_utils")
    files = [Path(script) for script in BRANCH_SCRIPTS[branch]]
    for folder in folders:
        entries = sorted(
            p.relative_to(branch_root)
            for p in (branch_root / folder).rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".json", ".txt"}
        )
        if not entries:
            raise FileNotFoundError(branch_root / folder)
        files.extend(entries)
    return files
