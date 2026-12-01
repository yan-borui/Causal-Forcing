"""Snapshot the three archived inference implementations into this independent run."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
ARCHIVES = {
    "deep": "quota-study-20261124",
    "sliding": "causal-sliding-21",
    "official": "causal-official-30",
}


def copy_source(src, dst):
    if dst.exists():
        return
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / dst.name
        if src.is_dir():
            shutil.copytree(
                src,
                staged,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
            )
        else:
            shutil.copyfile(src, staged)
        staged.rename(dst)


def link_resource(src, dst):
    target = src.resolve(strict=True)
    if dst.is_symlink():
        if dst.resolve(strict=True) != target:
            raise ValueError(f"Different resource at {dst}")
    elif not dst.exists():
        dst.symlink_to(target, target_is_directory=target.is_dir())
    else:
        raise ValueError(f"Unrecognized resource at {dst}")


def instrument_official(folder, source):
    # The official weight set differs. Measure its prefix without making equality a run condition.
    filename = folder / "generate_long.py"
    original = (source / "generate_long.py").read_text()
    anchor = "        stage['dit_peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20"
    if original.count(anchor) != 1:
        raise ValueError("Cannot locate the archived official pre-decode hook")
    extra = """
        native = RUN.parent / 'deep/output/prefix' / f"{row['id']:03d}-attention.pt"
        reference = torch.load(native, map_location='cpu', weights_only=True)
        prefix = latents[:, :21].detach().cpu()
        if prefix.shape != reference.shape:
            raise ValueError('Incompatible official latent prefix shape')
        diff = (prefix.float() - reference.float()).abs()
        stage['prefix_exact_vs_five_second'] = torch.equal(prefix, reference)
        stage['prefix_max_abs_vs_five_second'] = float(diff.max())
        stage['prefix_mean_abs_vs_five_second'] = float(diff.mean())
"""
    updated = original.replace(anchor, anchor + extra).replace(
        "len(rows)//2", "len({r['prompt'] for r in rows})"
    )
    if filename.exists() and filename.read_text() != updated:
        raise ValueError("Independent official snapshot changed")
    if not filename.exists():
        temp = filename.with_suffix(".partial")
        temp.write_text(updated)
        os.replace(temp, filename)


def main():
    for branch, archive in ARCHIVES.items():
        folder = BASE / branch
        source = BASE.parent / archive
        folder.mkdir(exist_ok=True)
        directories = ["configs", "pipeline", "model", "trainer", "utils", "wan"]
        if branch != "official":
            directories.append("demo_utils")
        scripts = {
            "deep": [
                "generate.py",
                "cache_probe.py",
                "quota_selection.py",
                "paired_run.py",
            ],
            "sliding": ["generate_sliding.py", "generate_long.py"],
            "official": [],
        }
        for name in directories + scripts[branch]:
            copy_source(source / name, folder / name)
        if branch == "official":
            instrument_official(folder, source)
        link_resource(source / "wan_models", folder / "wan_models")
        for sub in (
            ("videos", "meta", "prefix", "traces")
            if branch == "deep"
            else ("videos", "meta")
        ):
            (folder / "output" / sub).mkdir(parents=True, exist_ok=True)
    pilot = BASE.parent / "segment-pilot-20261124"
    for name in ("assets", "quality-deps"):
        link_resource(pilot / name, BASE / name)
    copy_source(pilot / "evaluate_segments.py", BASE / "evaluate_segments.py")
    versions = {"archives": ARCHIVES, "root": str(ROOT), "revisions": {}, "weights": {}}
    for name in ("Causal-Forcing", "VBench", "DeepForcing"):
        repo = ROOT / "vendor" / name
        if (repo / ".git").exists():
            versions["revisions"][name] = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip()
    for name in ("causal_forcing.pt", "longvideo.pt"):
        weight = ROOT / "weights/chunkwise" / name
        versions["weights"][name] = {
            "file": str(weight.resolve(strict=True)),
            "bytes": weight.stat().st_size,
        }
    versions["wan_models"] = str((BASE / "deep/wan_models").resolve(strict=True))
    output = BASE / "output"
    output.mkdir(exist_ok=True)
    file = output / "sources.json"
    if file.exists() and json.loads(file.read_text()) != versions:
        raise ValueError("Source or checkpoint provenance changed on resume")
    file.write_text(json.dumps(versions, indent=2) + "\n")


if __name__ == "__main__":
    main()
