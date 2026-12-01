"""Stage the held-out GPU experiment from bundled source and external model assets."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from inputs import BRANCH_SCRIPTS, inference_files


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "heldout-eval"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument(
        "--work",
        required=True,
        type=Path,
        help="New run directory, outside the extracted package",
    )
    args = parser.parse_args()
    assets = args.resources.resolve(strict=True)
    work = args.work.resolve()
    if work.exists() or work.is_relative_to(HERE.parent):
        raise ValueError(
            "Choose a new directory outside the package; resume existing runs with their run_gpu.sh"
        )
    wan = assets / "weights/Wan2.1-T2V-1.3B"
    if not wan.is_dir():
        wan = assets / "wan_models/Wan2.1-T2V-1.3B"
    checkpoints = ("chunkwise/causal_forcing.pt", "chunkwise/longvideo.pt")
    required = [assets / "weights" / name for name in checkpoints]
    required += [
        wan / name
        for name in (
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/spiece.model",
        )
    ]
    required += [
        assets / name
        for name in (
            "assets/dino/hubconf.py",
            "assets/dino/vision_transformer.py",
            "assets/dino/utils.py",
            "assets/dino_vitbase16_pretrain.pth",
            "assets/musiq_spaq_ckpt-358bb6af.pth",
            "vendor/VBench/vbench/utils.py",
            "vbench-cache/raft_model/models/raft-things.pth",
        )
    ]
    missing = [
        str(file) for file in required if not file.is_file() or file.stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError("Missing external assets:\n" + "\n".join(missing))
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="heldout-stage-", dir=work.parent) as temp:
        stage = Path(temp) / "work"
        base = stage / "runs/heldout-eval"
        (base / "output").mkdir(parents=True)
        for name in ("weights", "vendor", "vbench-cache"):
            (stage / name).symlink_to(
                (assets / name).resolve(strict=True), target_is_directory=True
            )
        (base / "assets").symlink_to(
            (assets / "assets").resolve(strict=True), target_is_directory=True
        )
        if (assets / "quality-deps").is_dir():
            (base / "quality-deps").symlink_to(
                (assets / "quality-deps").resolve(), target_is_directory=True
            )
        for name in (
            "generate_heldout.py",
            "score_heldout.py",
            "evaluate_segments.py",
            "summarize.py",
            "prompts_heldout.json",
            "labels.json",
            "sampling.json",
        ):
            shutil.copyfile(SOURCE / name, base / name)
        for branch in BRANCH_SCRIPTS:
            folder = base / branch
            for rel in inference_files(SOURCE / branch):
                dest = folder / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(SOURCE / branch / rel, dest)
            (folder / "wan_models").mkdir()
            (folder / "wan_models" / wan.name).symlink_to(
                wan.resolve(strict=True), target_is_directory=True
            )
            names = (
                ("videos", "meta", "prefix", "traces")
                if branch == "deep"
                else ("videos", "meta")
            )
            for name in names:
                (folder / "output" / name).mkdir(parents=True)
        provenance = {str(f.relative_to(assets)): f.stat().st_size for f in required}
        (base / "output/input-files.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copyfile(HERE / "run_gpu.sh", base / "run_gpu.sh")
        stage.rename(work)
    print(
        f'Staged a fresh run. From the GPU environment: bash "{work / "runs/heldout-eval/run_gpu.sh"}"'
    )


if __name__ == "__main__":
    main()
