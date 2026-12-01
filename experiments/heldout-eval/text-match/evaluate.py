"""Score the frozen held-out video frames against all 20 original English prompts on CPU."""

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "visibility"))
from panels import ARMS, BASE, FRAMES, itemfile, read

MODEL = "ViT-B/32"
REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
VARIANTS = ("full", "center_crop", "text_prefix")
RAW = HERE / "raw"


def save_record(filename, data):
    with TemporaryDirectory(dir=filename.parent) as scratch:
        candidate = Path(scratch) / filename.name
        candidate.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        candidate.replace(filename)


def validate(record, prompt, method, ids):
    if (
        (record["id"], record["seed"], record["method"])
        != (prompt["id"], prompt["seed"], method)
        or record["text_ids"] != ids
        or record["frames"] != list(FRAMES)
        or set(record["cosines"]) != set(VARIANTS)
    ):
        raise ValueError(f"Misaligned scores for {prompt['id']} {method}")
    for scores in record["cosines"].values():
        values = np.asarray(scores)
        if (
            values.shape != (len(FRAMES), len(ids))
            or not np.isfinite(values).all()
            or np.any(np.abs(values) > 1.00001)
        ):
            raise ValueError(
                f"Incomplete or invalid cosines for {prompt['id']} {method}"
            )


def text_features(model, prompts):
    from clip.simple_tokenizer import SimpleTokenizer
    import torch
    import torch.nn.functional as F

    tokenizer = SimpleTokenizer()
    start, end = (
        tokenizer.encoder[key] for key in ("<|startoftext|>", "<|endoftext|>")
    )
    if model.context_length != 77:
        raise ValueError("Expected the 77-position CLIP text encoder")
    complete, first, sources = [], [], []
    for p in prompts:
        tokens = tokenizer.encode(p["prompt"])
        if not tokens:
            raise ValueError(f"Empty prompt {p['id']}")
        segments = [tokens[i : i + 75] for i in range(0, len(tokens), 75)]
        encoded = torch.zeros(len(segments), 77, dtype=torch.long)
        for i, segment in enumerate(segments):
            encoded[i, : len(segment) + 2] = torch.tensor([start, *segment, end])
        embeddings = F.normalize(model.encode_text(encoded).float(), dim=-1)
        lengths = torch.tensor([len(s) for s in segments], dtype=torch.float32)
        complete.append(F.normalize((embeddings * lengths[:, None]).sum(dim=0), dim=0))
        first.append(embeddings[0])
        sources.append(
            dict(
                id=p["id"],
                prompt=p["prompt"],
                content_tokens=len(tokens),
                chunks=len(segments),
            )
        )
    return torch.stack(complete), torch.stack(first), sources


def video_frames(filename):
    import cv2
    from PIL import Image

    reader = cv2.VideoCapture(str(filename))
    try:
        properties = tuple(
            reader.get(k)
            for k in (
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FPS,
                cv2.CAP_PROP_FRAME_COUNT,
            )
        )
        if properties != (832, 480, 16, 489):
            raise ValueError(
                f"Unexpected video properties for {filename}: {properties}"
            )
        images = []
        for frame in FRAMES:
            if (
                not reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
                or reader.get(cv2.CAP_PROP_POS_FRAMES) != frame
            ):
                raise ValueError(f"Cannot seek to frame {frame} in {filename}")
            ok, bgr = reader.read()
            if not ok or bgr.shape != (480, 832, 3):
                raise ValueError(f"Missing frame {frame} in {filename}")
            images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        return images
    finally:
        reader.release()


def image_scores(model, preprocess, images, full_text, prefix):
    from PIL import Image, ImageOps
    import torch
    import torch.nn.functional as F

    # This RGB padding becomes approximately zero after the official channel normalization.
    padded = [
        ImageOps.pad(img, (224, 224), Image.Resampling.BICUBIC, color=(123, 117, 104))
        for img in images
    ]
    batch = torch.stack([preprocess(img) for img in padded + images])
    features = F.normalize(model.encode_image(batch).float(), dim=-1)
    full_frame, crop = features.chunk(2)
    return dict(
        full=(full_frame @ full_text.T).tolist(),
        center_crop=(crop @ full_text.T).tolist(),
        text_prefix=(full_frame @ prefix.T).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=BASE,
        help="Held-out directory containing generated videos and metadata",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW,
        help="Directory for individual score matrices",
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        help="Cache directory used by the official CLIP loader",
    )
    args = parser.parse_args()
    import clip
    import cv2
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    prompts = read(BASE / "prompts_heldout.json")
    ids = [p["id"] for p in prompts]
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError("Expected the frozen 20-prompt candidate set")
    provenance = metadata.distribution("clip").read_text("direct_url.json")
    if (
        provenance
        and json.loads(provenance).get("vcs_info", {}).get("commit_id", REVISION)
        != REVISION
    ):
        raise ValueError(f"Use the documented OpenAI CLIP revision {REVISION}")
    model, preprocess = clip.load(
        MODEL, device="cpu", jit=False, download_root=args.model_cache
    )
    model.eval()
    with torch.inference_mode():
        full_text, prefix, texts = text_features(model, prompts)
        versions = {
            name: metadata.version(name)
            for name in ("torch", "torchvision", "Pillow", "numpy", "ftfy", "regex")
        }
        manifest = dict(
            model=MODEL,
            revision=REVISION,
            device="cpu",
            dtype="float32",
            torch_threads=4,
            python=platform.python_version(),
            opencv=cv2.__version__,
            versions=versions,
            frames=list(FRAMES),
            variants=list(VARIANTS),
            prompts=texts,
        )
        manifest_file = args.output / "manifest.json"
        if manifest_file.exists() and read(manifest_file) != manifest:
            raise ValueError(
                "The output directory contains a different measurement setup"
            )
        save_record(manifest_file, manifest)
        print(
            f"{MODEL}, {len(prompts)} original prompts, {sum(r['chunks'] > 1 for r in texts)} multi-window texts",
            flush=True,
        )
        started = monotonic()
        for n, p in enumerate(prompts, 1):
            for method in ARMS:
                filename = args.output / f"{p['id']}-{method}.json"
                if filename.exists():
                    validate(read(filename), p, method, ids)
                    continue
                meta = read(
                    args.experiment / itemfile(p, method, "meta").relative_to(BASE)
                )
                if (meta["id"], meta["seed"], meta["method"], meta["frames"]) != (
                    p["id"],
                    p["seed"],
                    method,
                    489,
                ):
                    raise ValueError(f"Video metadata mismatch for {p['id']} {method}")
                images = video_frames(
                    args.experiment / itemfile(p, method, "videos").relative_to(BASE)
                )
                scores = image_scores(model, preprocess, images, full_text, prefix)
                record = dict(
                    id=p["id"],
                    seed=p["seed"],
                    method=method,
                    text_ids=ids,
                    frames=list(FRAMES),
                    cosines=scores,
                )
                validate(record, p, method, ids)
                save_record(filename, record)
            print(
                f"{n:2d}/20 prompts, M{p['source_line']:03d}, four videos, {monotonic() - started:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
