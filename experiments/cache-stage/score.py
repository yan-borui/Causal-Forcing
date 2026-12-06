"""Score the last complete ten seconds with the frozen VBench and CLIP protocols."""

import os
import sys
import time

# Keep the evaluation environment's torch/vision/numpy first. Fall back to the
# existing course packages for optional pure-Python dependencies of pyiqa/CLIP.
sys.path.append(os.environ["EXTRA_PACKAGES"])
import clip
import cv2
from decord import VideoReader
import numpy as np
import torch
import torch.nn.functional as nnf
from evaluate_segments import InputPadder, dino_transform, imaging_transform, model_for
from protocol import BASE, HELD, OUT, PILOT, prompts, read, reference, save

# VBench also ships evaluate.py. Resolve the frozen text scorer by its directory.
sys.path.insert(0, str(BASE / "deps/heldout-eval/text-match"))
from evaluate import FRAMES, image_scores, text_features, validate, video_frames


def images(metric, model, video):
    reader = VideoReader(str(video), num_threads=1)
    assert len(reader) == 489 and abs(reader.get_avg_fps() - 16) < 1e-4
    batch = 16 if metric == "subject" else 4
    dino = dino_transform(224)
    results = []
    for i in range(320, 480, batch):
        frames = (
            torch.from_numpy(reader.get_batch(range(i, i + batch)).asnumpy())
            .permute(0, 3, 1, 2)
            .float()
        )
        assert tuple(frames.shape[2:]) == (480, 832)
        if metric == "subject":
            results.append(nnf.normalize(model(dino(frames).cuda()), dim=-1).cpu())
        else:
            results.append(
                model(imaging_transform(frames, "longer").cuda()).reshape(-1).cpu()
            )
    values = torch.cat(results)
    assert len(values) == 160 and torch.isfinite(values).all()
    if metric == "quality":
        return float(values.mean()), values.tolist()
    previous = (values[1:] * values[:-1]).sum(-1).clamp_min(0)
    first = (values[1:] * values[0]).sum(-1).clamp_min(0)
    consistency = (previous + first) * 0.5
    return 100 * float(consistency.mean()), consistency.tolist()


def motion(model, video):
    reader = cv2.VideoCapture(str(video))
    flow_scores = []
    try:
        # Advance sequentially to preserve the same decoding path as the pilot.
        for _ in range(320):
            assert reader.grab()
        for i in range(160):
            ok, frame = reader.read()
            assert ok and frame.shape == (480, 832, 3)
            if i % 2:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            current = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().cuda()
            if not i:
                model.set_params(current, 80)
            else:
                first, second = InputPadder(current.shape).pad(previous, current)
                _, flow = model.model(first, second, iters=20, test_mode=True)
                flow_scores.append(model.get_score(first, flow))
            previous = current
    finally:
        reader.release()
    assert len(flow_scores) == 79 and np.isfinite(flow_scores).all()
    return float(np.mean(flow_scores)), flow_scores


def retrieval(record, index):
    matrix = np.asarray(record["cosines"]["full"])[1:]
    margin = matrix[:, index] - np.delete(matrix, index, axis=1).max(1)
    return {
        "clip_margin_x100": 100 * float(margin.mean()),
        "clip_hits": int((margin > 0).sum()),
    }


def historical(split, key, p, ids):
    folder = (PILOT if split == "dev" else HELD) / "output/scores"
    values = {}
    for metric, field, scale in [
        ("subject", "subject", 100),
        ("quality", "musiq", 1),
        ("motion", "flow_top5_px", 1),
    ]:
        raw = read(folder / metric / (key + ".json"))
        assert raw["id"] == p["id"] and raw["method"] == "attention"
        assert raw.get("seed", p["seed"]) == p["seed"] and len(raw["segments"]) == 3
        values[field] = scale * raw["segments"][2][field]
    old = read(BASE / "reference" / (key + ".json"))
    validate(old, p, "attention", ids)
    return {**values, **retrieval(old, ids.index(p["id"]))}


@torch.inference_mode()
def main(split, arm, limit):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    print(
        "EVAL",
        sys.executable,
        torch.__version__,
        torch.cuda.get_device_name(),
        cv2.__version__,
        np.__version__,
    )
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    rows = prompts(split)
    ids = [p["id"] for p in rows]
    source = reference(split) if arm == "attention" else OUT
    folder = BASE / "metrics"
    tasks = []
    for p in rows[:limit]:
        key = f"{p['id']:03d}-{arm}"
        target = folder / (key + ".json")
        if target.exists():
            continue
        meta = read(source / "meta" / (key + ".json"))
        assert (meta["id"], meta["seed"], meta["method"], meta["frames"]) == (
            p["id"],
            p["seed"],
            arm,
            489,
        )
        if arm != "attention":
            assert read(OUT / "checks" / (key + ".json"))["prefix_equal"]
        tasks.append((p, key, source / "videos" / (key + ".mp4"), target))
    if not tasks:
        return
    models = {metric: model_for(metric) for metric in ("subject", "quality", "motion")}
    encoder, preprocess = clip.load(
        str(BASE / "deps/ViT-B-32.pt"), device="cpu", jit=False
    )
    encoder.eval()
    full, first, _ = text_features(encoder, rows)
    for p, key, video, target in tasks:
        t0 = time.monotonic()
        full_scores = image_scores(
            encoder, preprocess, video_frames(video), full, first
        )
        record = dict(
            id=p["id"],
            seed=p["seed"],
            method=arm,
            text_ids=ids,
            frames=list(FRAMES),
            cosines=full_scores,
        )
        validate(record, p, arm, ids)
        scores = retrieval(record, ids.index(p["id"]))
        raw = {"clip": record}
        for metric, field in (
            ("subject", "subject"),
            ("quality", "musiq"),
            ("motion", "flow_top5_px"),
        ):
            model = models[metric]
            scores[field], raw[metric] = (
                motion(model, video)
                if metric == "motion"
                else images(metric, model, video)
            )
        history = historical(split, key, p, ids) if arm == "attention" else None
        save(
            target,
            dict(
                split=split,
                id=p["id"],
                seed=p["seed"],
                arm=arm,
                scores=scores,
                raw=raw,
                history=history,
                seconds=time.monotonic() - t0,
            ),
        )
        print(
            "SCORED",
            key,
            scores,
            round(time.monotonic() - t0, 2),
            "s",
            time.strftime("%FT%T"),
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
