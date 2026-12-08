"""Use the unmodified heldout-eval functions for all three windows and the 20-text CLIP protocol."""

import os
import sys
import time

from protocol import (
    BASE,
    HELD,
    check_arm,
    folder,
    identity,
    load,
    prompts,
    save,
    verify,
)

sys.path.insert(0, str(HELD))
sys.path.insert(0, str(BASE / "deps/heldout-eval/text-match"))
sys.path.append(os.environ["EXTRA_PACKAGES"])
import cv2
import clip
import numpy as np
import torch
from evaluate_segments import model_for, score_images, score_motion
from evaluate import (
    FRAMES,
    REVISION,
    image_scores,
    text_features,
    validate,
    video_frames,
)


@torch.inference_mode()
def main(rep, arm, limit):
    check_arm(rep, arm)
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = prompts(rep)
    ids = [p["id"] for p in rows]
    out = folder(rep)
    tasks = []
    for p in rows[:limit]:
        stem = f"{p['id']}-{arm}"
        verify(load(out / "meta" / (stem + ".json")), p, arm)
        check = load(out / "checks" / (stem + ".json"))
        assert check["prefix_equal"] or (
            rep == 2 and arm == "attention" and check["reference"]
        )
        target = out / "metrics" / (stem + ".json")
        if not target.exists():
            tasks.append((p, stem, target))
    if not tasks:
        return
    print(
        "EVAL",
        rep,
        arm,
        len(tasks),
        sys.executable,
        torch.__version__,
        cv2.__version__,
        np.__version__,
    )
    assert tuple(FRAMES) == (0, 320, 352, 384, 416, 448, 479)
    manifest = load(BASE / "reference/manifest.json")
    assert REVISION == manifest["revision"] and manifest["frames"] == list(FRAMES)
    models = {name: model_for(name) for name in ("subject", "quality", "motion")}
    encoder, preprocess = clip.load(
        str(BASE / "deps/ViT-B-32.pt"), device="cpu", jit=False
    )
    encoder.eval()
    full, first, textinfo = text_features(encoder, rows)
    assert textinfo == manifest["prompts"]
    for p, stem, target in tasks:
        t0 = time.monotonic()
        video = out / "videos" / (stem + ".mp4")
        raw = {}
        for k, model in models.items():
            raw[k] = (
                score_motion(model, video)
                if k == "motion"
                else score_images(k, model, video)
            )
            assert len(raw[k]["segments"]) == 3
        cos = image_scores(encoder, preprocess, video_frames(video), full, first)
        record = dict(
            id=p["id"],
            seed=p["seed"],
            method=arm,
            text_ids=ids,
            frames=list(FRAMES),
            cosines=cos,
        )
        validate(record, p, arm, ids)
        raw["clip"] = record
        result = dict(**identity(rep, p, arm), raw=raw, seconds=time.monotonic() - t0)
        save(target, result)
        print(
            "SCORED",
            stem,
            [raw[k]["segments"][2] for k in models],
            round(result["seconds"], 2),
            time.strftime("%FT%T"),
            flush=True,
        )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
