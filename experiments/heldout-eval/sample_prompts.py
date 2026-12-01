"""Freeze a scene-stratified MovieGen sample before generating or scoring any videos."""

import json
import random
import re
import unicodedata
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "DeepForcing/prompts/MovieGenVideoBench.txt"
DEVELOPMENT = HERE.parent / "segment-diagnostic/prompts.json"
SAMPLING_SEED = 20261130
# First matching stratum wins, so a tracking shot in a dark room has one sampling unit.
STRATA = (
    (
        "camera_motion",
        5,
        r"\b(?:camera (?:slowly |smoothly |gradually |quickly )?(?:pans?|panoramas?|zooms?|tilts?|tracks?|moves?|follows?|pushes|pulls|rotates?|orbits?|flies)|panning|tracking shot|dolly shot|flyover|drone flies)\b",
    ),
    (
        "indoor_or_low_light",
        5,
        r"\b(?:indoors?|interior|kitchen|living room|bedroom|workshop|classroom|office|dimly lit|low light|at night|nighttime|neon lights?)\b",
    ),
    (
        "continuous_motion",
        10,
        r"\b(?:walk(?:s|ing)?|run(?:s|ning)?|jog(?:s|ging)?|danc(?:e|es|ing)|swim(?:s|ming)?|fly|flies|flying|driv(?:e|es|ing)|cycl(?:e|es|ing)|pedal(?:s|ing)?|rides?|riding|gallop(?:s|ing)?|spin(?:s|ning)?|sail(?:s|ing)?|roll(?:s|ing)?|skiing|skating|surfing|skateboard(?:s|ing)?)\b",
    ),
)


def canonical(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))


def main():
    dev = {
        canonical(r["prompt"])
        for r in json.loads(DEVELOPMENT.read_text(encoding="utf-8"))
    }
    if len(dev) != 12:
        raise ValueError("Expected twelve distinct development prompts")
    groups = {name: [] for name, _, _ in STRATA}
    seen = set()
    for line, text in enumerate(SOURCE.read_text(encoding="utf-8-sig").splitlines(), 1):
        text = text.strip()
        key = canonical(text)
        if not key or key in seen:
            continue
        seen.add(key)
        if key in dev:
            continue
        for name, _, pattern in STRATA:
            if re.search(pattern, text, flags=re.IGNORECASE):
                groups[name].append(
                    dict(
                        id=1000 + line,
                        seed=48000 + line,
                        source_line=line,
                        stratum=name,
                        prompt=text,
                    )
                )
                break
    rng = random.Random(SAMPLING_SEED)
    selected = sorted(
        (r for name, n, _ in STRATA for r in rng.sample(groups[name], n)),
        key=lambda r: r["source_line"],
    )
    normalized = {canonical(r["prompt"]) for r in selected}
    if len(selected) != 20 or len(normalized) != 20 or normalized & dev:
        raise ValueError("Repeated or overlapping held-out prompts")
    for name, data in (
        ("prompts_heldout.json", selected),
        (
            "sampling.json",
            dict(
                source=SOURCE.name,
                sampling_seed=SAMPLING_SEED,
                unique_source=len(seen),
                source_development_overlap=len(seen & dev),
                selected_development_overlap=len(normalized & dev),
                eligible={k: len(v) for k, v in groups.items()},
                selected={k: n for k, n, _ in STRATA},
            ),
        ),
    ):
        dest = HERE / name
        if dest.exists() and json.loads(dest.read_text(encoding="utf-8")) != data:
            raise ValueError(f"Frozen sample differs from reproduced data: {name}")
        if not dest.exists():
            dest.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    print(
        f"{len(selected)} unique test prompts, no overlap with {len(dev)} development prompts"
    )


if __name__ == "__main__":
    main()
