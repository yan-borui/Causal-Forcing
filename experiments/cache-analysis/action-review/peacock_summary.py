"""Tabulate visible fan observations and bound each uninterrupted on-screen episode."""

import csv
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
FRAMES = (*range(0, 480, 8), 479)
FPS = 16


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_indices(value):
    selected = set()
    for group in value.split():
        bounds = [int(part) for part in group.split("-")]
        if len(bounds) > 2 or not 0 <= bounds[0] <= bounds[-1] < len(FRAMES):
            raise ValueError(f"Invalid sample range {group}")
        indices = set(range(bounds[0], bounds[-1] + 1))
        if indices & selected:
            raise ValueError(f"Repeated sample in {value}")
        selected.update(indices)
    return selected


def main():
    key = {r["code"]: r for r in read("key.csv") if int(r["id"]) == 86}
    observations = read("peacock-ratings.csv")
    if (
        len(observations) != 10
        or {r["code"] for r in observations} != set(key)
        or len(key) != 10
    ):
        raise ValueError("Expected one record per clip for prompt 086")
    frames, windows = [], []
    for record in observations:
        code = record["code"]
        fan = sample_indices(record["fan_indices"])
        closed = sample_indices(record["closed_indices"])
        if fan & closed or not record["observation"].strip():
            raise ValueError(f"Conflicting or missing observation for {code}")
        identity = dict(
            code=code, seed=int(key[code]["seed"]), method=key[code]["method"]
        )
        decisions = {}
        for tick, frame in enumerate(FRAMES):
            state = "F" if tick in fan else "C" if tick in closed else "U"
            decisions[frame] = state
            frames.append(
                dict(
                    **identity, tick=tick, frame=frame, seconds=frame / FPS, state=state
                )
            )
        for start in (0, 160, 320):
            stop = start + 160
            samples = {i: v for i, v in decisions.items() if start <= i < stop}
            counts = Counter(samples.values())
            boundaries = [start - 1, *(i for i, v in samples.items() if v == "C"), stop]
            longest = max(b - a - 1 for a, b in zip(boundaries, boundaries[1:]))
            windows.append(
                dict(
                    **identity,
                    start_s=start // FPS,
                    end_s=stop // FPS,
                    samples=len(samples),
                    fan=counts["F"],
                    ruled_out=counts["C"],
                    unknown=counts["U"],
                    max_possible_frames=longest,
                    max_possible_seconds=longest / FPS,
                )
            )
    write("peacock-frames.csv", frames)
    write("peacock-by-window.csv", windows)


if __name__ == "__main__":
    main()
