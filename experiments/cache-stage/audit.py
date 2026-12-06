"""Re-express the recorded pairs against archived scores and isolate D2 minus D1."""

import argparse
import csv
from pathlib import Path

from summarize import compute, gate, write_csv


def table(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return row["split"], row["id"], row["seed"], row["metric"]


def main(folder):
    pairs = table(folder / "paired.csv")
    past = {identity(r): r for r in table(folder / "reference.csv")}
    d1 = {identity(r): float(r["value"]) for r in pairs if r["arm"] == "D1"}
    historical, correction = [], []
    for row in pairs:
        key = identity(row)
        assert float(past[key]["rescored"]) == float(row["attention"])
        old, value = float(past[key]["archived"]), float(row["value"])
        historical.append(dict(row, attention=old, delta=value - old))
        if row["arm"] == "D2" and key in d1:
            correction.append(
                dict(row, arm="D2-D1", attention=d1[key], delta=value - d1[key])
            )
    summary, dev = compute(historical)
    write_csv(folder / "archived-summary.csv", summary)
    if correction:
        direct, _ = compute(correction)
        for row in direct:
            row["D1"] = row.pop("attention")
            row["D2"] = row.pop("value")
        write_csv(folder / "rope.csv", direct)
    for row in table(folder / "gates.csv"):
        print(
            row["arm"], "matched", row["passed"], "archived", any(gate(dev[row["arm"]]))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().folder)
