"""Make the irreversible seed-one choice before reading any replication scores."""

import sys
from bootstrap import decide, summarize
from collect import OUT, collect
from protocol import ARMS, BASE, POLICY, REF, load, save


def main(mode):
    assert mode in ("decide", "report")
    assert POLICY == load(BASE / "reference/policy.json")
    choice_file = OUT / "decision.json"
    groups = {1: (*REF, *ARMS)}
    if mode == "report":
        primary = load(choice_file)["primary"]
        groups[2] = ("attention", primary)
        if (BASE / "seed1/offline/1859-D1.json").exists():
            groups[1] = (*groups[1], "D1")
    rows, motion, checks, probes = collect(groups, mode == "report")
    choice = decide(rows, motion, checks, POLICY)
    if choice_file.exists():
        assert load(choice_file) == choice
    else:
        assert mode == "decide"
        save(choice_file, choice)
    print("FROZEN", choice, flush=True)
    if mode == "report":
        stats = summarize(OUT, rows, motion, probes, choice["primary"])
        print("SUMMARY", len(stats))
        for r in stats:
            if r["start"] == 20 and (r["rep"] == "both" or r["kind"] == "interaction"):
                print(
                    r["kind"],
                    r["metric"],
                    [round(r[k], 4) for k in ("delta", "low", "high")],
                )


if __name__ == "__main__":
    main(sys.argv[1])
