"""Create a private runtime from the archived cache experiment. Never edit the sources."""

from pathlib import Path
import shutil
from protocol import BASE, OLD, HELD, POLICY, folder, load, prompts, save

runtime = BASE / "runtime"
reference = BASE / "reference"
assert not runtime.exists()
for rep in (1, 2):
    for name in (
        "checks",
        "meta",
        "prefix",
        "videos",
        "traces",
        "probes",
        "metrics",
        "offline",
    ):
        (folder(rep) / name).mkdir(parents=True, exist_ok=True)
for name in ("tmp", "logs", "summary", "cache", "panels", "reference"):
    (BASE / name).mkdir(exist_ok=True)

shutil.copyfile(HELD / "prompts_heldout.json", reference / "prompts_heldout.json")
assert (reference / "prompts_heldout.json").read_bytes() == (
    OLD / "reference/prompts_heldout.json"
).read_bytes()
rows = prompts(1)
assert [(p["id"], p["prompt"]) for p in rows] == [
    (p["id"], p["prompt"]) for p in load(reference / "manifest.json")["prompts"]
]
for p in rows:
    assert (HELD / "deep/output/prefix" / f"{p['id']}-attention.pt").is_file()
save(reference / "policy.json", POLICY)
save(reference / "seed2.json", prompts(2))
shutil.copytree(
    OLD / "runtime",
    runtime,
    symlinks=True,
    ignore=shutil.ignore_patterns("__pycache__"),
)
(BASE / "deps").symlink_to(OLD / "deps", target_is_directory=True)

# Observe the exact tensor added after the learned self-attention gate, and the
# Q/K already supplied to attention. No extra transformer or attention forward.
for name in ("causal_model.py", "causal_model_DS.py"):
    file = runtime / "wan/modules" / name
    code = file.read_text()
    delta = (
        "(y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)"
    )
    site = "x = x + " + delta
    readout = "x = attention(roped_query, key_win, val_win)"
    assert code.count(site) == code.count(readout) == 1
    code = code.replace(
        site,
        "x = x + self.self_attn.cache_probe.observe_self(self.self_attn.probe_layer, "
        + delta
        + ")",
    )
    code = code.replace(
        readout,
        "self.cache_probe.mass(self.probe_layer, roped_query, key_win)\n            "
        + readout,
    )
    compile(code, str(file), "exec")
    file.write_text(code)
print("PREPARED", BASE, len(rows), "frozen prompts and prefix references", flush=True)
