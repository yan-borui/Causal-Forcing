"""Build one isolated copy of the archived, provenance-instrumented Deep Forcing pilot."""

import shutil

from protocol import BASE, PILOT, ROOT, prompts, reference

for split in ("dev", "heldout"):
    for row in prompts(split):
        for folder, ext in (("prefix", "pt"), ("videos", "mp4"), ("meta", "json")):
            file = reference(split) / folder / f"{row['id']:03d}-attention.{ext}"
            assert file.stat().st_size > 0
    print("verified reference identities and files", split, len(prompts(split)))

work = BASE / "runtime"
work.mkdir(exist_ok=False)
for folder in ("wan", "configs", "demo_utils", "model", "pipeline", "trainer", "utils"):
    shutil.copytree(
        PILOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__")
    )
for name in ("wan_models", "assets", "quality-deps"):
    (work / name).symlink_to(PILOT / name, target_is_directory=True)
for name in ("cache_probe.py", "generate.py", "evaluate_segments.py"):
    shutil.copyfile(PILOT / name, work / name)


def edit(name, edits):
    file = work / name
    source = file.read_text()
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError((name, before, source.count(before)))
        source = source.replace(before, after)
    compile(source, name, "exec")
    file.write_text(source)


edit(
    "generate.py",
    [
        ("def load_pipeline():", "def load_pipeline(ds):"),
        ("is_ds_only=False", "is_ds_only=ds"),
        (
            'torch.load(CHECKPOINT, map_location="cpu")',
            'torch.load(CHECKPOINT, map_location="cpu", mmap=True)',
        ),
    ],
)
# Avoid allocating and randomly initializing a ~22 GB FP32 text encoder
# before replacing it with the frozen BF16 state. Each sample reseeds before drawing noise.
edit(
    "utils/wan_wrapper.py",
    [
        (
            "device=torch.device('cpu')\n        ).eval().requires_grad_(False)",
            "device=torch.device('meta')\n        ).eval().requires_grad_(False)",
        ),
        (
            "map_location='cpu', weights_only=False)\n        )",
            "map_location='cpu', weights_only=False, mmap=True), strict=True, assign=True\n        )",
        ),
    ],
)
# Only these two expressions affect the D2 positions. Record actual delta on every roll.
edit(
    "wan/modules/causal_model_DS.py",
    [
        (
            "tail_start_abs_frame = current_start_frame - tail_len_frames",
            "tail_start_abs_frame = current_start_frame + (3 if self.cache_probe.corrected else 0) - tail_len_frames",
        ),
        (
            "torch.tensor(desired_sink_abs_start, device=",
            "torch.tensor(0 if self.cache_probe.corrected else desired_sink_abs_start, device=",
        ),
        (
            "                    key_win = torch.cat([",
            "                    self.cache_probe.roll(self.probe_layer, current_start_frame, delta,\n"
            "                                          tail_len_frames, sink_len_frames, local_end_index)\n"
            "                    key_win = torch.cat([",
        ),
    ],
)
for suffix in ("", "_DS"):
    anchor = "            x = attention(roped_query, key_win, val_win)"
    edit(
        f"wan/modules/causal_model{suffix}.py",
        [
            (
                anchor,
                anchor
                + """
            probe = self.cache_probe
            if probe.clean and probe.threshold is not None:
                probe.update(self.probe_layer, current_start_frame, k, roped_key, v,
                             kv_cache, freqs, _rope_time_delta_mul_)""",
            ),
        ],
    )

# The original scorer uses a path relative to runs/<experiment>.
edit(
    "evaluate_segments.py",
    [
        ("../../vbench-cache/", str(ROOT / "vbench-cache") + "/"),
    ],
)
for name in ("videos", "prefix", "meta", "traces", "checks"):
    (BASE / "output" / name).mkdir(exist_ok=True, parents=True)
