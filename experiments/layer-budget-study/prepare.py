"""Prepare an isolated copy of the official model and original evaluator."""

from pathlib import Path


def replace(filename, old, new):
    target = Path(filename)
    source = target.read_text()
    if new in source:
        return
    if source.count(old) != 1:
        raise ValueError(f"Expected a unique patch context in {target}: {old}")
    target.write_text(source.replace(old, new))


model = "wan/modules/causal_model.py"
replace(
    model,
    "if rolled_condition:\n                if self.PC.enable",
    """if getattr(self, "cache_probe", None) is not None:
                fresh = current_end > kv_cache["global_end_index"].item()
                scheduled = current_start_frame in range(21, 123, 6)
                if fresh and rolled_condition and not scheduled:
                    raise ValueError("Physical overflow before scheduled compression")
                rolled_condition = fresh and scheduled
            if rolled_condition:
                if self.PC.enable""",
)
replace(
    model,
    "if self.PC.enable and available_slots < num_new_tokens:",
    'if self.PC.enable and (available_slots < num_new_tokens or getattr(self, "cache_probe", None) is not None):',
)
replace(
    model,
    "sink_tokens = self.sink_size * frame_seqlen",
    """sink_frames = self.cache_probe.sinks[self.probe_layer] if getattr(self, "cache_probe", None) else self.sink_size
            sink_tokens = sink_frames * frame_seqlen""",
)
replace(
    model,
    "sink_tokens_v = self.sink_size * frame_seqlen",
    "sink_tokens_v = sink_tokens",
)
replace(
    model,
    "keep_lists, protect_lists, topc_selected = _mkv_select_indices(",
    """if getattr(self, "cache_probe", None) is not None:
                            top_c = self.cache_probe.history[self.probe_layer]
                        keep_lists, protect_lists, topc_selected = _mkv_select_indices(""",
)
replace(
    model,
    "new_tokens_integrated = True",
    """if getattr(self, "cache_probe", None) is not None:
                            self.cache_probe.record(self.probe_layer, current_start_frame, forced_sink,
                                                    R_eff, len(topc_selected[0]), prev_local_end)
                        new_tokens_integrated = True""",
)
replace(
    "evaluate_segments.py",
    'for method in ("attention", "mixture"):',
    'for method in json.loads(Path("methods.json").read_text()):',
)
replace(
    "evaluate_segments.py",
    'OUT = Path("output")',
    'OUT = Path(os.environ["STUDY_OUT"])',
)
replace("generate.py", 'OUT = ROOT / "output"', 'OUT = ROOT / os.environ["STUDY_OUT"]')
