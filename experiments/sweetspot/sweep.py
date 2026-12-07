"""Three fixed D2 arms. Reuse the cache-stage runtime and its development-only scorer."""

import os
from pathlib import Path
import sys
import time

import torch
from protocol import prompts, read, reference, save

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output"
ROOT = Path(os.environ["CF_ROOT"])
ARMS = {"D2_C1_108": (1.08, 2), "D2_C1_112": (1.12, 2), "D2_C1_step0_115": (1.15, 1)}
SPATIAL = 1560


def generate_arm(arm, limit):
    import generate
    from cache_probe import CacheProbe

    factor, steps = ARMS[arm]
    active = []

    class Probe(CacheProbe):
        corrected = True
        threshold = None

        def __init__(self, method, stream):
            super().__init__("attention", stream)
            assert method == arm
            self.calls = 0
            self.rotations = [0] * 30
            self.scaled = [0] * 5
            self.rolls = 0
            self.times = {}
            active[:] = [self]

        def roll(self, layer, start, delta, tail, sink, slots):
            assert (tail, sink, slots) == (11, 10, 32760)
            self.rotations[layer] += delta
            assert self.rotations[layer] + sink == start + 3 - tail
            self.rolls += 1

    def before_step(module, args, kwargs):
        probe = active[0]
        block, step = divmod(probe.calls, 5)
        assert kwargs["current_start"] == block * 3 * SPATIAL
        timestep = float(kwargs["timestep"][0, 0].item())
        assert probe.times.setdefault(step, timestep) == timestep
        if step == 0:
            assert timestep == 1000
        if step == 4:
            assert timestep == 0
        probe.clean = step == 4
        probe.step = step
        probe.boost = block >= 7 and step < steps
        probe.calls += 1

    def cross_residual(module, args, value):
        probe = active[0]
        if probe.boost:
            probe.scaled[probe.step] += 1
            return value * factor

    generate.OUT = OUT
    generate.CHECKPOINT = ROOT / "weights/chunkwise/causal_forcing.pt"
    generate.CacheProbe = Probe
    torch.set_grad_enabled(False)
    rows = prompts("dev")[:limit]
    pending = [(p, f"{p['id']:03d}-{arm}") for p in rows]
    pending = [
        (p, key) for p, key in pending if not (OUT / "checks" / f"{key}.json").exists()
    ]
    if not pending:
        return
    print(
        "GENERATE",
        arm,
        factor,
        steps,
        "remaining",
        len(pending),
        time.strftime("%FT%T"),
    )
    pipe, low = generate.load_pipeline(True)
    assert type(pipe.generator.model).__name__ == "CausalWanModelDS"
    assert (
        len(pipe.denoising_step_list),
        pipe.local_attn_size,
        pipe.num_frame_per_block,
    ) == (4, 21, 3)
    assert len(pipe.generator.model.blocks) == 30
    pipe.generator.register_forward_pre_hook(before_step, with_kwargs=True)
    for block in pipe.generator.model.blocks:
        assert block.self_attn.sink_size == 10
        block.cross_attn.register_forward_hook(cross_residual)
    for p, key in pending:
        active.clear()
        meta_file = OUT / "meta" / f"{key}.json"
        if meta_file.exists():
            raise RuntimeError(f"Inspect incomplete metadata before resuming {key}")
        generate.generate(pipe, low, p, arm)
        probe = active[0]
        meta = read(meta_file)
        stem = f"{p['id']:03d}-attention"
        original = reference("dev")
        ref = read(original / "meta" / (stem + ".json"))
        assert p["seed"] == meta["seed"] == ref["seed"] == 24000 + p["id"]
        assert (meta["id"], meta["frames"], meta["method"]) == (p["id"], 489, arm)
        assert meta["initial_noise_sample"] == ref["initial_noise_sample"]
        a = torch.load(
            original / "prefix" / (stem + ".pt"), map_location="cpu", weights_only=True
        )
        b = torch.load(
            OUT / "prefix" / (key + ".pt"), map_location="cpu", weights_only=True
        )
        assert a.shape == b.shape == (1, 21, 16, 60, 104)
        assert a.dtype == b.dtype == torch.bfloat16 and torch.equal(a, b), key
        assert probe.events == 0 and probe.calls == 205 and probe.rolls == 1020
        assert probe.scaled == [1020] * steps + [0] * (5 - steps)
        audit = dict(
            id=p["id"],
            seed=p["seed"],
            arm=arm,
            factor=factor,
            times=probe.times,
            scaled=probe.scaled,
            rolls=probe.rolls,
            pc_events=probe.events,
            gap=0,
            prefix_equal=True,
            noise_sample_equal=True,
            elapsed=meta["elapsed_seconds"],
            dit_mib=meta["dit_peak_mib"],
            vae_mib=meta["vae_peak_mib"],
        )
        save(OUT / "checks" / f"{key}.json", audit)
        print(
            "PAIRED",
            key,
            "prefix exact, scaled",
            probe.scaled,
            "peaks",
            audit["dit_mib"],
            audit["vae_mib"],
            time.strftime("%FT%T"),
        )


if __name__ == "__main__":
    action, arm, count = sys.argv[1:]
    assert arm in ARMS and count in ("1", "12") and action in ("generate", "score")
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    print("ENV", sys.executable, torch.__version__, torch.cuda.get_device_name())
    if action == "generate":
        generate_arm(arm, int(count))
    else:
        import score

        score.BASE, score.OUT = BASE, OUT
        score.main("dev", arm, int(count))
