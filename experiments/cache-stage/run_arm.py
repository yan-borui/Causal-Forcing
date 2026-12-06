"""Use the pilot generator and instrument the requested cache and attention interventions."""

import sys
import time

import torch

import generate
from cache_probe import CacheProbe
from protocol import OUT, ROOT, options, prompts, read, reference, save

F = 1560


class Probe(CacheProbe):
    def __init__(self, arm, stream):
        super().__init__("attention", stream)
        self.__dict__.update(options(arm))
        self.calls = self.scaled = 0
        self.clean = self.boost = False
        self.rotations = [0] * 30
        self.rolls, self.gates, self.opening = [], [], {}
        active[:] = [self]

    def roll(self, layer, start, delta, tail, sink, slots):
        assert (tail, sink, slots) == (11, 10, 32760)
        self.rotations[layer] += delta
        recent_start = start + 3 - tail
        gap = recent_start - self.rotations[layer] - sink
        self.rolls.append(
            [layer, start, delta, self.rotations[layer], recent_start, gap]
        )
        assert gap == (0 if self.corrected else 3)

    def update(self, layer, start, k, roped_key, v, cache, freqs, rotate):
        # Pool normalized, pre-RoPE keys across spatial locations and time. Use
        # the fixed first seven clean frames as the anchor, never refreshed copies.
        if start < 7:
            part = k[:, : min(3, 7 - start) * F].sum(dim=1, dtype=torch.float32)
            self.opening[layer] = self.opening.get(layer, 0) + part
            return
        if not 21 <= start <= 75:
            return
        candidate = k.mean(dim=1, dtype=torch.float32).flatten()
        anchor = self.opening[layer].flatten() / (7 * F)
        cosine = torch.cosine_similarity(anchor, candidate, dim=0).item()
        accept = cosine >= self.threshold
        self.gates.append([layer, start, cosine, int(accept)])
        if not accept:
            return
        # The clean call has already read the cache. Install all three frames
        # in the existing virtual coordinates for use by subsequent blocks.
        dest = slice(7 * F, 10 * F)
        shift = int(cache["sink_base_abs_start_frame"].item()) + 7 - start
        cache["k"][:, dest].copy_(roped_key)
        rotate(cache["k"][:, dest], freqs, shift)
        cache["v"][:, dest].copy_(v)
        if "source_token" in cache:
            cache["source_token"][:, dest] = torch.arange(
                start * F, (start + 3) * F, device=k.device
            )
            cache["topc_select_counts"][:, dest] = 0


def before_step(module, args, kwargs):
    probe = active[0]
    block, step = divmod(probe.calls, 5)
    assert kwargs["current_start"] == block * 3 * F
    probe.calls += 1
    probe.clean = step == 4
    probe.boost = block >= 7 and step < 2 and probe.scale != 1
    if probe.clean:
        assert kwargs["timestep"][0, 0].item() == 0


def scale_cross(module, args, residual):
    probe = active[0]
    if probe.boost:
        probe.scaled += 1
        return residual * probe.scale


def run(split, arm, limit):
    cfg = options(arm)
    rows = prompts(split)[:limit]
    work = [(p, f"{p['id']:03d}-{arm}") for p in rows]
    work = [
        (p, key) for p, key in work if not (OUT / "checks" / (key + ".json")).exists()
    ]
    if not work:
        return
    print(
        "GEN",
        arm,
        cfg,
        torch.__version__,
        torch.cuda.get_device_name(),
        time.strftime("%FT%T"),
    )
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    pipe, low = generate.load_pipeline(cfg["ds"])
    assert (
        len(pipe.denoising_step_list),
        pipe.num_frame_per_block,
        pipe.local_attn_size,
    ) == (4, 3, 21)
    assert len(pipe.generator.model.blocks) == 30
    assert (type(pipe.generator.model).__name__ == "CausalWanModelDS") == cfg["ds"]
    pipe.generator.register_forward_pre_hook(before_step, with_kwargs=True)
    for block in pipe.generator.model.blocks:
        assert block.self_attn.sink_size == 10
        if cfg["scale"] != 1:
            block.cross_attn.register_forward_hook(scale_cross)
    for p, key in work:
        active.clear()
        # Recompute interrupted samples whose metadata was saved before the check.
        if (OUT / "meta" / (key + ".json")).exists():
            (OUT / "meta" / (key + ".json")).replace(
                OUT / "meta" / (key + ".interrupted")
            )
        generate.generate(pipe, low, p, arm)
        probe = active[0]
        ref = reference(split)
        stem = f"{p['id']:03d}-attention"
        baseline = read(ref / "meta" / (stem + ".json"))
        meta = read(OUT / "meta" / (key + ".json"))
        assert baseline["seed"] == meta["seed"] == p["seed"]
        assert baseline["initial_noise_sample"] == meta["initial_noise_sample"]
        before = torch.load(
            ref / "prefix" / (stem + ".pt"), map_location="cpu", weights_only=True
        )
        after = torch.load(
            OUT / "prefix" / (key + ".pt"), map_location="cpu", weights_only=True
        )
        assert before.shape == after.shape == (1, 21, 16, 60, 104)
        assert before.dtype == after.dtype == torch.bfloat16 and torch.equal(
            before, after
        ), key
        assert probe.calls == 205 and probe.scaled == (2040 if cfg["scale"] != 1 else 0)
        assert len(probe.gates) == (570 if cfg["threshold"] else 0)
        if cfg["ds"]:
            assert probe.events == 0 and len(probe.rolls) == 1020
        else:
            assert (
                probe.events == 510
                and meta["old_tokens"] == [3120] * 2
                and meta["cache_tokens"] == [24960] * 2
            )
        check = dict(
            split=split,
            id=p["id"],
            seed=p["seed"],
            arm=arm,
            config=cfg,
            prefix_equal=True,
            noise_sample_equal=True,
            calls=probe.calls,
            scaled=probe.scaled,
            pc_events=probe.events,
            rolls=probe.rolls,
            gates=probe.gates,
            elapsed=meta["elapsed_seconds"],
            dit_mib=meta["dit_peak_mib"],
            vae_mib=meta["vae_peak_mib"],
        )
        save(OUT / "checks" / (key + ".json"), check)
        print(
            "PAIRED",
            key,
            "prefix exact",
            check["dit_mib"],
            check["vae_mib"],
            time.strftime("%FT%T"),
        )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    generate.OUT = OUT
    generate.CHECKPOINT = ROOT / "weights/chunkwise/causal_forcing.pt"
    generate.CacheProbe = Probe
    active = []
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
