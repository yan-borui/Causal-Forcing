"""Four fixed held-out arms, the paired replication and the D1 position control."""

import sys
import time

import torch
import torch.nn.functional as F

import generate
from cache_probe import CacheProbe
from protocol import (
    ROOT,
    FACTORS,
    check_arm,
    folder,
    identity,
    load,
    original,
    prompts,
    save,
    verify,
)

S = 1560
LAYERS = (0, 14, 29)
POINTS = [y * 52 + x for y in (7, 22) for x in (6, 19, 32, 45)]


class Probe(CacheProbe):
    threshold = None
    current = None

    def __init__(self, arm, stream):
        super().__init__("attention", stream)
        Probe.current = self
        self.arm = arm
        self.ds = arm.startswith(("D1", "D2"))
        self.corrected = arm.startswith("D2")
        self.scale = FACTORS[arm]
        self.calls = self.rolls = 0
        self.rotations = [0] * 30
        self.scaled = [0] * 5
        self.times, self.visual = {}, {}
        self.ratios, self.attn, self.latents = [], [], []
        self.previous = None
        self.points = torch.tensor(POINTS, device="cuda")

    def roll(self, layer, start, delta, tail, sink, slots):
        assert self.ds and (tail, sink, slots) == (11, 10, 32760)
        self.rotations[layer] += delta
        self.gap = start + 3 - tail - self.rotations[layer] - sink
        assert self.gap == (0 if self.corrected else 3)
        self.rolls += 1

    def observe_self(self, layer, value):
        if layer in LAYERS:
            self.visual[layer] = torch.linalg.vector_norm(value, dtype=torch.float32)
        return value

    def cross(self, layer, value):
        raw = value
        if self.block >= 7 and self.step < 2 and self.scale != 1.0:
            value = value * self.scale
            self.scaled[self.step] += 1
        if layer in LAYERS:
            visual = self.visual.pop(layer)
            norm = torch.linalg.vector_norm(value, dtype=torch.float32)
            unscaled = (
                norm
                if raw is value
                else torch.linalg.vector_norm(raw, dtype=torch.float32)
            )
            self.ratios.append(
                torch.stack((visual, unscaled, norm, norm / (visual + 1.0e-6)))
            )
        return value

    def mass(self, layer, query, keys):
        if not self.clean or layer not in LAYERS:
            return
        # The two post-sink frames are selected history only in PC after
        # compression. Also retain the same spatial slots as the routing audit.
        q = query[0].unflatten(0, (3, S)).index_select(1, self.points)
        q = q.flatten(0, 1).transpose(0, 1).float()
        k = keys[0].permute(1, 2, 0)
        groups = []
        for head in range(0, q.shape[0], 2):
            logits = (
                torch.bmm(q[head : head + 2], k[head : head + 2].float())
                * q.shape[-1] ** -0.5
            )
            prob = logits.softmax(-1)
            groups.append(
                torch.stack(
                    [
                        prob[..., : 10 * S].sum(-1),
                        prob[..., 10 * S : 12 * S].sum(-1),
                        prob[..., 12 * S :].sum(-1),
                    ],
                    -1,
                ).mean((0, 1))
            )
        raw = torch.stack(groups).mean(0)
        history = raw[1] if not self.ds and self.block >= 7 else raw[1] * 0
        self.attn.append(
            torch.stack((raw[0], history, raw[1] + raw[2] - history, raw[1], raw[2]))
        )

    def begin(self, kwargs):
        self.block, self.step = divmod(self.calls, 5)
        assert kwargs["current_start"] == self.block * 3 * S
        t = float(kwargs["timestep"][0, 0].item())
        assert self.times.setdefault(self.step, t) == t
        assert abs(t - (1000.0, 937.5, 833.333333, 625.0, 0.0)[self.step]) < 0.001
        self.clean = self.step == 4
        self.calls += 1

    def end(self, result):
        assert not self.visual
        if self.step == 0:
            self.first = result[1].flatten().float()
        elif self.step == 3:
            clean = result[1].flatten().float()
            cosine = F.cosine_similarity(self.first, clean, dim=0)
            change = (
                clean.new_zeros(())
                if self.previous is None
                else torch.linalg.vector_norm(clean - self.previous)
            )
            self.latents.append(torch.stack((cosine, change)))
            self.previous = clean
            self.first = None

    def export(self, ident):
        assert (self.calls, len(self.ratios), len(self.attn), len(self.latents)) == (
            205,
            615,
            123,
            41,
        )
        assert self.rolls == (1020 if self.ds else 0)
        assert self.events == (0 if self.ds else 510)
        if not self.ds:
            assert self.total_kept_min == self.total_kept_max == 24960
            assert self.old_kept_min == self.old_kept_max == 3120
        n = 1020 if self.scale != 1.0 else 0
        assert self.scaled == [n, n, 0, 0, 0]
        mass = torch.stack(self.attn)
        assert (mass[:, :3].sum(1) - 1).abs().max().item() < 1e-5
        latent = torch.stack(self.latents).tolist()
        latent[0][1] = None
        return dict(
            **ident,
            layers=LAYERS,
            points=POINTS,
            time=self.times,
            residual_columns=["self_l2", "cross_raw_l2", "cross_l2", "rho_tv"],
            residual=torch.stack(self.ratios).view(41, 5, 3, 4).tolist(),
            latent_columns=["cos_0_3", "adjacent_l2"],
            latent=latent,
            mass_columns=["sink", "history", "recent", "slot_10_12", "slot_after_12"],
            mass=mass.view(41, 3, 5).tolist(),
        )


def compare(rep, p, arm):
    out = folder(rep)
    stem = f"{p['id']}-{arm}"
    meta = load(out / "meta" / (stem + ".json"))
    verify(meta, p, arm)
    assert meta["frames"] == 489
    prefix = torch.load(
        out / "prefix" / (stem + ".pt"), map_location="cpu", weights_only=True
    )
    assert prefix.dtype == torch.bfloat16 and prefix.shape == (1, 21, 16, 60, 104)
    result = dict(
        **identity(rep, p, arm),
        frames=489,
        dit_mib=meta["dit_peak_mib"],
        vae_mib=meta["vae_peak_mib"],
        seconds=meta["elapsed_seconds"],
    )
    if rep == 2 and arm == "attention":
        return dict(**result, reference=True, prefix_equal=None, noise_equal=None)
    ref = original(rep)
    key = f"{p['id']}-attention"
    base = load(ref / "meta" / (key + ".json"))
    verify(base, p, "attention")
    other = torch.load(
        ref / "prefix" / (key + ".pt"), map_location="cpu", weights_only=True
    )
    assert meta["initial_noise_sample"] == base["initial_noise_sample"], stem
    assert prefix.dtype == other.dtype and torch.equal(prefix, other), stem
    return dict(**result, reference=False, prefix_equal=True, noise_equal=True)


def main(rep, arm, limit):
    check_arm(rep, arm)
    out = folder(rep)
    pending = []
    for p in prompts(rep)[:limit]:
        stem = f"{p['id']}-{arm}"
        if (out / "checks" / (stem + ".json")).exists():
            assert all(
                (out / d / (stem + suffix)).is_file()
                for d, suffix in (
                    ("probes", ".json"),
                    ("meta", ".json"),
                    ("videos", ".mp4"),
                    ("prefix", ".pt"),
                )
            )
            continue
        if (out / "meta" / (stem + ".json")).exists():
            raise RuntimeError("Inspect incomplete record before resuming " + stem)
        pending.append((p, stem))
    if not pending:
        return
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    print(
        "GENERATE",
        rep,
        arm,
        len(pending),
        torch.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    torch.set_grad_enabled(False)
    generate.OUT = out
    generate.CHECKPOINT = ROOT / "weights/chunkwise/causal_forcing.pt"
    generate.CacheProbe = Probe
    ds = arm.startswith(("D1", "D2"))
    pipe, low = generate.load_pipeline(ds)
    assert type(pipe.generator.model).__name__ == (
        "CausalWanModelDS" if ds else "CausalWanModel"
    )
    assert (
        len(pipe.denoising_step_list),
        pipe.local_attn_size,
        pipe.num_frame_per_block,
    ) == (4, 21, 3)
    assert len(pipe.generator.model.blocks) == 30
    pipe.generator.register_forward_pre_hook(
        lambda m, a, kw: Probe.current.begin(kw), with_kwargs=True
    )
    pipe.generator.register_forward_hook(lambda m, a, v: Probe.current.end(v))
    for i, layer in enumerate(pipe.generator.model.blocks):
        assert layer.self_attn.sink_size == 10
        layer.cross_attn.register_forward_hook(
            lambda m, a, v, idx=i: Probe.current.cross(idx, v)
        )
    for p, stem in pending:
        generate.generate(pipe, low, p, arm)
        probe = Probe.current
        ident = identity(rep, p, arm)
        data = probe.export(ident)
        save(out / "probes" / (stem + ".json"), data)
        check = compare(rep, p, arm)
        check.update(
            rolls=probe.rolls,
            gap=getattr(probe, "gap", None),
            pc=probe.events,
            scaled=probe.scaled,
            scale=probe.scale,
            calls=probe.calls,
        )
        save(out / "checks" / (stem + ".json"), check)
        print("CHECKED", stem, check, time.strftime("%FT%T"), flush=True)
        Probe.current = None
        del probe


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
