import torch
from cache_probe import frame_diversity, standardize
from quota_selection import QuotaProbe, frame_ranks


class HybridProbe(QuotaProbe):
    layers = {
        "hybrid_mid_deep": range(10, 30),
        "hybrid_mid_only": range(10, 20),
        "hybrid_deep_only": range(20, 30),
    }
    pools = {"funnel_1.5x": 4680, "funnel_2.0x": 6240}

    def __init__(self, method, stream):
        super().__init__("attention", stream)
        self.arm = method

    def rank(self, fused, keys, origins, sink, recent, spatial):
        self.method = (
            "capped" if self.layer in self.layers.get(self.arm, ()) else "attention"
        )
        self.decision_record = {}
        if self.arm in self.pools:
            self.keys = keys
        return super().rank(fused, keys, origins, sink, recent, spatial)

    def adjust_selection(
        self,
        layer,
        query,
        fused,
        scores,
        origins,
        info,
        sink,
        recent,
        spatial,
        top_c,
        counts,
        reuse,
        selection,
        selector,
    ):
        assert top_c == 3120 and layer == self.layer
        if self.arm not in self.pools:
            return super().adjust_selection(
                layer,
                query,
                fused,
                scores,
                origins,
                info,
                sink,
                recent,
                spatial,
                top_c,
                counts,
                reuse,
                selection,
                selector,
            )
        native = selection[2][0]
        options = dict(
            T=len(origins),
            R_eff=recent,
            sink_tokens=sink,
            device=fused.device,
            topc_counts=counts,
            topc_max_reuse=reuse,
        )
        pool = selector(fused, top_c=self.pools[self.arm], **options)[2][0]
        assert len(pool) == self.pools[self.arm]
        diversity, _ = frame_diversity(self.keys[0, pool], origins[pool], spatial)
        del self.keys
        rank = 0.5 * standardize(fused[0, pool], 0) + 0.5 * diversity
        cap = torch.bincount(origins[native] // spatial).max()
        _, group, sizes = torch.unique(
            origins[pool] // spatial, return_inverse=True, return_counts=True
        )
        order, within = frame_ranks(rank, group, sizes)
        eligible = order[within < cap]
        assert len(eligible) >= top_c
        masked = torch.full_like(fused, -torch.inf)
        masked[0, pool[eligible]] = rank[eligible]
        chosen = selector(masked, top_c=top_c, **options)
        assert torch.isfinite(masked[0, chosen[2][0]]).all()
        self.policy_stats["decisions"] += 1
        self.decision_record = dict(pool=len(pool), native_cap=int(cap))
        return chosen
