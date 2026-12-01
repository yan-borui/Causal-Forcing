import json
from pathlib import Path


class CacheProbe:
    def __init__(self, method, stream):
        config = json.loads(Path("allocations.json").read_text())[method]
        self.history, self.sinks = config["history"], config["sinks"]
        self.events = 0
        self.total_kept_min = self.old_kept_min = 100000
        self.total_kept_max = self.old_kept_max = 0
        self.counts = [0] * 30
        self.stream = stream

    def record(self, layer, frame, sink, recent, old, total):
        if (
            frame != 21 + 6 * self.counts[layer]
            or sink != 1560 * self.sinks[layer]
            or recent != 6240
            or old != self.history[layer]
            or total != sink + recent + old
        ):
            raise ValueError(
                f"Unexpected cache state: {layer=} {frame=} {sink=} {recent=} {old=} {total=}"
            )
        self.counts[layer] += 1
        self.events += 1
        self.total_kept_min = min(self.total_kept_min, total)
        self.total_kept_max = max(self.total_kept_max, total)
        self.old_kept_min = min(self.old_kept_min, old)
        self.old_kept_max = max(self.old_kept_max, old)
        self.stream.write(
            json.dumps(dict(layer=layer, frame=frame, old=old, total=total)) + "\n"
        )
