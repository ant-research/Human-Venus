"""Dataset interface for benchmark input preparation and native scoring."""
from config import load
from parsing import score_benchmark
from preprocessing import prepare_benchmark

BENCHMARKS = [
    "humanvbench",
    "favor",
    "humansense",
    "nextqa",
    "human_mme_project_8D",
    "video_holmes",
    "mvbench",
    "perception_test",
    "intentbench",
]


class Suite:
    def __init__(self, benchmark, processor, media_root=None):
        assert benchmark in BENCHMARKS
        self.b = benchmark
        self.processor = processor
        self.items = load(benchmark, media_root=media_root)
        self.catalog = [
            dict(index=i, key=v["sample_key"], task=v.get("task", "unknown"))
            for i, v in enumerate(self.items)
        ]

    def prepare(self, index):
        item = self.items[index]
        batch, info = prepare_benchmark(self.processor, self.b, item)
        return (batch, info, item["prompt"])

    def score(self, index, text):
        return score_benchmark(self.b, self.items[index], text)

    def record_extra(self, index):
        return self.items[index].get("_extra", {})
