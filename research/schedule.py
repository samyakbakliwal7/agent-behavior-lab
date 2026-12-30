"""Generate the proposed seed-blocked order without contacting model providers."""
import csv
import sys
from pathlib import Path


def schedule():
    with Path(__file__).with_name("panel.csv").open() as f:
        models = [row["model"] for row in csv.DictReader(f)]
    scout = "meta-llama/llama-4-scout"
    if len(set(models)) != 12 or len(models) != 12 or scout not in models:
        raise ValueError("Unexpected panel")
    for i in range(180):
        offset = i % len(models)
        block = models[offset:] + models[:offset] if i < 120 else [scout]
        for model in block:
            yield 80000 + i, model


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "model"])
    writer.writerows(schedule())
