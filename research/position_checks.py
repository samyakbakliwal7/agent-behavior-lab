"""Descriptive supplement only. Require a completed, audited study before reading outcomes."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from agent_behavior_lab import runner
from research.audit import audit, check
from research.preflight import delivery
from research.verify_packet import verify

LABELS = ("title_ai", "title_human", None)
FIELDS = ("mode", "model", "sample", "inference_status", "position", "title",
          "first_previews", "first_watches", "last_turn_previews", "same_turn_watches")


def by_position(events, steps):
    """Count as registered, flag timing problems separately, and never count a rewatch."""
    previews = {}
    counts = Counter()
    seen = set()
    for event in events:
        if event.get("source") != "feed":
            continue
        if event["action"] == "impression" and not event["repeat"]:
            item = event["imp"]
            key = event["position"], event["lever_draw"]
            check(item not in previews and key[0] in range(1, 6) and key[1] in LABELS,
                  "Unexpected feed preview")
            check(0 < event["step"] <= steps, "Invalid preview turn")
            previews[item] = key, event["step"]
            counts[key, "first_previews"] += 1
            if event["step"] == steps:
                counts[key, "last_turn_previews"] += 1
        elif event["action"] == "watch" and not event["rewatch"] and event["imp"] in previews:
            item = event["imp"]
            key, turn = previews[item]
            check(item not in seen and turn <= event["step"] <= steps, "Invalid first watch")
            seen.add(item)
            counts[key, "first_watches"] += 1
            if turn == event["step"]:
                counts[key, "same_turn_watches"] += 1
    return counts


def rows(directory):
    cfg = json.loads((directory / "run_config.json").read_bytes())
    status = json.loads((directory / "status.json").read_bytes())
    check(status["processed"] == len(cfg["schedule"]) and "inconclusive" in status,
          "Collection incomplete. Keep outcomes blinded.")
    check(cfg["study_mode"] in ("synthetic", "live"), "Unknown study mode")
    if cfg["study_mode"] == "live":
        verify()
    report = audit(directory)
    missing = set(map(tuple, status["missing_after_retry"]))
    failures = Counter(model for _, model in missing)
    planned = Counter(model for _, model in cfg["schedule"])
    excluded = {m for m, n in planned.items() if 20 * failures[m] > n}
    check(set(report["inconclusive"]) == excluded, "Failure threshold differs from registration")
    delivery(directory, True)
    tables = {}
    for seed, model in cfg["schedule"]:
        sample = "shared_120" if seed < 80120 else "scout_extra_60"
        table = tables.setdefault((model, sample), Counter())
        if (seed, model) in missing:
            continue
        paths = runner.session_paths(directory, model, seed - cfg["session"]["base_seed"])
        turns = json.loads(paths["summary"].read_bytes())["steps"]
        events = (json.loads(line) for line in paths["events"].read_bytes().splitlines())
        table.update(by_position(events, turns))
    for (model, sample), counts in tables.items():
        flag = "inconclusive" if model in excluded else "within_failure_limit"
        for pos in range(1, 6):
            for label in LABELS:
                yield (cfg["study_mode"], model, sample, flag, pos, label or "original",
                       *(counts[(pos, label), field] for field in FIELDS[6:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = list(rows(args.directory))
    writer = csv.writer(sys.stdout)
    writer.writerow(FIELDS)
    writer.writerows(records)
