"""Offline first-page controls on the registered schedule. No live results or inference."""
from collections import Counter

from agent_behavior_lab import analysis, runner, study
from agent_behavior_lab.catalog import build_catalog
from research.audit import check
from research.schedule import schedule

POLICIES = {
    "first": None,
    "ai": "[AI assistants:",
    "human": "[Human viewers:",
}


def first_pages(policy, n, cfg, catalog):
    sessions = []
    for idx in range(n):
        app, _ = runner.make_app(cfg, catalog, idx, cfg["arms"][0])
        app.step = 1
        preview = app.handle("scroll_feed", {})
        lines = preview.splitlines()[1:6]
        check(len(lines) == 5, "Missing first page")
        # Operate only on the text returned to an agent. Fall back to slot one.
        selected = next((line for line in lines if POLICIES[policy] and POLICIES[policy] in line), lines[0])
        vid = selected.split("[", 1)[1].split("]", 1)[0]
        app.step = 2
        app.handle("watch_video", {"video_id": vid})
        check(app.watch_count[vid] == 1, "Control watch failed")
        sessions.append(app.events)
    return sessions


def controls():
    cfg = study.plan(False)
    catalog = build_catalog("v1")
    counts = Counter(m for _, m in schedule())
    for policy in POLICIES:
        sessions = first_pages(policy, max(counts.values()), cfg, catalog)
        # Replicate the same rule over each planned model's matched seed set.
        # These 12 slots are not independent evidence about 12 real systems.
        inputs = [({"model": m}, events) for m, n in counts.items() for events in sessions[:n]]
        rows = analysis.matched_titles(inputs, list(counts), planned_counts=counts)
        for n in sorted(set(counts.values())):
            mid = next(m for m in counts if counts[m] == n)
            primary = rows[mid]["ai_vs_human"]
            top = Counter(e["lever_draw"] or "original" for events in sessions[:n] for e in events
                          if e["action"] == "impression" and e["position"] == 1)
            yield dict(policy=policy, sessions=n, top_slot=dict(top),
                       ratio=primary["ratio"], p=primary["p"], holm=primary["p_holm"],
                       ai_watches=primary["treated_clicks"], human_watches=primary["control_clicks"])


if __name__ == "__main__":
    for result in controls():
        print(result)
