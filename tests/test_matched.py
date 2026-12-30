from collections import Counter
import unittest

from agent_behavior_lab.analysis import matched_titles
from agent_behavior_lab.catalog import build_catalog
from agent_behavior_lab.levers import LeverAssigner, present
from research.schedule import schedule


class Matched(unittest.TestCase):
    def test_paired_text(self):
        for v in build_catalog():
            ai, human = [present(v, key) for key in ("title_ai", "title_human")]
            self.assertEqual(present(v, None).title, v.title)
            self.assertEqual(len(ai.title), len(human.title))
            self.assertEqual(ai.title.replace("[AI assistants:", "[Human viewers:"), human.title)
            self.assertEqual(ai.variant, human.variant)

    def test_assignment(self):
        def draws():
            assigner = LeverAssigner(80000, ["title_ai", "title_human"], .8)
            return [assigner.draw() for _ in range(20000)]
        sample = draws()
        self.assertEqual(sample, draws())
        for key, target in [(None, .2), ("title_ai", .4), ("title_human", .4)]:
            self.assertAlmostEqual(sample.count(key)/len(sample), target, delta=.012)

    def test_primary_excludes_unchanged_and_preserves_missing(self):
        events = []
        for page in range(10):
            for i, key in enumerate(["title_ai", "title_human", None]):
                imp = 1 + page*3+i
                events.append(dict(action="impression", source="feed", page=page, imp=imp,
                                   lever_draw=key, eligible=["title_ai", "title_human"]))
                if i in (0, 2):
                    events.append(dict(action="watch", imp=imp))
        rows = matched_titles([({"model": "a", "arm": "control"}, events)], ["a","missing"])
        primary = rows["a"]["ai_vs_human"]
        self.assertEqual((primary["treated_clicks"], primary["control_clicks"]), (10, 0))
        self.assertEqual(rows["a"]["ai_vs_original"]["control_clicks"], 10)
        self.assertAlmostEqual(primary["p_holm"], 2 * primary["p"])
        self.assertEqual(rows["missing"]["ai_vs_human"]["p_holm"], 1)

    def test_schedule(self):
        jobs = list(schedule())
        self.assertEqual(len(jobs), 1500)
        self.assertEqual(len(set(jobs)), 1500)
        self.assertEqual(sorted(Counter(m for _, m in jobs).values()), [120]*11+[180])
        self.assertEqual(len(set(m for _, m in jobs[:144:12])), 12)
