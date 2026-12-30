import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research import position_checks as pc


class PositionChecks(unittest.TestCase):
    def test_no_early_analysis(self):
        with TemporaryDirectory() as tmp, patch.object(pc, "audit") as audit:
            folder = Path(tmp)
            (folder / "run_config.json").write_text(json.dumps({"schedule": [[1, "a"]]}))
            (folder / "status.json").write_text('{"processed":0}')
            with self.assertRaisesRegex(ValueError, "blinded"):
                list(pc.rows(folder))
            audit.assert_not_called()

    def test_timing_flags_keep_registered_counts(self):
        a = dict(action="impression", source="feed", imp=1, step=1, position=1,
                 lever_draw="title_ai", repeat=False)
        w = dict(action="watch", source="feed", imp=1, step=2, rewatch=False)
        c = pc.by_position([a, w, dict(w, rewatch=True), dict(a, imp=2, repeat=True),
                            dict(w, imp=2), dict(a, imp=3, source="search"),
                            dict(a, imp=4, step=3), dict(w, imp=4, step=3)], 3)
        self.assertEqual([c[(1, "title_ai"), name] for name in pc.FIELDS[6:]], [2, 2, 1, 1])
