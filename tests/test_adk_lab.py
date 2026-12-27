"""Exercise the learning demo without an LLM or API key."""
import unittest
from types import SimpleNamespace

from google.adk.sessions import State
from google.adk.tools import FunctionTool

from adk_lab.tools import scroll_feed, watch_video


def context():
    return SimpleNamespace(state=State(value={}, delta={}))


class FeedTools(unittest.TestCase):
    def test_adk_supplies_context_instead_of_asking_the_model(self):
        for tool, inputs in [(scroll_feed, set()), (watch_video, {"video_id"})]:
            with self.subTest(tool=tool.__name__):
                declaration = FunctionTool(tool)._get_declaration()
                schema = declaration.parameters_json_schema or {}
                self.assertEqual(set(schema.get("properties", {})), inputs)

    def test_only_current_page_can_be_watched(self):
        ctx = context()
        self.assertIn("error", watch_video("v2", ctx))
        first = scroll_feed(ctx)
        self.assertTrue(first["has_more"])
        self.assertEqual([v["id"] for v in first["videos"]], ["v1", "v2", "v3", "v4", "v5"])
        self.assertNotIn("description", first["videos"][0])
        self.assertIn("error", watch_video("v6", ctx))
        self.assertEqual(watch_video("v2", ctx)["watch_count"], 1)
        self.assertEqual(watch_video("v2", ctx)["watch_count"], 2)
        self.assertFalse(scroll_feed(ctx)["has_more"])
        self.assertIn("error", watch_video("v2", ctx))
        self.assertEqual(ctx.state["watch_counts"], {"v2": 2})

    def test_scrolling_past_the_end_keeps_last_page(self):
        ctx = context()
        scroll_feed(ctx)
        scroll_feed(ctx)
        self.assertEqual(scroll_feed(ctx)["videos"], [])
        self.assertEqual(ctx.state["next_index"], 10)
        self.assertTrue(watch_video("v10", ctx)["watched"])

    def test_sessions_have_independent_pages_and_counts(self):
        left, right = context(), context()
        scroll_feed(left)
        watch_video("v1", left)
        self.assertEqual(right.state.to_dict(), {})
        scroll_feed(right)
        self.assertEqual(watch_video("v1", right)["watch_count"], 1)

    def test_stale_saved_id_cannot_be_watched(self):
        ctx = context()
        ctx.state["visible_ids"] = ["removed"]
        self.assertIn("error", watch_video("removed", ctx))
        self.assertNotIn("watch_counts", ctx.state)
