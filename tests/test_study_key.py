import unittest
from unittest.mock import patch

from agent_behavior_lab.llm import LLMError
from research import study_key


class StudyKeyTests(unittest.TestCase):
    settings = dict(limit=12, limit_remaining=12, limit_reset=None, include_byok_in_limit=True)

    def test_cap(self):
        self.assertEqual(study_key.validate(self.settings), (12, 12))
        for changes in [dict(limit_reset="monthly"), dict(limit=13), dict(limit=None),
                        dict(limit_remaining=0), dict(limit_remaining=13), dict(limit_remaining="NaN"),
                        dict(include_byok_in_limit=False), dict(include_byok_in_limit="true")]:
            with self.subTest(changes=changes), self.assertRaises(LLMError):
                study_key.validate({**self.settings, **changes})
        for field in self.settings:
            with self.subTest(missing=field), self.assertRaises(LLMError):
                study_key.validate({k: v for k, v in self.settings.items() if k != field})

    def test_offline_blocks_credentials(self):
        with patch.object(study_key, "offline", return_value=True), \
                patch.object(study_key.runner, "load_api_key") as key, self.assertRaises(LLMError):
            study_key.check_key()
        key.assert_not_called()

    def test_distinct_key_and_read_only_endpoint(self):
        with patch.object(study_key, "offline", return_value=False), \
                patch.object(study_key.runner, "load_api_key", return_value="same") as key, \
                patch.object(study_key.httpx, "get") as get:
            with self.assertRaises(LLMError):
                study_key.check_key()
            get.assert_not_called()
            key.side_effect = ["study", "free", "pilot"]
            get.return_value.raise_for_status.return_value.json.return_value = {"data": self.settings}
            self.assertEqual(study_key.check_key(), (12, 12))
            get.assert_called_once_with("https://openrouter.ai/api/v1/key", timeout=20,
                                        follow_redirects=False, headers={"Authorization": "Bearer study"})
