import unittest
from unittest.mock import patch
from research import collect


class CollectTests(unittest.TestCase):
    def test_private_record(self):
        record = dict(registration="https://osf.io/test/", include_byok=True, schedule="matched-study-v1",
                      approved_combined_usd="12", archive_sha256=collect.verify_packet.ARCHIVE_SHA256)
        self.assertEqual(collect.settings(record), ("https://osf.io/test/", 12))
        for key in record:
            with self.subTest(key=key), self.assertRaises(ValueError):
                collect.settings({k: v for k, v in record.items() if k != key})

    def test_offline_blocks_live(self):
        with patch.object(collect, "offline", return_value=True), \
                patch.object(collect.study, "execute") as execute, self.assertRaises(RuntimeError):
            collect.collect(False)
        execute.assert_not_called()
