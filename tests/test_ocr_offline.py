"""OCR client: a lost connection gives a clear message and later labels fail fast."""

import unittest
from unittest import mock

import requests

from engine.ocr_client import OFFLINE_MESSAGE, OcrError, OcrSpaceClient


class OcrOfflineTests(unittest.TestCase):
    def test_connection_lost_mid_run_fails_fast_with_clear_message(self):
        client = OcrSpaceClient("key", retries=1, min_interval=0)
        with mock.patch("engine.ocr_client.requests.post", side_effect=requests.ConnectionError("no route")) as post, \
                mock.patch("engine.ocr_client.time.sleep"):
            with self.assertRaises(OcrError) as first:
                client.recognize(b"png-1")
            self.assertEqual(str(first.exception), OFFLINE_MESSAGE)
            self.assertEqual(post.call_count, 2)  # first try + one retry
            with self.assertRaises(OcrError) as second:
                client.recognize(b"png-2")
            self.assertEqual(str(second.exception), OFFLINE_MESSAGE)
            self.assertEqual(post.call_count, 2)  # no further network calls

    def test_other_failures_keep_their_own_message(self):
        client = OcrSpaceClient("key", retries=0, min_interval=0)
        with mock.patch("engine.ocr_client.requests.post", side_effect=requests.ReadTimeout("slow")), \
                mock.patch("engine.ocr_client.time.sleep"):
            with self.assertRaises(OcrError) as ctx:
                client.recognize(b"png")
        self.assertIn("request failed", str(ctx.exception))
        self.assertFalse(client.offline)


if __name__ == "__main__":
    unittest.main()
