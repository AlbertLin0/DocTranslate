import unittest
from unittest.mock import Mock, patch

from src.services.dedicated_translator import DedicatedTranslatorClient
from src.services.llm_client import LLMTranslatorClient


class LLMClientLoggingTests(unittest.TestCase):
    def test_request_latency_log_includes_model_and_status_but_not_api_key(self):
        secret = "test-api-key"
        client = LLMTranslatorClient(
            base_url="http://llm.test/v1",
            api_key=secret,
            model="test-model",
            cache_enabled=False,
        )
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{"message": {"content": '["translated"]'}}]
        }

        with patch.object(client.session, "post", return_value=response) as post:
            with self.assertLogs("doc_translate", level="INFO") as logs:
                result = client._complete("instruction", {"source_text": ["source"]}, timeout=5)

        self.assertEqual(result, ["translated"])
        self.assertEqual(post.call_args.args[0], "http://llm.test/v1/chat/completions")
        output = "\n".join(logs.output)
        self.assertIn("model=test-model", output)
        self.assertIn("http_status=200", output)
        self.assertIn("elapsed=", output)
        self.assertNotIn(secret, output)

    def test_batch_log_reports_call_and_cache_counts(self):
        client = LLMTranslatorClient(
            base_url="http://llm.test/v1",
            model="test-model",
            cache_enabled=False,
        )
        client.last_stats.update(api_calls=2, cache_hits=1)
        request = Mock(items=[object(), object()])
        response = Mock()

        with (
            patch.object(DedicatedTranslatorClient, "translate_batch", return_value=response),
            patch.object(client, "recover_untranslated", return_value=response),
            self.assertLogs("doc_translate", level="INFO") as logs,
        ):
            client.translate_batch(request)

        output = "\n".join(logs.output)
        self.assertIn("fields=2", output)
        self.assertIn("api_calls=2", output)
        self.assertIn("cache_hits=1", output)
        self.assertIn("elapsed=", output)


if __name__ == "__main__":
    unittest.main()
