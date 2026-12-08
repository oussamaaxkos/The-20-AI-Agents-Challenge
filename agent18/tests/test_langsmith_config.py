import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from observability.tracing import report_langsmith_status


class LangSmithConfigTests(unittest.TestCase):
    def test_disabled_tracing_does_not_require_credentials(self):
        with patch.dict(os.environ, {}, clear=True):
            with redirect_stdout(StringIO()):
                self.assertFalse(report_langsmith_status())

    def test_enabled_tracing_requires_agent_destination_and_key(self):
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}, clear=True):
            with self.assertRaisesRegex(ValueError, "LANGSMITH_API_KEY"):
                report_langsmith_status()

    def test_valid_configuration_enables_tracing(self):
        config = {
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "test-key",
            "LANGSMITH_AGENT_ID": "agent18",
            "LANGSMITH_AGENT_ENVIRONMENT": "local",
        }
        with patch.dict(os.environ, config, clear=True):
            with redirect_stdout(StringIO()):
                self.assertTrue(report_langsmith_status())


if __name__ == "__main__":
    unittest.main()
