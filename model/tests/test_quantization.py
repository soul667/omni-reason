"""Quantization defaults and backend rejection do not require CUDA/weights."""
import contextlib
import io
import unittest
from unittest.mock import patch
from omni_reason import cli
from omni_reason.quantization import apply_quantization


class QuantizationTests(unittest.TestCase):
    def test_default_does_not_touch_pipeline(self):
        self.assertEqual(apply_quantization(None)['mode'], 'none')

    def test_fp8_rejects_unvalidated_text_target(self):
        with self.assertRaises(ValueError):
            apply_quantization(None, 'fp8', 'both')

    def test_invalid_mode_fails_before_runtime_import(self):
        with self.assertRaises(ValueError):
            apply_quantization(None, 'int4')

    def test_trainium_rejects_quantization_before_download(self):
        with patch('omni_reason.assets.prepare_assets') as download, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['--backend', 'trainium', '--quantization', 'int8']), 2)
            download.assert_not_called()

    def test_dry_run_records_quantization(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['--dry-run', '--quantization', 'int8', '--quantize-target', 'both']), 0)
        self.assertIn('"quantization": "int8"', output.getvalue())
        self.assertIn('"quantize_target": "both"', output.getvalue())
