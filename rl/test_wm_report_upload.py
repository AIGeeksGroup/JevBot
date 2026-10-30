import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import upload_wm_report as upload


def report():
    return {"p1": {"status": "fail", "gate_horizon": 8,
                   "metric": "sqrt(mean_cases(mean_windows_in_case(squared_3D_error)))"},
            "results": [{"horizon": 8, "endpoint_diagnostics": {
                "all": {"case_equal": {"eef_mm": 90.87, "obj_mm": 59.98, "cases": 4}}}}]}


class ReportTests(unittest.TestCase):
    def test_uses_case_rms_not_mean_of_episode_rms(self):
        d = report()
        d['results'][0]['mean_of_episode_rms'] = {'eef_mm': 54.88, 'obj_mm': 40.67}
        result = upload.report_summary(d)
        self.assertEqual(result['wm/case_h8_eef_rms_mm'], 90.87)
        self.assertEqual(result['gate/world_model_pass'], 0)

    def test_rejects_ambiguous_or_nonfinite_report(self):
        d = report(); d['p1']['metric'] = 'mean(per_episode_RMS)'
        with self.assertRaises(ValueError): upload.report_summary(d)
        d = report(); d['results'][0]['endpoint_diagnostics']['all']['case_equal']['obj_mm'] = float('nan')
        with self.assertRaises(ValueError): upload.report_summary(d)

    def test_dry_run_does_not_load_key_or_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'report.json'; p.write_text(json.dumps(report()))
            with patch.object(sys, 'argv', ['upload', '--report', str(p), '--run-id', 'test', '--dry-run']), \
                    patch.object(upload, 'configure_wandb', side_effect=AssertionError('must not read a key')), \
                    contextlib.redirect_stdout(io.StringIO()):
                upload.main()


if __name__ == '__main__':
    unittest.main()
