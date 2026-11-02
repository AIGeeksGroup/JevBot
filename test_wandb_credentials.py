"""Credential regressions use fake key files and a fake SDK; nothing is uploaded."""
from __future__ import annotations

import contextlib
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import urllib.error
import unittest
from unittest.mock import Mock, patch

import wandb_credentials as credentials


class WandbCredentialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.default = self.root / "wandb2.txt"
        self.default.write_text("fake-new-default\n", encoding="utf-8")
        self.env = patch.dict(os.environ, {"WANDB_API_KEY": "fake-legacy-env",
                                         "WANDB_BASE_URL": "https://legacy.invalid"}, clear=True)
        self.env.start()
        self.default_patch = patch.object(credentials, "DEFAULT_KEY_FILE", self.default)
        self.default_patch.start()

    def tearDown(self):
        self.default_patch.stop()
        self.env.stop()
        self.tmp.cleanup()

    def key_file(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_default_new_file_overrides_legacy_environment(self):
        self.assertEqual(credentials.read_wandb_key(), "fake-new-default")

    def test_cli_file_has_priority_over_file_environment_and_default(self):
        os.environ[credentials.KEY_FILE_ENV] = str(self.key_file("env.txt", "fake-new-env"))
        cli = self.key_file("cli.txt", "fake-new-cli")
        self.assertEqual(credentials.read_wandb_key(cli), "fake-new-cli")

    def test_file_environment_has_priority_over_default(self):
        os.environ[credentials.KEY_FILE_ENV] = str(self.key_file("env.txt", "fake-new-env"))
        self.assertEqual(credentials.read_wandb_key(), "fake-new-env")

    def test_missing_default_refuses_legacy_environment(self):
        self.default.unlink()
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            credentials.read_wandb_key()

    def test_missing_cli_file_does_not_fall_back_to_a_valid_default(self):
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            credentials.read_wandb_key(self.root / "missing.txt")

    def test_empty_selected_file_does_not_fall_back(self):
        empty = self.key_file("empty.txt", " \n\t")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            credentials.configure_wandb(empty)
        self.assertEqual(os.environ["WANDB_API_KEY"], "fake-legacy-env")
        self.assertEqual(os.environ["WANDB_BASE_URL"], "https://legacy.invalid")

    def test_empty_file_environment_does_not_fall_back(self):
        os.environ[credentials.KEY_FILE_ENV] = ""
        with self.assertRaisesRegex(ValueError, "path must not be empty"):
            credentials.read_wandb_key()

    def test_unreadable_and_multiline_files_do_not_expose_content(self):
        bad = self.root / "invalid.txt"
        bad.write_bytes(b"\xffFAKE-CONTENT-MARKER")
        with self.assertRaises(ValueError) as caught:
            credentials.read_wandb_key(bad)
        self.assertNotIn("FAKE-CONTENT-MARKER", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "one nonempty key"):
            credentials.read_wandb_key(self.key_file("two.txt", "fake-one\nfake-two"))

    def test_utf8_bom_and_outer_whitespace_are_accepted(self):
        self.assertEqual(credentials.read_wandb_key(self.key_file("bom.txt", "\ufeff fake-new \n")),
                         "fake-new")

    def test_configuration_overwrites_key_and_host_without_returning_secret(self):
        metadata = credentials.configure_wandb()
        self.assertEqual(os.environ["WANDB_API_KEY"], "fake-new-default")
        self.assertEqual(os.environ["WANDB_BASE_URL"], "https://api.wandb.ai")
        self.assertNotIn("fake-new-default", json.dumps(metadata))

    def load_uploader(self):
        path = (Path(__file__).parent / "evaluations" /
                "bptt_h8_diagnostic_mc2_20261030" / "upload_wandb.py")
        spec = importlib.util.spec_from_file_location("test_h8_wandb_uploader", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def fake_sdk(self):
        run = Mock()
        run.summary = {}
        run.url = "https://wandb.ai/fake/project/runs/fake"
        sdk = types.SimpleNamespace(init=Mock(return_value=run), Table=Mock(), Video=Mock(),
                                    Artifact=Mock(), login=Mock())
        return sdk

    def test_uploader_uses_selected_file_and_never_calls_login(self):
        uploader = self.load_uploader()
        summary = json.loads((Path(uploader.__file__).parent / "summary.json").read_text(encoding="utf-8"))
        rows = [{"init_idx": i, "success": True, "steps": 15, "video": "fake.mp4"}
                for i in range(30, 40)]

        def read_report(path):
            if path.name == "summary.json":
                return summary
            if "closed_loop_prev_action" in path.name:
                return {"details": rows}
            return {"tasks": [{"episodes_detail": rows}]}

        sdk = self.fake_sdk()
        with patch.dict(sys.modules, {"wandb": sdk}), patch.object(uploader, "read", read_report), \
                patch.object(uploader, "REMOTE_RUN", self.root / "remote"), \
                patch("socket.create_connection", side_effect=AssertionError("No network in credential tests")), \
                contextlib.redirect_stdout(io.StringIO()):
            uploader.main(["--api-key-file", str(self.default)])
        sdk.init.assert_called_once()
        sdk.login.assert_not_called()
        self.assertEqual(os.environ["WANDB_API_KEY"], "fake-new-default")
        self.assertEqual(os.environ["WANDB_BASE_URL"], credentials.WANDB_BASE_URL)
        self.assertNotIn("fake-new-default", repr(sdk.init.call_args))

    def test_uploader_refuses_empty_file_before_sdk_initialization(self):
        uploader = self.load_uploader()
        sdk = self.fake_sdk()
        empty = self.key_file("empty.txt", "")
        with patch.dict(sys.modules, {"wandb": sdk}), self.assertRaises(ValueError):
            uploader.main(["--api-key-file", str(empty)])
        sdk.init.assert_not_called()

    def test_training_does_not_read_key_when_project_disabled_or_rank_is_not_main(self):
        import jev_train
        args = types.SimpleNamespace(wandb_project=None, wandb_api_key_file="never-read")
        with patch.object(credentials, "configure_wandb", side_effect=AssertionError("No key read")):
            self.assertFalse(jev_train.initialize_wandb(args, True))
            args.wandb_project = "fake-project"
            self.assertFalse(jev_train.initialize_wandb(args, False))

    def test_training_enabled_uses_file_and_never_calls_login(self):
        import jev_train
        args = types.SimpleNamespace(
            wandb_project="fake-project", wandb_api_key_file=str(self.default), lr=1e-4,
            batch_size=2, epochs=1, grad_ckpt=False, soft_weight=0., deepspeed_config=None,
            scheduler="constant", warmup_ratio=0., weight_decay=0., early_stop_patience=0,
            lora=False, lora_r=4, lora_alpha=8)
        sdk = self.fake_sdk()
        with patch.dict(sys.modules, {"wandb": sdk}):
            self.assertTrue(jev_train.initialize_wandb(args, True))
        sdk.init.assert_called_once()
        sdk.login.assert_not_called()
        self.assertEqual(os.environ["WANDB_API_KEY"], "fake-new-default")
        self.assertNotIn("fake-new-default", repr(sdk.init.call_args))

    def monitor_response(self, payload):
        response = Mock()
        response.read.return_value = json.dumps(payload).encode()
        return contextlib.nullcontext(response)

    def test_monitor_uses_only_new_file_key_in_official_basic_auth(self):
        import monitor_wandb as monitor
        with patch.object(monitor.HTTP_OPENER, "open",
                          return_value=self.monitor_response({"data": {"project": {"runs": {"edges": []}}}})) as request:
            self.assertEqual(monitor.load_runs(), {})
        sent = request.call_args.args[0]
        self.assertEqual(sent.full_url, "https://api.wandb.ai/graphql")
        scheme, encoded = sent.get_header("Authorization").split()
        self.assertEqual(scheme, "Basic")
        self.assertEqual(base64.b64decode(encoded).decode(), "api:fake-new-default")

    def test_monitor_rejects_missing_file_without_network_or_legacy_fallback(self):
        import monitor_wandb as monitor
        self.default.unlink()
        with patch.object(monitor.HTTP_OPENER, "open") as request, self.assertRaises(ValueError):
            monitor.load_runs()
        request.assert_not_called()

    def test_monitor_html_403_is_not_reported_as_a_key_failure(self):
        import monitor_wandb as monitor
        error = monitor.urllib.error.HTTPError(monitor.ENDPOINT, 403, "Forbidden",
                    {"Content-Type": "text/html; charset=UTF-8"}, io.BytesIO(b"FAKE-PRIVATE-RESPONSE"))
        with patch.object(monitor.HTTP_OPENER, "open", side_effect=error), \
                self.assertRaises(monitor.MonitorError) as caught:
            monitor.gql("query { viewer { username } }", {})
        message = str(caught.exception)
        self.assertIn("network/egress", message)
        self.assertIn("does not establish a credential failure", message)
        self.assertNotIn("FAKE-PRIVATE-RESPONSE", message)
        self.assertTrue(caught.exception.__suppress_context__)

    def test_monitor_authentication_and_api_access_denials_are_distinct(self):
        import monitor_wandb as monitor
        for status, expected in ((401, "rejected authentication"), (403, "account/project access")):
            with self.subTest(status=status):
                error = monitor.urllib.error.HTTPError(monitor.ENDPOINT, status, "Denied",
                            {"Content-Type": "application/json"}, io.BytesIO(b"FAKE-PRIVATE-RESPONSE"))
                with patch.object(monitor.HTTP_OPENER, "open", side_effect=error), \
                        self.assertRaises(monitor.MonitorError) as caught:
                    monitor.gql("query { viewer { username } }", {})
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("FAKE-PRIVATE-RESPONSE", str(caught.exception))

    def test_monitor_summarizes_and_displays_diagnostic_metrics_without_iteration(self):
        import monitor_wandb as monitor
        state = monitor.summarize({"state": "finished", "summaryMetrics": json.dumps({
            "bc/history_success_rate": 1., "bc/teacher_success_rate": 1.,
            "bc/history_mean_steps": 15., "bc/teacher_mean_steps": 37.6,
            "wm/episode_h8_eef_rms_mm": 90.87, "wm/episode_h8_object_rms_mm": 59.98,
            "gate/world_model_pass": 0, "gate/bptt_started": 0})})
        rendered = monitor.line_metrics("fake-diagnostic", state)
        for expected in ["BC history SR 100.0%", "teacher SR 100.0%", "90.87", "59.98",
                         "world-model gate FAIL", "BPTT not started"]:
            self.assertIn(expected, rendered)

    def test_monitor_tracks_constrained_fit_without_claiming_a_production_gate(self):
        import monitor_wandb as monitor
        state = monitor.summarize({"state": "finished", "summaryMetrics": json.dumps({
            "fit/objective": .001, "fit/best_objective": .0008,
            "diagnostic/status": "complete", "diagnostic/fit_h8_eef_mm": 20.,
            "diagnostic/validation_h8_eef_mm": 200.,
            "diagnostic/validation_h8_obj_mm": 80.,
            "diagnostic/fit_h8_moving_obj_mm": 15.,
            "diagnostic/fit_h8_moving_obj_persistence_mm": 60.,
            "diagnostic/fit_h8_stationary_obj_mm": 5.,
            "diagnostic/fit_h8_stationary_obj_persistence_mm": .5})})
        line = monitor.line_metrics("fake-constrained-fit", state)
        self.assertIn("fit objective 0.001", line)
        self.assertIn("diagnostic validation H8 EEF mm 200.00", line)
        self.assertIn("fit diagnostic status complete", line)
        self.assertIn("fit moving H8 object mm 15.00", line)
        self.assertIn("fit moving H8 persistence object mm 60.00", line)
        self.assertIn("fit stationary H8 persistence object mm 0.50", line)
        self.assertIsNone(state["world_model_pass"])
        self.assertNotIn("gate PASS", line)
        changes = "\n".join(monitor.metric_changes("fake", {}, state))
        self.assertIn("fit objective", changes)

    def test_monitor_shared_object_h1_does_not_claim_a_full_world_model_gate(self):
        import monitor_wandb as monitor
        state = monitor.summarize({"state": "finished", "summaryMetrics": json.dumps({
            "shared_object_h1/dev_moving_learned_mm": 17.,
            "shared_object_h1/dev_stationary_learned_mm": 6.,
            "shared_object_h1/dev_stationary_persistence_mm": .1})})
        line = monitor.line_metrics("shared-object-h1", state)
        self.assertIn("shared Object H1 dev moving mm 17.00", line)
        self.assertIn("shared Object H1 dev stationary mm 6.00", line)
        self.assertIsNone(state["world_model_pass"])
        self.assertNotIn("gate PASS", line)

    def test_monitor_tracks_missing_values_rates_gate_and_bptt_changes(self):
        import monitor_wandb as monitor
        changes = monitor.metric_changes("fake", {"bc_history_success_rate": 1., "world_model_pass": 0},
                                         {"bc_history_success_rate": None, "world_model_pass": 1,
                                          "bptt_started": 0, "wm_eef_rms_mm": 22.})
        joined = "\n".join(changes)
        for expected in ["100.0% → —", "FAIL → PASS", "BPTT — → not started", "22.00"]:
            self.assertIn(expected, joined)

    def test_monitor_prefers_case_metrics_without_mislabeling_legacy_episode_values(self):
        import monitor_wandb as monitor
        old = monitor.summarize({"summaryMetrics": {"wm/episode_h8_eef_rms_mm": 90.,
                                                    "wm/episode_h8_object_rms_mm": 60.,
                                                    "wm/episode_h8_failure_eef_rms_mm": 180.}})
        state = monitor.summarize({"state": "finished", "summaryMetrics": {
            "wm/episode_h8_eef_rms_mm": 90., "wm/episode_h8_object_rms_mm": 60.,
            "wm/episode_h8_failure_eef_rms_mm": 180.,
            "wm/case_h8_eef_rms_mm": 12., "wm/case_h8_object_rms_mm": 24.,
            "wm/case_h8_recovery_eef_rms_mm": 13., "wm/case_h8_recovery_object_rms_mm": 25.,
            "gate/status": "not_ready", "gate/world_model_pass": 0, "gate/bptt_started": 0}})
        self.assertEqual(state["wm_aggregation"], "case-equal")
        self.assertEqual(state["wm_eef_rms_mm"], 12.)
        self.assertEqual(state["wm_object_rms_mm"], 24.)
        self.assertIsNone(state["wm_failure_eef_rms_mm"], "Do not relabel an episode-only stratum as case-equal")
        rendered = monitor.line_metrics("fake", state)
        self.assertIn("H8 case-equal EEF RMS mm 12.00", rendered)
        self.assertIn("H8 case-equal recovery object RMS mm 25.00", rendered)
        self.assertIn("world-model status not_ready", rendered)
        self.assertNotIn("episode-equal", rendered)
        changes = "\n".join(monitor.metric_changes("fake", old, state))
        self.assertIn("H8 episode-equal → H8 case-equal", changes)
        self.assertNotIn("90.00 → 12.00", changes, "Different statistics are not a numeric improvement")

    def test_monitor_missing_project_has_clean_error_and_does_not_write_cache(self):
        import monitor_wandb as monitor
        cache = self.root / "state.json"
        error = io.StringIO()
        with patch.object(monitor.HTTP_OPENER, "open",
                          return_value=self.monitor_response({"data": {"project": None}})), \
                patch.object(monitor, "STATE_FILE", cache), contextlib.redirect_stderr(error):
            self.assertEqual(monitor.main([]), 1)
        self.assertIn("unavailable or not accessible", error.getvalue())
        self.assertNotIn("fake-new-default", error.getvalue())
        self.assertFalse(cache.exists())

    def test_monitor_dns_and_http_failures_are_clean_and_never_switch_host(self):
        import monitor_wandb as monitor
        for failure, expected in [
            (urllib.error.URLError("fake-new-default"), "DNS/network"),
            (urllib.error.HTTPError(monitor.ENDPOINT, 401, "fake-new-default", {}, None), "HTTP 401"),
        ]:
            with self.subTest(expected=expected):
                error = io.StringIO()
                with patch.object(monitor.HTTP_OPENER, "open", side_effect=failure) as request, \
                        contextlib.redirect_stderr(error):
                    self.assertEqual(monitor.main([]), 1)
                self.assertEqual(request.call_count, 1)
                self.assertEqual(request.call_args.args[0].full_url, monitor.ENDPOINT)
                self.assertIn(expected, error.getvalue())
                self.assertNotIn("fake-new-default", error.getvalue())
                self.assertNotIn("Traceback", error.getvalue())

    def test_monitor_does_not_follow_redirects_with_authorization(self):
        import monitor_wandb as monitor
        self.assertIsNone(monitor._NoRedirect().redirect_request(
            None, None, 302, "redirect", {}, "https://legacy.invalid"))

    def test_monitor_snapshot_and_cache_report_finished_diagnostic_changes(self):
        import monitor_wandb as monitor
        cache = self.root / "monitor" / "wandb_state_v2.json"

        def payload(gate):
            node = {"name": "fake-diagnostic", "state": "finished", "summaryMetrics": json.dumps({
                "bc/history_success_rate": 1., "bc/teacher_success_rate": 1.,
                "wm/episode_h8_eef_rms_mm": 90.87 if not gate else 22.,
                "wm/episode_h8_object_rms_mm": 59.98,
                "gate/world_model_pass": gate, "gate/bptt_started": 0})}
            return {"data": {"project": {"runs": {"edges": [{"node": node}]}}}}

        output = io.StringIO()
        with patch.object(monitor, "STATE_FILE", cache), \
                patch.object(monitor.HTTP_OPENER, "open", side_effect=[
                    self.monitor_response(payload(0)), self.monitor_response(payload(1))]), \
                contextlib.redirect_stdout(output):
            self.assertEqual(monitor.main([]), 0)
            self.assertEqual(monitor.main([]), 0)
        self.assertIn("[NEW]", output.getvalue())
        self.assertIn("BC history SR 100.0%", output.getvalue())
        self.assertIn("world-model gate FAIL → PASS", output.getvalue())
        self.assertIn("90.87 → 22.00", output.getvalue())
        self.assertNotIn("fake-new-default", cache.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
