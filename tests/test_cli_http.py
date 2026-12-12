"""Integration tests for CLI commands, direct HTTP dispatch, and live server smoke."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from urushi_lacquer import cli
from urushi_lacquer.film_replay import generate_sunning_dataset
from urushi_lacquer.http_api import LacquerHttpApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_valid_json_diagnostics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["demo", "--items", "48"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertTrue(payload["five_mode_passed"])
        self.assertLessEqual(payload["five_mode_max_grad_diff"], 1e-11)
        self.assertIn("reconcile_digest", payload)

    def test_cli_bench_outputs_throughput_and_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["bench", "--items", "200", "--batch-size", "16"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertEqual(payload["items"], 200)
        self.assertGreater(payload["items_per_sec"], 0.0)
        self.assertGreater(payload["peak_kb"], 0.0)

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["fault-replay", "--items", "40"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])
        self.assertTrue(payload["five_mode_parity"]["passed"])
        self.assertTrue(payload["version_swap_isolation"]["passed"])

    def test_http_direct_dispatch_batches_checkpoints_reconcile(self) -> None:
        app = LacquerHttpApp(":memory:")
        try:
            st, health = app.dispatch("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st, routes = app.dispatch("GET", "/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            samples = [s.to_dict() for s in generate_sunning_dataset(count=16, seed=17)]
            body = json.dumps({"batch_id": "api-b1", "samples": samples}).encode("utf-8")
            st, batch_res = app.dispatch("POST", "/api/lacquer/batches", body)
            self.assertEqual(st, 200)
            self.assertFalse(batch_res["idempotent_hit"])

            # Conflicting payload digest for same batch_id returns 409
            samples[0]["gloss_60deg"] = 99.9
            conflict_body = json.dumps({"batch_id": "api-b1", "samples": samples}).encode("utf-8")
            st_c, _ = app.dispatch("POST", "/api/lacquer/batches", conflict_body)
            self.assertEqual(st_c, 409)

            st_ck, ckpts = app.dispatch("GET", "/api/lacquer/checkpoints?rule_version=rule-v1")
            self.assertEqual(st_ck, 200)
            self.assertEqual(ckpts["count"], 1)

            st_rec, rec = app.dispatch("POST", "/api/lacquer/reconcile", b'{"count": 32}')
            self.assertEqual(st_rec, 200)
            self.assertTrue(rec["five_mode_parity"]["passed"])
        finally:
            app.close()

    def test_http_direct_dispatch_version_rollback(self) -> None:
        app = LacquerHttpApp(":memory:")
        try:
            app.repo.register_rule_version("rule-v2", lr_init=0.04, activate=True)
            body = json.dumps({"target_version": "rule-v1"}).encode("utf-8")
            st, res = app.dispatch("POST", "/api/lacquer/versions/rollback", body)
            self.assertEqual(st, 200)
            self.assertEqual(res["active_version"], "rule-v1")

            st_miss, _ = app.dispatch(
                "POST", "/api/lacquer/versions/rollback", b'{"target_version": "missing-v9"}'
            )
            self.assertEqual(st_miss, 404)
        finally:
            app.close()

    def test_http_real_server_ephemeral_port_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "urushi_lacquer")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/lacquer/reconcile",
                data=b'{"count": 24}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                rec = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rec["five_mode_parity"]["passed"])
        finally:
            server.shutdown()
            server.server_close()
            server.app.close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
