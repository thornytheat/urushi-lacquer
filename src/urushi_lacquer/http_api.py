"""Standard-library ThreadingHTTPServer and pure dispatcher for lacquer API."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .film_replay.service import FilmReplayService, generate_sunning_dataset
from .lacquer_repo.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    RepoNotFoundError,
    VersionMismatchError,
)
from .lacquer_repo.service import LacquerRepoService
from .sap_partition.contracts import PartitionPlan, SapSample, StirWindow

ROUTE_TABLE: List[Dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service health and active refining rule"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {
        "method": "POST",
        "path": "/api/lacquer/batches",
        "summary": "Ingest, normalize, reduce, screen, and commit a lacquer vat batch",
    },
    {
        "method": "GET",
        "path": "/api/lacquer/checkpoints",
        "summary": "List persisted film model checkpoints with revision metadata",
    },
    {
        "method": "POST",
        "path": "/api/lacquer/versions/rollback",
        "summary": "Rollback active refining rule version and purge dirty accumulators",
    },
    {
        "method": "POST",
        "path": "/api/lacquer/reconcile",
        "summary": "Run pre/post reconciliation and five-mode equivalence verification",
    },
]


class LacquerHttpApp:
    """Pure request dispatcher backed by SQLite WAL lacquer services."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.repo = LacquerRepoService(db_path=db_path)
        self.replay = FilmReplayService(repo=self.repo)

    def close(self) -> None:
        self.repo.close()

    def _parse_json(self, body: bytes) -> Dict[str, Any]:
        if not body or not body.strip():
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> Tuple[int, Dict[str, Any]]:
        parsed_url = urlparse(raw_path)
        path = parsed_url.path.rstrip("/") or "/"
        query = parse_qs(parsed_url.query)

        try:
            if method == "GET" and path == "/healthz":
                return self._handle_healthz()
            if method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": ROUTE_TABLE}
            if method == "GET" and path == "/api/lacquer/checkpoints":
                return self._handle_get_checkpoints(query)
            if method == "POST" and path == "/api/lacquer/batches":
                return self._handle_post_batch(self._parse_json(body))
            if method == "POST" and path == "/api/lacquer/versions/rollback":
                return self._handle_rollback(self._parse_json(body))
            if method == "POST" and path == "/api/lacquer/reconcile":
                return self._handle_reconcile(self._parse_json(body))
            return HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {method} {path}"}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except RepoNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except (IdempotencyConflictError, OptimisticLockError, VersionMismatchError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}

    def _handle_healthz(self) -> Tuple[int, Dict[str, Any]]:
        active_rule = self.repo.get_active_rule()
        ckpts = self.repo.list_checkpoints()
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "urushi_lacquer",
            "active_version": active_rule.version_id,
            "checkpoint_count": len(ckpts),
        }

    def _handle_get_checkpoints(
        self,
        query: Dict[str, List[str]],
    ) -> Tuple[int, Dict[str, Any]]:
        rule_filter: Optional[str] = query.get("rule_version", [None])[0]
        ckpts = self.repo.list_checkpoints(rule_version=rule_filter)
        return HTTPStatus.OK, {
            "active_version": self.repo.get_active_rule().version_id,
            "count": len(ckpts),
            "checkpoints": [c.to_dict() for c in ckpts],
        }

    def _handle_post_batch(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("Missing required field: batch_id")
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ValueError("Field 'samples' must be a non-empty list")

        samples = [SapSample.from_dict(item) for item in raw_samples]
        batch_size = int(payload.get("batch_size", 16))
        num_shards = int(payload.get("num_shards", 2))
        pad_to_batch = bool(payload.get("pad_to_batch", True))
        enable_quarantine = bool(payload.get("enable_quarantine", True))

        window = None
        if "window_start" in payload and "window_end" in payload:
            window = StirWindow(
                start_hour=float(payload["window_start"]),
                end_hour=float(payload["window_end"]),
            )
        plan = PartitionPlan(
            batch_size=batch_size,
            num_shards=num_shards,
            pad_to_batch=pad_to_batch,
            window=window,
        )
        report = self.replay.process_and_reconcile_batch(
            batch_id=batch_id,
            samples=samples,
            plan=plan,
            enable_quarantine=enable_quarantine,
        )
        return HTTPStatus.OK, report.to_dict()

    def _handle_rollback(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        target = str(payload.get("target_version", "")).strip()
        if not target:
            raise ValueError("Missing required field: target_version")
        report = self.replay.inspector.execute_safe_rollback(
            target_version_id=target,
            scheduler=self.replay.scheduler,
        )
        return HTTPStatus.OK, report.to_dict()

    def _handle_reconcile(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        raw_samples = payload.get("samples")
        if isinstance(raw_samples, list) and raw_samples:
            samples = [SapSample.from_dict(item) for item in raw_samples]
        else:
            count = int(payload.get("count", 48))
            samples = generate_sunning_dataset(count=count, seed=1712)

        parity = self.replay.verify_five_mode_equivalence(samples=samples)
        return HTTPStatus.OK, {
            "active_version": self.repo.get_active_rule().version_id,
            "quarantined_total": len(self.repo.list_quarantined()),
            "retraction_total": len(self.repo.list_retractions()),
            "five_mode_parity": parity.to_dict(),
        }


class LacquerThreadingServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the lacquer dispatcher instance."""

    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], app: LacquerHttpApp) -> None:
        self.app = app
        super().__init__(server_address, _LacquerRequestHandler)


class _LacquerRequestHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler delegating all requests to LacquerHttpApp."""

    server: LacquerThreadingServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status_code))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        status, payload = self.server.app.dispatch("GET", self.path)
        self._send_json(status, payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        status, payload = self.server.app.dispatch("POST", self.path, body)
        self._send_json(status, payload)


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 18611,
    db_path: str = ":memory:",
) -> LacquerThreadingServer:
    """Create a configured ThreadingHTTPServer for lacquer refining operations."""
    app = LacquerHttpApp(db_path=db_path)
    return LacquerThreadingServer((host, port), app)
