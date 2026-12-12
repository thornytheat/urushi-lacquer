"""Command-line interface for lacquer refining demo, benchmark, replay, and server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .film_replay.service import FilmReplayService, generate_sunning_dataset
from .http_api import create_http_server
from .lacquer_repo.service import LacquerRepoService
from .sap_partition.contracts import PartitionPlan


def run_demo_command(db_path: str = ":memory:", items: int = 96) -> Dict[str, Any]:
    """Execute end-to-end lacquer refining pipeline with quarantine and 5-mode check."""
    repo = LacquerRepoService(db_path=db_path)
    try:
        replay = FilmReplayService(repo=repo)
        dataset = generate_sunning_dataset(
            count=items,
            seed=1712,
            include_sentinels=True,
            include_wrinkled_vat=True,
        )
        plan = PartitionPlan(batch_size=16, num_shards=4, pad_to_batch=True)
        reconcile = replay.process_and_reconcile_batch(
            batch_id="demo-lot-01",
            samples=dataset,
            plan=plan,
            enable_quarantine=True,
        )
        parity = replay.verify_five_mode_equivalence(samples=dataset[:48])
        return {
            "command": "demo",
            "active_version": repo.get_active_rule().version_id,
            "reconcile": reconcile.to_dict(),
            "quarantined_records": len(repo.list_quarantined()),
            "five_mode_max_grad_diff": parity.max_grad_diff,
            "five_mode_max_weight_diff": parity.max_weight_diff,
            "five_mode_passed": parity.passed,
            "reconcile_digest": reconcile.reconcile_digest,
        }
    finally:
        repo.close()


def run_bench_command(items: int = 1000, batch_size: int = 32) -> Dict[str, Any]:
    """Run O(N) throughput, P95 latency, and tracemalloc peak memory benchmark."""
    repo = LacquerRepoService(":memory:")
    try:
        replay = FilmReplayService(repo=repo)
        report = replay.run_scaling_benchmark(items=items, batch_size=batch_size)
        return {"command": "bench", **report.to_dict()}
    finally:
        repo.close()


def run_fault_replay_command(items: int = 60) -> Dict[str, Any]:
    """Replay five-mode equivalence and version-swap dirty-accumulator isolation."""
    repo = LacquerRepoService(":memory:")
    try:
        replay = FilmReplayService(repo=repo)
        dataset = generate_sunning_dataset(
            count=items,
            seed=2026,
            include_sentinels=True,
            include_wrinkled_vat=False,
        )
        parity = replay.verify_five_mode_equivalence(samples=dataset)
        version_iso = replay.verify_version_swap_isolation(samples=dataset)
        return {
            "command": "fault-replay",
            "all_passed": parity.passed and version_iso.passed,
            "five_mode_parity": parity.to_dict(),
            "version_swap_isolation": version_iso.to_dict(),
        }
    finally:
        repo.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="urushi_lacquer",
        description="Raw lacquer sunning film gloss/hardness microbatch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full lacquer refining demo pipeline")
    p_demo.add_argument("--db", default=":memory:", help="SQLite DB path or :memory:")
    p_demo.add_argument("--items", type=int, default=96, help="Synthetic sample count")

    p_bench = sub.add_parser("bench", help="Run O(N) latency and tracemalloc benchmark")
    p_bench.add_argument("--items", type=int, default=1000, help="Total lacquer samples")
    p_bench.add_argument("--batch-size", type=int, default=32, help="Microbatch size")

    p_replay = sub.add_parser(
        "fault-replay",
        help="Replay 5-mode equivalence and version-swap dirty-batch isolation",
    )
    p_replay.add_argument("--items", type=int, default=60, help="Replay sample count")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=18611, help="Bind port")
    p_serve.add_argument("--db", default=":memory:", help="SQLite DB path or :memory:")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = run_demo_command(db_path=args.db, items=args.items)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        output = run_bench_command(items=args.items, batch_size=args.batch_size)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        output = run_fault_replay_command(items=args.items)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["all_passed"] else 1
    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.app.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
