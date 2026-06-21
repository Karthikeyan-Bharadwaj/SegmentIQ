"""SegmentIQ command-line interface: run | serve | show."""

from __future__ import annotations

import argparse
import json

from .config import AppConfig, load_config
from .logging_setup import get_logger
from .paths import DEFAULT_CONFIG, ensure_dirs
from .pipeline import run_pipeline
from .store import SegmentStore

log = get_logger(__name__)


def _load(args) -> AppConfig:
    path = args.config or DEFAULT_CONFIG
    try:
        return load_config(path)
    except FileNotFoundError:
        log.warning("config %s not found; using defaults", path)
        return AppConfig()


def cmd_run(args) -> None:
    ensure_dirs()
    cfg = _load(args)
    result = run_pipeline(cfg)
    print(f"run_id={result.run_id}  method={result.cluster_method}  k={result.best_k}  "
          f"projection={result.projection}")
    if result.holdout:
        h = result.holdout
        print(f"CLV holdout: pred_total={h['pred_total']:.0f} actual_total={h['actual_total']:.0f} "
              f"corr={h['correlation']:.3f} mae={h['mae']:.3f}")
    print("\nsegment  name                  n      recency  freq   monetary   median_CLV")
    for _, r in result.profile.iterrows():
        print(f"{int(r['segment']):<7} {r['name']:<20} {int(r['n_customers']):<6} "
              f"{r['recency_days']:<8.0f} {r['frequency']:<6.0f} {r['monetary']:<10.2f} "
              f"{r.get('predicted_clv', float('nan')):.2f}")


def cmd_show(args) -> None:
    cfg = _load(args)
    store = SegmentStore(cfg.store.db_path)
    rid = args.run_id or store.latest_run()
    if rid is None:
        print("no runs found")
        return
    print(json.dumps({"run_id": rid, "segments": store.get_segments(rid)}, indent=2))
    store.close()


def cmd_serve(args) -> None:
    import uvicorn

    cfg = _load(args)
    uvicorn.run("segmentiq.api.main:app", host=cfg.api.host, port=cfg.api.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="segmentiq", description="Segmentation + probabilistic CLV")
    p.add_argument("--config", help="path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="run the full pipeline").set_defaults(func=cmd_run)
    show = sub.add_parser("show", help="show stored segments")
    show.add_argument("--run-id", type=int)
    show.set_defaults(func=cmd_show)
    sub.add_parser("serve", help="serve FastAPI").set_defaults(func=cmd_serve)
    return p


def app(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    app()
