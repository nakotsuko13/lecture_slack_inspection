#!/usr/bin/env python3
"""過学習防止のため、scenario_id 単位で層別分割 (Dev / Holdout Test) を生成する。

6 言語対訳が同じ scenario_id を共有するため、行単位ではなく scenario_id 単位で
分割し、同一シナリオが Dev と Test にまたがるデータリークを防ぐ。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from load_dataset import ARTICLES, read_rows, to_testcases
import yaml


def split_by_scenario(rows: list[dict], dev_ratio: float = 0.6, seed: int = 42) -> tuple[list[dict], list[dict]]:
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_scenario[r["scenario_id"]].append(r)

    # シナリオの種類 (警告/非警告 + 混在) ごとに層別分割
    buckets: dict[tuple[bool, bool], list[str]] = defaultdict(list)
    for sc_id, items in sorted(by_scenario.items()):
        is_mixed = sc_id.startswith("X")
        is_viol = str(items[0]["is_violation"]).strip().lower() in ("true", "1", "yes")
        buckets[(is_mixed, is_viol)].append(sc_id)

    rng = random.Random(seed)
    dev_scenarios: set[str] = set()
    for key in sorted(buckets):
        sc_ids = list(buckets[key])
        rng.shuffle(sc_ids)
        n_dev = max(1, round(len(sc_ids) * dev_ratio))
        dev_scenarios.update(sc_ids[:n_dev])

    dev_rows = [r for r in rows if r["scenario_id"] in dev_scenarios]
    test_rows = [r for r in rows if r["scenario_id"] not in dev_scenarios]
    return dev_rows, test_rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "datasets")
    ap.add_argument("--dev-ratio", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = read_rows(args.dataset)
    dev_rows, test_rows = split_by_scenario(rows, dev_ratio=args.dev_ratio, seed=args.seed)

    article_ids = {x["id"] for x in json.loads(ARTICLES.read_text(encoding="utf-8"))["articles"]}
    for name, subset in (("dev", dev_rows), ("holdout", test_rows)):
        _write_jsonl(args.out_dir / f"{name}.jsonl", subset)
        cases = to_testcases(subset, article_ids)
        (args.out_dir / f"testcases_{name}.yaml").write_text(
            yaml.safe_dump(cases, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        n_sc = len({r["scenario_id"] for r in subset})
        n_v = sum(1 for c in cases if c["vars"]["expected_is_violation"])
        print(f"{name}: {len(subset)} 件 ({n_sc} シナリオ, 違反 {n_v}, 非違反 {len(subset) - n_v})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
