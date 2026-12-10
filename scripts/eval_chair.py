#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate captions with CHAIR.")
    parser.add_argument("--cap-file", required=True)
    parser.add_argument("--coco-path", required=True)
    parser.add_argument("--chair-module-dir", required=True)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--save-path", required=True)
    args = parser.parse_args()

    sys.path.insert(0, args.chair_module_dir)
    from chair import CHAIR

    cache_path = Path(args.cache) if args.cache else None
    if cache_path and cache_path.exists():
        with cache_path.open("rb") as handle:
            evaluator = pickle.load(handle)
    else:
        evaluator = CHAIR(args.coco_path)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as handle:
                pickle.dump(evaluator, handle)

    result = evaluator.compute_chair(args.cap_file, "image_id", "caption")
    metrics = result.get("overall_metrics", {})
    summary = {
        "CHAIRs": metrics.get("CHAIRs"),
        "CHAIRi": metrics.get("CHAIRi"),
        "Precision": metrics.get("Precision"),
        "Recall": metrics.get("Recall"),
        "Recall_macro": metrics.get("Recall_macro"),
        "F1": metrics.get("F1"),
        "Len": metrics.get("Len"),
    }
    Path(args.save_path).write_text(
        json.dumps({"summary": summary, "details": result}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
