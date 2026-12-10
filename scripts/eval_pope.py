#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path


def binary_answer(text: str) -> int:
    first_sentence = text.split(".", 1)[0].replace(",", "")
    words = first_sentence.lower().split()
    return 0 if "no" in words or "not" in words else 1


def evaluate(predictions: list[int], labels: list[int]) -> dict[str, float | int]:
    if len(predictions) != len(labels):
        raise ValueError("prediction and label counts differ")
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(predictions, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": (tp + tn) / len(labels) if labels else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": sum(predictions) / len(predictions) if predictions else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate POPE predictions.")
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--result-file", required=True)
    parser.add_argument("--metrics-file", required=True)
    args = parser.parse_args()

    questions = {
        row["question_id"]: row
        for row in (
            json.loads(line)
            for line in Path(args.question_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    answers = [
        json.loads(line)
        for line in Path(args.result_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    predictions = [binary_answer(row["text"]) for row in answers]
    labels = [1 if questions[row["question_id"]]["label"] == "yes" else 0 for row in answers]
    metrics = evaluate(predictions, labels)
    metrics_path = Path(args.metrics_file)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
