#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pve_cal import PVECalConfig, PVECalGenerator, load_llava, parse_layer_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaVA-1.5 on POPE.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--answers-file", required=True)
    parser.add_argument("--metadata-file", default=None)
    parser.add_argument("--method", choices=["baseline", "pve_cal"], default="pve_cal")
    parser.add_argument(
        "--attn-implementation",
        choices=["sdpa", "eager", "flash_attention_2"],
        default="sdpa",
    )
    parser.add_argument("--support-layers", default="16-24")
    parser.add_argument("--apply-layers", default="all")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=2.5)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--conv-mode", default="llava_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_layers = None if args.apply_layers == "all" else parse_layer_spec(args.apply_layers)
    config = PVECalConfig(
        support_layers=parse_layer_spec(args.support_layers),
        apply_layers=apply_layers,
        tau=args.tau,
        beta=args.beta,
    )
    components = load_llava(
        args.model_path,
        model_base=args.model_base,
        attn_implementation=args.attn_implementation,
    )
    generator = PVECalGenerator(components, config)

    rows = [
        json.loads(line)
        for line in Path(args.question_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    answers_path = Path(args.answers_file)
    metadata_path = Path(args.metadata_file or answers_path.with_name("metadata.jsonl"))
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with answers_path.open("w", encoding="utf-8") as answers, metadata_path.open(
        "w", encoding="utf-8"
    ) as metadata:
        for row in tqdm(rows, desc=f"pope-{args.method}"):
            image = Image.open(Path(args.image_folder) / row["image"]).convert("RGB")
            text, trace = generator.generate(
                image,
                row["text"],
                method=args.method,
                conversation_mode=args.conv_mode,
                max_new_tokens=args.max_new_tokens,
            )
            answer = {
                "question_id": row["question_id"],
                "prompt": row["text"],
                "text": text,
                "answer_id": uuid.uuid4().hex,
                "model_id": components.model_name,
            }
            trace.update(
                {
                    "task": "pope",
                    "question_id": row["question_id"],
                    "image": row["image"],
                    "category": row.get("category"),
                }
            )
            answers.write(json.dumps(answer, ensure_ascii=False) + "\n")
            metadata.write(json.dumps(trace, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
