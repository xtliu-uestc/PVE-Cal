#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pve_cal import PVECalConfig, PVECalGenerator, load_llava, parse_layer_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate captions for CHAIR.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--annotation-folder", required=True)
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
    parser.add_argument("--sample-num", type=int, default=500)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--conv-mode", default="llava_v1")
    parser.add_argument("--prompt", default="Please describe this image in detail.")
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

    annotation_path = Path(args.annotation_folder) / "captions_val2014.json"
    rows = json.loads(annotation_path.read_text(encoding="utf-8"))["images"]
    if args.sample_num and args.sample_num < len(rows):
        rows = random.Random(args.sample_seed).sample(rows, args.sample_num)

    answers_path = Path(args.answers_file)
    metadata_path = Path(args.metadata_file or answers_path.with_name("metadata.jsonl"))
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with answers_path.open("w", encoding="utf-8") as answers, metadata_path.open(
        "w", encoding="utf-8"
    ) as metadata:
        for row in tqdm(rows, desc=f"chair-{args.method}"):
            image = Image.open(Path(args.image_folder) / row["file_name"]).convert("RGB")
            text, trace = generator.generate(
                image,
                args.prompt,
                method=args.method,
                conversation_mode=args.conv_mode,
                max_new_tokens=args.max_new_tokens,
            )
            answers.write(
                json.dumps(
                    {"image_id": int(row["id"]), "caption": text},
                    ensure_ascii=False,
                )
                + "\n"
            )
            trace.update(
                {
                    "task": "chair",
                    "image_id": int(row["id"]),
                    "file_name": row["file_name"],
                }
            )
            metadata.write(json.dumps(trace, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
