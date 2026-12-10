#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_mme import MMEMetricsCalculator, run_mme_inference
from pve_cal import PVECalConfig, PVECalGenerator, load_llava, parse_layer_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaVA-1.5 on MME.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--mme-data-dir", required=True)
    parser.add_argument("--results-dir", required=True)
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
    parser.add_argument("--max-new-tokens", type=int, default=10)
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
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = results_dir / "metadata.jsonl"

    with metadata_path.open("w", encoding="utf-8") as metadata:
        def inference(image_path: str, question: str) -> str:
            image = Image.open(image_path).convert("RGB")
            answer, trace = generator.generate(
                image,
                question,
                method=args.method,
                conversation_mode=args.conv_mode,
                max_new_tokens=args.max_new_tokens,
            )
            trace.update(
                {"task": "mme", "image": image_path, "question": question}
            )
            metadata.write(json.dumps(trace, ensure_ascii=False) + "\n")
            metadata.flush()
            return answer.replace("\n", " ").strip()

        run_mme_inference(inference, args.mme_data_dir, str(results_dir))

    metrics = MMEMetricsCalculator().process_result(str(results_dir))
    (results_dir / "mme_scores.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
