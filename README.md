# PVE-CAL

PVE-CAL is a training-free visual-key attention calibration method for
LLaVA-1.5. It runs one cached probe token, estimates a Visual Support
distribution over image tokens, and adds a bounded zero-centered bias only to
visual-key attention logits before softmax. It does not remove image tokens,
change text-key logits, or update model weights.

This release supports **LLaVA-1.5 only**. It is intentionally limited to the
code required to run the released method and its POPE, CHAIR, and MME
evaluations.

## Environment and installation

The verified runtime is Python 3.10, PyTorch 2.1.2 with CUDA 12.1,
Transformers 4.39.2, and Tokenizers 0.15.2. The repository includes the
LLaVA inference package required by PVE-CAL. Install the runtime dependencies
and this package:

```bash
pip install -r requirements-llava15.txt
pip install -e . --no-deps
```

Pass a local LLaVA-1.5 model directory to every runner. The loader forces
offline Transformers and hub behavior, so inference does not require runtime
network access. The default attention backend is `sdpa`; use
`flash_attention_2` only when that backend is installed and working in the
local environment.

## Data

PVE-CAL does not redistribute model weights or evaluation data. Obtain the
original resources from their project pages, subject to their respective
terms:

| Evaluation | Official resource | Required local input |
| --- | --- | --- |
| POPE | [POPE repository](https://github.com/RUCAIBox/POPE) | A POPE JSONL question file and COCO `val2014` images. |
| CHAIR | [CHAIR paper](https://aclanthology.org/D18-1437/) and [COCO download page](https://cocodataset.org/#download) | COCO `val2014` images and an annotation directory containing `captions_val2014.json`. The external CHAIR evaluator may require further COCO annotations. |
| MME | [MME benchmark](https://mme-benchmark.github.io/home_page.html) | The benchmark directory obtained from the official release. |

The POPE runner reads `image`, `text`, and `question_id` from each question
row. The CHAIR runner writes JSONL records with `image_id` and `caption`.
Keep datasets outside this repository; the examples below accept their paths
directly.

## Run

Run POPE with the published LLaVA-1.5 setting (`support-layers=16-24`,
`tau=0.5`, `beta=6`):

```bash
python scripts/run_pope.py \
  --model-path /path/to/llava-v1.5-7b \
  --image-folder /path/to/coco/val2014 \
  --question-file /path/to/llava_pope_random_test.jsonl \
  --answers-file outputs/pope_random/answers.jsonl \
  --method pve_cal \
  --support-layers 16-24 \
  --tau 0.5 \
  --beta 6 \
  --attn-implementation sdpa

python scripts/eval_pope.py \
  --question-file /path/to/llava_pope_random_test.jsonl \
  --result-file outputs/pope_random/answers.jsonl \
  --metrics-file outputs/pope_random/metrics.json
```

Set `--method baseline` in the same command to run unmodified LLaVA-1.5.
`scripts/run_chair.py` generates CHAIR captions; evaluate them with
`scripts/eval_chair.py`, supplying the bundled evaluator directory through
`--chair-module-dir .`. `scripts/run_mme.py` runs inference and writes
MME scores to `mme_scores.json`. All runners expose their full arguments with
`--help`.

## Reported LLaVA-1.5 results

The release configuration agrees with the manuscript's LLaVA-1.5 rows.
POPE uses `beta=6`; CHAIR uses `beta=2.5` on its 500-image subset.

| Benchmark | Baseline | PVE-CAL |
| --- | --- | --- |
| POPE random, accuracy / F1 | 89.60 / 89.71 | 90.13 / 90.12 |
| POPE popular, accuracy / F1 | 86.23 / 86.83 | 87.57 / 87.86 |
| POPE adversarial, accuracy / F1 | 79.80 / 81.79 | 80.63 / 82.28 |
| CHAIR, CHAIRs / CHAIRi | 55.60 / 14.43 | 38.60 / 11.88 |
| MME perception subset | 653.33 | 671.66 |

## Verify the installation

```bash
python scripts/run_pope.py --help
python scripts/run_chair.py --help
python scripts/run_mme.py --help
```

Before public publication, select and add an explicit project license. No
license has been chosen for this source tree.
