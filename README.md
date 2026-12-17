
# PVE-Cal

**Probe Before You Generate: Pre-Generation Visual Evidence Calibration for Object Hallucination Mitigation in LVLMs**

Accepted at AAAI 2027.

PVE-Cal is a training-free framework for mitigating object hallucination
in large vision-language models through pre-generation visual evidence
calibration.

It performs a disposable one-step probe, aggregates visual evidence
across selected source layers, and converts the resulting visual
support distribution into a bounded, zero-centered signed attention
bias. After discarding the provisional token and probe state, PVE-Cal
restarts generation from the original multimodal input and applies the
fixed bias to visual-key attention logits before softmax, beginning
with the first response-token prediction and continuing throughout
subsequent decoding.

PVE-Cal does not remove image tokens, directly modify text-key attention
logits, or update model weights.

This release focuses on **LLaVA-1.5-7B** and is intentionally limited
to the code required to run PVE-Cal and its POPE, CHAIR, and MME
evaluations on this backbone.

## Environment and installation

The verified runtime is Python 3.10, PyTorch 2.1.2 with CUDA 12.1,
Transformers 4.39.2, and Tokenizers 0.15.2. The experiments reported
in the paper were conducted on NVIDIA GeForce RTX 4090D GPUs.

The repository includes the LLaVA inference package required by
PVE-Cal. Install the runtime dependencies and this package:

```bash
pip install -r requirements-llava15.txt
pip install -e . --no-deps
```

Pass a local LLaVA-1.5 model directory to every runner. The loader
forces offline Transformers and hub behavior, so inference does not
require runtime network access. The default attention backend is
`sdpa`; use `flash_attention_2` only when that backend is installed
and working in the local environment.

## Data

PVE-Cal does not redistribute model weights or evaluation data.
Obtain the original resources from their project pages, subject
to their respective terms:

| Evaluation | Official resource | Required local input |
| --- | --- | --- |
| POPE | [POPE repository](https://github.com/RUCAIBox/POPE) | A POPE JSONL question file and COCO `val2014` images. |
| CHAIR | [CHAIR paper](https://aclanthology.org/D18-1437/) and [COCO download page](https://cocodataset.org/#download) | COCO `val2014` images and an annotation directory containing `captions_val2014.json`. The external CHAIR evaluator may require further COCO annotations. |
| MME | [MME benchmark](https://mme-benchmark.github.io/home_page.html) | The benchmark directory obtained from the official release. |

The POPE runner reads `image`, `text`, and `question_id` from each
question row. The CHAIR runner writes JSONL records with `image_id`
and `caption`.

Keep datasets outside this repository; the examples below accept
their paths directly.

POPE evaluates 3,000 questions in each of the Random, Popular, and
Adversarial subsets. CHAIR evaluates free-form captions on 500
MS COCO images. MME focuses on four object-grounding subsets:
Existence, Count, Position, and Color.

## Run

Run POPE with the LLaVA-1.5-7B configuration reported in the paper
(`support-layers=16-24`, `tau=0.5`, `beta=6`):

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

Set `--method baseline` in the same command to run unmodified
LLaVA-1.5. Use separate output paths for baseline and PVE-Cal
predictions to avoid overwriting results.

For the Popular and Adversarial settings, replace the question
file and output paths with the corresponding subset-specific paths.

`scripts/run_chair.py` generates CHAIR captions; evaluate them with
`scripts/eval_chair.py`, supplying the bundled evaluator directory
through `--chair-module-dir .`.

`scripts/run_mme.py` runs inference and writes MME scores to
`mme_scores.json`.

For CHAIR and MME, use the benchmark-specific configurations
listed below.

All runners expose their full arguments with `--help`.

## Evaluation configurations

The following configurations correspond to the LLaVA-1.5-7B
experiments reported in the paper and its supplementary material.

| Benchmark | Source layers | Application layers | Tau | Beta | Max new tokens |
| --- | --- | --- | ---: | ---: | ---: |
| POPE | 16-24 | All | 0.5 | 6 | Short-form |
| CHAIR | 16-24 | All | 0.5 | 5 | 512 |
| MME | 16-24 | All | 0.5 | 5 | 10 |

Source layers determine where visual evidence is estimated, whereas
application layers determine where the fixed attention bias is
injected. All denotes all 32 language-decoder layers of
LLaVA-1.5-7B.

Decoder layers are indexed from 1 to 32 in the paper.

Tau controls the temperature of the visual evidence distribution,
while Beta controls the strength of attention calibration.

The instance-specific bias is constructed once before formal
generation and remains fixed across attention heads, application
layers, and subsequent decoding steps. All model parameters remain
frozen during evidence probing and calibrated generation.

For each benchmark, greedy decoding and PVE-Cal use identical
model checkpoints, images, prompts, evaluation samples, stopping
criteria, and maximum output lengths.

## Reported LLaVA-1.5 results

The following results are reported in the paper and its
supplementary material.

| Benchmark | Greedy | PVE-Cal |
| --- | ---: | ---: |
| POPE Random, Accuracy / F1 (%) | 89.60 / 89.71 | 90.13 / 90.12 |
| POPE Popular, Accuracy / F1 (%) | 86.23 / 86.83 | 87.57 / 87.86 |
| POPE Adversarial, Accuracy / F1 (%) | 79.80 / 81.79 | 80.63 / 82.28 |
| POPE Average, Accuracy / F1 (%) | 85.21 / 86.11 | 86.11 / 86.75 |
| CHAIR, CHAIRs / CHAIRi (%) | 55.60 / 14.43 | 38.60 / 11.88 |
| MME object-grounding total | 640.0 | 671.7 |

Higher POPE and MME scores are better, whereas lower CHAIR scores
indicate fewer object hallucinations.

POPE Average denotes the arithmetic mean across the Random,
Popular, and Adversarial settings.

CHAIRs measures the proportion of generated captions containing
at least one hallucinated object, while CHAIRi measures the
proportion of hallucinated object mentions among all generated
object mentions.

The MME total is the sum of the Existence, Count, Position, and
Color subset scores, rather than the full MME perception score.

## Verify the installation

```bash
python scripts/run_pope.py --help
python scripts/run_chair.py --help
python scripts/run_mme.py --help
```

## License

Before public publication, select and add an explicit project
license. No license has been chosen for this source tree.
