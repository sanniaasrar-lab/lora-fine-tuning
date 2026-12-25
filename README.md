# LoRA Fine-Tuning — From-Scratch Demo + Production PEFT Pipeline

Parameter-efficient fine-tuning of a model by training only small low-rank
adapter matrices while the base weights stay frozen. This repo has two parts:

1. **Offline NumPy demo** (`demo.py`) — LoRA implemented from scratch
   (adapter matrices A/B, scaling `alpha/r`, frozen base, Adam training,
   adapter merging), trained on a built-in support-ticket intent dataset.
   Runs in seconds, no GPU, no API key, no downloads.
2. **Production pipeline** (`finetune_llm.py`) — the real Hugging Face
   PEFT/TRL LoRA fine-tuning script for a small open LLM
   (Qwen2.5-0.5B-Instruct by default), ready to run on a GPU.

## What is LoRA and why?

Full fine-tuning updates every weight of a model — for an LLM that is
billions of parameters, needing large GPU memory and a full model copy per
task. LoRA (Hu et al., 2021) freezes the pretrained weight matrix `W0` and
learns a low-rank update instead:

```
delta_W = (alpha / r) * A @ B
A: (in_features x r)    B: (r x out_features)    r << min(in, out)
```

- Trainable parameters drop from `in * out` to `r * (in + out)`.
- `B` starts at zero, so the adapted model initially equals the base model.
- Adapters are tiny (MBs), so one base model can serve many tasks by
  swapping adapters.
- At inference the adapter can be **merged**: `W = W0 + (alpha/r)AB`,
  giving zero extra latency.

## Demo architecture

```
bag-of-words (145) -> frozen base projection W0 (145x64) + LoRA adapter
                   -> tanh -> frozen classification head (64x4) -> intent
```

Only adapter matrices `A (145x4)` and `B (4x64)` are trained
(rank `r=4`, `alpha=8`, scaling `alpha/r = 2`). The dataset is 480
generated support tickets across 4 intents (billing, technical, account,
shipping) with 8% label noise so results are realistic, split 360 train /
120 test. This is a toy simulation of adapting one large matrix inside a
pretrained model — the math, freezing, and merging are the real LoRA
mechanics; the base weights here are randomly initialized rather than
pretrained.

## Measured demo results (real run, `python demo.py`)

| Metric | Value |
|---|---|
| Trainable adapter parameters | 836 |
| Parameters full fine-tuning would train | 9,604 |
| Adapter share of full fine-tuning | 8.7% |
| Base model test accuracy (no adapter) | 0.200 |
| LoRA-adapted train accuracy | 0.953 |
| **LoRA-adapted test accuracy** | **0.925** |
| Train loss (epoch 1 → 80) | 1.767 → 0.135 |

Training only 836 adapter parameters (base and head verified frozen by an
assertion and a unit test) lifts test accuracy from 0.200 to 0.925.
In a real LLM the saving is far larger: adapting the attention projections
of a 0.5B model with `r=16` trains well under 1% of parameters.

## Run the demo

```bash
pip install -r requirements.txt   # numpy only
python demo.py
python -m unittest discover -s tests -v
```

## Run the real PEFT pipeline (GPU)

```bash
pip install torch transformers peft trl datasets accelerate
python finetune_llm.py --data data/instructions.jsonl --epochs 3
# options: --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --r 16 --alpha 32
#          --dropout 0.05 --target-modules q_proj k_proj v_proj o_proj --lr 2e-4
```

Input is JSONL with `{"instruction": ..., "response": ...}` rows (a small
sample is in `data/instructions.jsonl`). The script loads the base model,
wraps it with `LoraConfig`, prints trainable parameters, trains with TRL's
`SFTTrainer`, and saves only the adapter to `lora-adapter/`. It is
syntax-checked (`py_compile`) but was not executed here — it needs a GPU
and model download.

## Project structure

```
lora-fine-tuning/
├── demo.py               # offline end-to-end LoRA training demo
├── finetune_llm.py       # production PEFT/TRL pipeline for a small LLM
├── src/
│   ├── lora.py           # LoRALinear, LoRAClassifier, Adam adapter training
│   └── data.py           # built-in ticket dataset + bag-of-words features
├── data/instructions.jsonl
├── tests/test_lora.py    # shapes, zero-init, param formula, frozen base, merge
├── lora_fine_tuning.ipynb  # Colab notebook (NumPy cells + optional GPU PEFT)
└── requirements.txt
```

## Tests

5 unit tests, all passing: adapter shapes/scaling, zero-init delta equals
base model, parameter-count formula `r*(in+out)`, base weights and head
unchanged after training while accuracy improves, and merged-weight
equivalence.

## Future work

- QLoRA (4-bit quantized base + LoRA) for larger models on small GPUs
- Adapting MLP projections (`gate/up/down_proj`) and rank/alpha sweeps
- Evaluating the fine-tuned LLM on a held-out instruction set
- Serving multiple adapters on one base model (adapter hot-swapping)

## Author

Sannia Satti — Generative AI Engineer
GitHub: https://github.com/sanniaasrar-lab
