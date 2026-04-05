# Pythia LoRA Optimizer Comparison

Research repo for LoRA fine-tuning experiments on Pythia language models, currently focused on AdamW versus Sharpness-Aware Minimization (SAM).

The code assumes local model snapshots and pre-tokenized Arrow datasets. Large run artifacts are not committed; the main results are summarized here.

## Current Results

| Run | Model | Optimizer | Steps | Val loss | Val ppl | Gen gap | Hessian trace | Top Hessian eig | Runtime (min) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p70M_3` | Pythia-70M | AdamW | 1500 | 3.6226 | 37.4341 | -0.0045 | 1223.68 | -12.83 | 62.76 |
| `p410M_1_adamw` | Pythia-410M | AdamW | 1200 | 2.8523 | 17.3277 | 0.0216 | 522.44 | -2.04 | 152.31 |
| `p410M_1_sam` | Pythia-410M | SAM | 1200 | 2.8539 | 17.3553 | 0.0218 | 379.88 | 57.19 | 266.70 |

- On the current 410M comparison, AdamW achieved slightly better validation loss than SAM: `2.8523` vs `2.8539`.
- SAM reduced the final approximate Hessian trace by about `27.3%` relative to AdamW: `379.88` vs `522.44`.
- That flatter solution did not produce a validation win in this configuration.
- SAM was about `75.1%` slower in wall-clock time than AdamW on the 410M run.
- In the 410M SAM run, later-layer representation metrics around layers `20-21` showed very strong correlation with Hessian trace, with `abs(pearson) ~ 0.976`.

## Files

- `pythia_lora_sharpness.py`: reusable experiment code, including the SAM optimizer wrapper, metric computation, plotting, and adapter export
- `pythia_experiment_settings.py`: loads machine-specific paths and Hugging Face environment settings from `.env`
- `pythia_lora_sharpness.ipynb`: main notebook for running the optimizer comparison experiments
- `load_dataset.ipynb`: local dataset preparation workbench
- `.env.example`: example configuration for local paths
- `requirements.txt`: Python dependencies for the notebook workflow

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env`.
4. Edit `.env` so the paths point to your local environment.
5. Make sure the following resources exist on disk:

- a local Pythia 70M checkpoint
- a local Pythia 410M checkpoint
- a tokenized training dataset stored as an Arrow file
- a tokenized validation dataset stored as an Arrow file

6. Open `pythia_lora_sharpness.ipynb` and run the notebook.

## Expected `.env` Keys

- `HF_HOME`
- `MODEL_70M_PATH`
- `MODEL_410M_PATH`
- `TOKENIZED_TRAIN_ARROW`
- `TOKENIZED_VALID_ARROW`
- `HF_HUB_DISABLE_SYMLINKS_WARNING`
- `HF_HUB_OFFLINE`
- `TRANSFORMERS_OFFLINE`

## Outputs

Each run writes to `serious_runs/<run_name>/`:

- `history.csv`: checkpoint-by-checkpoint metrics across training
- `correlations.csv`: correlations between curvature statistics and representation metrics
- `last_row.json`: latest evaluation summary
- `final_adapter/`: exported LoRA adapter and tokenizer artifacts

These artifacts are excluded from Git; the key numbers are summarized above instead.

- `.env` is excluded from Git because it contains machine-specific configuration.
- `serious_runs/`, cached datasets, Arrow files, and model artifacts are excluded from Git.
- If you want to share trained adapters or large outputs, use GitHub Releases, Hugging Face Hub, or external storage instead of committing them into the repository.
