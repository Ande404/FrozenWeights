# FrozenWeights

Parameter-efficient fine-tuning (PEFT) for **zero-shot cross-lingual NER**: we train XLM-R on English
(CoNLL-2003), evaluate it on Swahili (MasakhaNER 2.0), and compare full fine-tuning, head-only training,
LoRA, QLoRA and bottleneck adapters on both F1 and cost.

Andrew Luwaga · Brindha Sivakumar. UM-Dearborn Natural Language Processing course project, Fall 2026.
Repository: <https://github.com/Ande404/FrozenWeights>

## Research questions

1. **Performance:** in English→Swahili zero-shot transfer, how close does each PEFT method get to full fine-tuning?
2. **Cost:** trainable parameters, peak GPU memory, training time and checkpoint size; which method gives the best F1 per unit of cost?
3. **Target data:** does the ranking change with 100 or 1,000 labelled Swahili sentences mixed into training?

## Results

Swahili test F1 (entity-level, strict), mean ± standard deviation over 3 seeds, all runs on one A100:

| Method | Zero-shot | +100 Swahili | +1,000 Swahili | Saved per task |
|---|---:|---:|---:|---:|
| Full fine-tuning | 84.50 ± 0.69 | **88.06 ± 0.52** | **92.06 ± 0.15** | 1,058 MB |
| LoRA | **85.09 ± 0.30** | 86.93 ± 0.03 | 90.71 ± 0.17 | 10.2 MB |
| QLoRA | 84.39 ± 0.48 | 86.14 ± 0.92 | 90.41 ± 0.30 | 10.2 MB |
| Adapters | 82.79 ± 0.66 | 85.00 ± 0.19 | 89.58 ± 0.31 | 6.9 MB |
| Head only | 65.44 ± 0.67 | 69.60 ± 0.83 | 75.32 ± 0.89 | 21 KB |

With no Swahili labels, LoRA and QLoRA tie full fine-tuning. With Swahili data, full fine-tuning is
significantly better than every PEFT method. The final report and slides are submitted separately; every number
in them can be rebuilt from the files in `results/checkpoint3/` (see [Where the report's numbers come from](#where-the-reports-numbers-come-from)).

## Repository layout

```
configs/                 one YAML per method: hyperparameters and the chosen learning rate
data/
  Data_Access_Instructions.txt   dataset sources, licences and preprocessing
  raw/                   downloaded CoNLL files                     (git-ignored, created by download_data.py)
  processed/{en,sw}/     train/dev/test.jsonl in the shared labels  (git-ignored, created by download_data.py)
  splits/                fixed Swahili few-shot sample indices      (committed)
docs/checkpoints/        Checkpoint 1 and 3 memos
notebooks/
  01_baselines.ipynb                 Checkpoint 1: one method, one seed, run cell by cell (T4)
  02_checkpoint2_experiments.ipynb   Checkpoint 2: learning-rate search + 3 seeds, zero-shot, 3 methods (T4)
  03_checkpoint3_experiments.ipynb   final experiments: 5 methods x 3 settings x 3 seeds (A100)
results/
  checkpoint1/           dataset statistics; Checkpoint 1 single-seed runs (T4)
  checkpoint3/           final runs: per-run JSON, Swahili predictions, progress.log, summary tables
    analysis/            significance tests, error analysis tables and figures
scripts/
  download_data.py       fetch and convert both datasets
  make_fewshot_splits.py write data/splits/*.json
  dataset_stats.py       dataset statistics table
  run_experiments.py     experiment runner: smoke / tune / final / table / all (resumable)
  analyze_results.py     significance tests, error analysis and figures from a results folder
  make_submission.py     build the course submission ZIP
src/frozenweights/
  data.py                CoNLL reader, label mapping, few-shot loading, sub-word alignment
  models.py              build_model(method): shared XLM-R + token-classification head
  metrics.py             seqeval entity-level P/R/F1 (strict, IOB2), per-type scores, paired bootstrap
  cost.py                parameter counts, peak memory, timer, checkpoint size
tests/                   unit tests (pytest tests/)
outputs/                 model checkpoints                          (git-ignored)
```

## Reproducing the final results

Run the steps in this order. Steps 1–3 and 5 work on any machine; step 4 needs a CUDA GPU.

**1. Environment.** Python 3.11 locally, or a Colab GPU runtime.

```bash
python3.11 -m venv .venv && source .venv/bin/activate      # local only; skip on Colab
pip install -r requirements.txt
```

`requirements.txt` pins the libraries that decide the results: `transformers` 4.57.6, `peft` 0.21.2,
`adapters` 1.3.0 and `seqeval` 1.2.2. The final runs used Colab's preinstalled PyTorch 2.14.1 with CUDA 13.0;
every run file records its `torch` and `transformers` versions under `versions`. QLoRA needs `bitsandbytes`, which
only installs on Linux with CUDA.

**2. Data.** Downloads about 6 MB and writes `data/raw/` and `data/processed/`. See
`data/Data_Access_Instructions.txt` for sources and licences.

```bash
python scripts/download_data.py
python scripts/make_fewshot_splits.py    # optional: rewrites the committed data/splits/ files identically
python scripts/dataset_stats.py          # optional: results/checkpoint1/dataset_stats.{json,md}
```

**3. Tests.**

```bash
python -m pytest tests/ -q
```

Without a CUDA GPU, 13 tests pass and the QLoRA test is skipped.

**4. Experiments (GPU).** On Colab, open `notebooks/03_checkpoint3_experiments.ipynb`, choose an A100 runtime,
and run cells 1 and 2. Cell 1 mounts Google Drive, clones this repository and installs the requirements. Cell 2
runs the command below, writing results to `MyDrive/FrozenWeights/` so a disconnect loses nothing. Cell 5 zips the
results for download; unzip them into `results/checkpoint3/`. Without the notebook, run from the repo root:

```bash
python scripts/run_experiments.py --phase all --results-dir results/checkpoint3
```

`--phase all` does four things:
1. a smoke test of QLoRA and adapters on 500 English sentences;
2. a learning-rate search for QLoRA and adapters on English dev (seed 1, grid 1e-4, 5e-4, 1e-3);
3. the 45 final runs: 5 methods × 3 settings (zero-shot, +100, +1,000 Swahili sentences) × seeds 1, 2, 3;
4. the summary tables `summary_all_settings.csv` and `summary_zero_shot.csv`.

Full fine-tuning, head-only and LoRA keep the learning rates chosen at Checkpoint 2. The whole pipeline took
about 3 hours on an A100 (`results/checkpoint3/progress.log`). It skips runs whose result file already exists,
so after a disconnect you re-run the same command. The runner refuses to train without a CUDA GPU, because the
cost numbers would be meaningless.

**5. Analysis.** Needs only the result files (and `data/processed/en/train.jsonl` for the name-recall table):

```bash
python scripts/analyze_results.py --results-dir results/checkpoint3
```

This writes every table and figure listed below to `results/checkpoint3/analysis/`. It is deterministic: re-running
it reproduces the committed files exactly.

### Hardware

All reported runs used one NVIDIA A100 on Colab Pro, so time and memory are comparable across methods.
Checkpoints 1 and 2 used a T4; those numbers are kept separate and are not mixed with the final results.
Peak training memory was at most 5.6 GB (full fine-tuning), so the final runs also fit on smaller GPUs,
but their training times would differ.

### Model checkpoints

Trained weights are not included (a single fully fine-tuned model is about 1 GB). Every reported number is
computed from the result files, which are included. The runner saves each run's trainable weights to
`outputs/<run>/trainable.safetensors`. It deletes full fine-tuning weights (about 1 GB each) and tuning-run
weights after evaluation, so re-running step 4 is the way to regenerate a model. The pretrained
`xlm-roberta-base` is downloaded from the Hugging Face Hub on first use.

### What each run writes

- `<run>.json`: configuration, learning rate, setting, the best English-dev epoch, metrics on English dev,
  English test and Swahili test (overall and per type), cost (trainable/total parameters, peak GPU memory,
  weight footprint, training time, saved-weights size, GPU name) and library versions.
- `<run>_sw_test_predictions.jsonl`: Swahili test words with gold and predicted tags, one sentence per line.

Run names are `<method>_seed<N>` (zero-shot), `<method>_<setting>_seed<N>` (`fs100`, `fs1000`) and
`tune_<method>_lr<LR>_seed1`. The results folder also holds `progress.log` and `chosen_lrs.json`.

### Where the report's numbers come from

| Report | File (under `results/`) |
|---|---|
| Table 1: dataset statistics | `checkpoint1/dataset_stats.md` |
| Table 2: learning-rate search | `checkpoint3/chosen_lrs.json` and `checkpoint3/tune_*.json` (QLoRA, adapters); full fine-tuning, head only and LoRA were tuned at Checkpoint 2 on a T4 |
| Table 3: Swahili F1 by method and setting | `checkpoint3/summary_all_settings.csv` |
| Table 4: paired bootstrap | `checkpoint3/analysis/bootstrap.csv` |
| Table 5 and Section 6.4: cost, QLoRA ablation | `checkpoint3/summary_all_settings.csv` (trainable params, peak GB, weights GB, minutes, checkpoint MB) |
| Table 6: error kinds | `checkpoint3/analysis/error_kinds.csv` |
| Table 7: wrong ORG predictions | `checkpoint3/analysis/org_false_positives.csv`, `spurious_org_strings.csv` |
| Table 8: example errors | `checkpoint3/*_seed1_sw_test_predictions.jsonl` (examples chosen by hand) |
| Table 9: person-name recall | `checkpoint3/analysis/name_recall.csv` |
| Table A1: per-type scores | `checkpoint3/analysis/per_type.csv` |
| Figure 2: F1 vs Swahili data | `checkpoint3/analysis/fig_f1_vs_swahili_data.png` |
| Figure 3: F1 vs cost | `checkpoint3/analysis/fig_f1_vs_cost.png` |

## Methods

Every method starts from the same pretrained **XLM-R base** encoder (about 277M parameters) with the same linear
token-classification head, which maps each word's vector to one of 7 tags (O, B/I-PER, B/I-ORG, B/I-LOC).
The methods differ only in **which weights training may update**, and that difference is what we measure.

| `method` | What is trained | Trainable params | Saved per task | Learning rate | Role in the study |
|---|---|---:|---:|---:|---|
| `full_ft` | All XLM-R weights + head | 277.5M (100%) | 1,058 MB | 5e-5 | **Upper baseline.** Usually the most accurate, but every language needs its own full model copy. |
| `head_only` | Only the head; XLM-R frozen | 5,383 (0.002%) | 21 KB | 1e-2 | **Lower baseline.** Shows how much NER information the frozen pretrained vectors already carry. |
| `lora` | Low-rank updates (r=16, alpha=32) on the attention and feed-forward projections, + head | 2.66M (0.95%) | 10.2 MB | 5e-4 | **Main PEFT method.** Does training about 1% of the parameters get close to `full_ft`? |
| `qlora` | The same LoRA on an encoder whose linear layers are stored in 4-bit NF4; head in full precision | 2.66M (0.95%) | 10.2 MB | 5e-4 | Does 4-bit storage save memory without hurting F1? CUDA only. Embeddings (about 190M of the 278M weights) are not linear layers and stay unquantized. |
| `adapters` | Two bottleneck adapters per layer (768→48→768, Houlsby layout, AdapterHub `DoubleSeqBnConfig`), + head | 1.79M (0.64%) | 6.9 MB | 1e-3 | The classic PEFT alternative to LoRA (Houlsby et al., 2019). |

LoRA in one line: for a frozen weight matrix *W* it learns two thin matrices *B* (d × r) and *A* (r × d), so the
layer computes with *W + B·A*. Only *A* and *B* (and the head) are trained and saved; *W* never changes.

Prompt tuning was planned in the proposal as an optional sixth method. It was dropped because it is known to be
weak on base-size models and token-level tasks, and the compute went to three seeds of the other five methods.

Each method's hyperparameters are in `configs/<method>.yaml`. All methods share 3 epochs, batch size 32,
warmup ratio 0.1, weight decay 0.01 (0 for head only), maximum length 256 sub-words and fp16 on the GPU; only the learning rate
(chosen on English dev) and the method-specific settings differ. Each config lists its search grid.

## Protocol

- Model selection (learning rate and epoch) uses **English dev** only. No Swahili labels are used beyond the
  stated few-shot budget.
- Settings: `zs` = English train only; `fs100` / `fs1000` = English train plus the fixed sample of 100 or 1,000
  Swahili training sentences whose seed equals the training seed (`data/splits/`). The 100 are a subset of the 1,000.
- Each run scores the Swahili test set once. The primary metric is entity-level micro F1 (seqeval, strict mode,
  IOB2): an entity counts only if both its span and its type are exact. Precision, recall and per-type F1 are
  reported alongside it.
- Three seeds per configuration, reported as mean ± sample standard deviation. Key comparisons use a paired
  bootstrap over test sentences (1,000 resamples, seeds pooled).
- Cost per run: trainable parameters, peak GPU memory, wall-clock training time and the size of the saved
  trainable weights.

## Data

| | Source | Train | Dev | Test | Licence |
|---|---|---:|---:|---:|---|
| English | CoNLL-2003 | 14,041 | 3,250 | 3,453 | Reuters text: research use only |
| Swahili | MasakhaNER 2.0 `swa` | 6,593 | 942 | 1,883 | CC BY-NC 4.0 |

The Hugging Face repositories for both datasets (`eriktks/conll2003`, `masakhane/masakhaner2`) are loading
scripts, which recent `datasets` releases no longer run. `download_data.py` downloads the same raw files those
scripts use and checks the sentence counts. The datasets are not redistributed here.

**Shared label space.** CoNLL-2003 has PER/ORG/LOC/MISC and MasakhaNER has PER/ORG/LOC/DATE. We train and evaluate
on **PER, ORG, LOC** and map MISC and DATE to `O`. Each processed row keeps the original tags as `orig_tags`.

## Submission package

`scripts/make_submission.py` builds the course ZIP: the report, slides and presentation video under the required
file names, `Code_Repository/` (a clean copy of the last commit, without virtual environments, data or
checkpoints) and `Data/Data_Access_Instructions.txt`.

```bash
python scripts/make_submission.py --date 12_09_2026 --video path/to/recording.mp4
```
