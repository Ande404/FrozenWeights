# Reproducing the study

There are two levels of reproduction:

- **Analysis only (CPU, about 10 seconds).** Every reported number is computed from the per-run result
  files committed in `results/main_study/`. Re-running the analysis rebuilds all tables and figures, and the
  output is byte-identical to the committed files.
- **Full re-run (GPU, about 3 hours on an A100).** Re-trains all 45 models plus the learning-rate search
  and writes a new set of result files.

> **Folder names in the report.** Appendix B of the [report](FrozenWeights_Report.pdf) uses the names from before
> the repository was reorganised: `results/checkpoint3/` is now `results/main_study/`, `results/checkpoint1/` is
> now `results/pilot_t4/` and `results/dataset/`, and `notebooks/03_checkpoint3_experiments.ipynb` is now
> `notebooks/02_run_full_study.ipynb`. The commands below use the current names.

## 1. Environment

```bash
git clone https://github.com/Ande404/FrozenWeights.git && cd FrozenWeights
python3.11 -m venv .venv && source .venv/bin/activate      # skip on Colab
pip install -r requirements.txt
```

`requirements.txt` pins the libraries that determine the results: `transformers` 4.57.6, `peft` 0.21.2,
`adapters` 1.3.0 and `seqeval` 1.2.2. The reported runs used Colab's preinstalled PyTorch 2.14.1 with
CUDA 13.0. Every run file records its `torch` and `transformers` versions under `versions`. QLoRA needs
`bitsandbytes`, which installs only on Linux with CUDA.

## 2. Data

```bash
python scripts/download_data.py          # about 6 MB: data/raw/ and data/processed/
python scripts/make_fewshot_splits.py    # optional: regenerates the committed data/splits/ identically
python scripts/dataset_stats.py          # optional: results/dataset/dataset_stats.{json,md}
```

Sources, licences and preprocessing are described in [`data/README.md`](../data/README.md).

## 3. Tests

```bash
python -m pytest tests/ -q
```

On a machine without CUDA, 13 tests pass and the QLoRA test is skipped. The tests cover IOB conversion, label
mapping, sub-word alignment, strict span scoring, the paired bootstrap, few-shot sampling, run naming, and the
trainable-parameter counts of adapters and QLoRA (including the logical size of packed 4-bit weights).

## 4. Analysis from the committed results

```bash
python scripts/analyze_results.py        # reads results/main_study/, writes results/main_study/analysis/
```

| Output | Contents |
|---|---|
| `summary_all_settings.csv` | Per method and setting: F1, precision, recall, per-type F1 (mean ± std over seeds), English dev/test F1, trainable parameters, peak memory, weight footprint, training time, saved-weights size, GPU. Written by the runner's `--phase table`. |
| `analysis/bootstrap.csv` | Paired bootstrap between methods: F1 difference, 95% interval and p-value (1,000 resamples, seeds pooled) |
| `analysis/per_type.csv` | Precision, recall and F1 overall and per type, mean and sample std over seeds |
| `analysis/error_kinds.csv` | Errors per run by kind: missed, spurious, wrong type, wrong boundary |
| `analysis/org_false_positives.csv` | Why each wrong ORG prediction is wrong |
| `analysis/spurious_org_strings.csv` | The most frequent strings wrongly labelled ORG (zero-shot) |
| `analysis/name_recall.csv` | Person-name recall, split by whether the name appears in the English training data |
| `analysis/fig_f1_vs_swahili_data.png` | F1 as Swahili training data is added, and each method's gap to full fine-tuning |
| `analysis/fig_f1_vs_cost.png` | F1 against peak training memory and storage per task |

## 5. Full re-run on a GPU

**On Colab (recommended):** open [`notebooks/02_run_full_study.ipynb`](../notebooks/02_run_full_study.ipynb),
choose an A100 runtime, and run cells 1 and 2. Cell 1 mounts Google Drive, clones the repository and installs
the requirements. Cell 2 runs the whole study, writing results to Drive so that a disconnect loses nothing.
Cell 5 zips the results for download.

**From a shell:**

```bash
python scripts/run_experiments.py --phase all --results-dir results/new_runs
python scripts/analyze_results.py --results-dir results/new_runs
```

`--phase all` runs four steps:

1. A smoke test of QLoRA and adapters on 500 English sentences.
2. A learning-rate search for QLoRA and adapters on English dev (seed 1; grid 1e-4, 5e-4, 1e-3).
3. The 45 final runs: 5 methods × 3 settings (zero-shot, +100, +1,000 Swahili sentences) × seeds 1, 2, 3.
4. The summary tables `summary_all_settings.csv` and `summary_zero_shot.csv`.

Full fine-tuning, head-only and LoRA use the learning rates chosen in the pilot study, which are stored in
`configs/`. The runner is resumable: it skips any run whose result file already exists, so after a disconnect
you re-run the same command. It refuses to train without a CUDA GPU, because the cost measurements would be
meaningless. Individual phases are also available:

```bash
python scripts/run_experiments.py --phase tune  --methods qlora adapters --results-dir DIR
python scripts/run_experiments.py --phase final --methods lora --settings zs fs100 fs1000 --seeds 1 2 3 --results-dir DIR
python scripts/run_experiments.py --phase table --methods full_ft head_only lora qlora adapters --results-dir DIR
```

`--max-train` and `--max-eval` cap the data for quick debugging runs.

## Protocol

- **No leakage from the test language.** The learning rate and the best epoch are chosen on English dev only.
  No Swahili labels are used beyond the stated few-shot budget, and each run scores the Swahili test set once.
- **Same recipe for every method.** All methods share 3 epochs, batch size 32, warmup ratio 0.1, weight decay
  0.01 (0 for head-only), maximum length 256 sub-words, fp16 and the same GPU. Only the learning rate and the
  method-specific settings in `configs/<method>.yaml` differ.
- **Strict metric.** Entity-level micro F1 with seqeval in strict mode (IOB2): an entity counts only if both
  its span and its type are exact.
- **Variance and significance.** Three seeds per configuration, reported as mean ± sample standard deviation.
  Comparisons between methods use a paired bootstrap over test sentences with seeds pooled. A difference
  smaller than the seed-to-seed spread is treated as a tie, even when the bootstrap calls it significant.
- **Cost.** Per run: trainable parameters, peak GPU memory (`torch.cuda.max_memory_allocated`), wall-clock
  training time (evaluation excluded) and the size of the trainable weights saved per task.

## Hardware

All reported runs used one NVIDIA A100 on Colab, so time and memory are comparable across methods. The pilot
study (`results/pilot_t4/`, `notebooks/archive/`) used a T4, and its numbers are kept separate. Peak training
memory was at most 5.6 GB (full fine-tuning), so the study also fits on smaller GPUs, but training times will
differ.

## What each run writes

- `<run>.json`: configuration, learning rate, setting, best English-dev epoch, metrics on English dev, English
  test and Swahili test (overall and per type), cost, GPU name and library versions.
- `<run>_sw_test_predictions.jsonl`: Swahili test words with gold and predicted tags, one sentence per line.

Run names are `<method>_seed<N>` (zero-shot), `<method>_<setting>_seed<N>` (`fs100`, `fs1000`),
`tune_<method>_lr<LR>_seed1` (learning-rate search) and `<method>_seed1_n500` (smoke test). Each results folder
also holds `progress.log` (time-stamped run log) and `chosen_lrs.json` (the learning-rate search results).

## Model weights

Trained weights are not committed (a single fully fine-tuned model is about 1 GB). The runner saves each run's
trainable weights to `outputs/<run>/trainable.safetensors`. It deletes full fine-tuning and tuning-run weights
after evaluation to save space, so re-running the study is how to regenerate a model.
