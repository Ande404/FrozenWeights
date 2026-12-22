![FrozenWeights: Freeze. Fine-tune. Reimagine.](docs/images/banner.png)

# FrozenWeights: Parameter-Efficient Fine-Tuning for Cross-Lingual NER

**Can you adapt a multilingual model to a new language by training under 1% of its weights?**
This project benchmarks five fine-tuning strategies for XLM-R: full fine-tuning, head-only training, LoRA,
QLoRA and bottleneck adapters. Each model is trained on English named entity recognition and tested on
Swahili, a lower-resource language. The study measures accuracy *and* cost across 45 controlled runs.

[![Tests](https://github.com/Ande404/FrozenWeights/actions/workflows/tests.yml/badge.svg)](https://github.com/Ande404/FrozenWeights/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers%20%C2%B7%20PEFT-FFD21E?logo=huggingface&logoColor=black)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Andrew Luwaga · Brindha Sivakumar** · Fall 2026 · 📄 **[Read the full report (PDF)](docs/FrozenWeights_Report.pdf)**

## Highlights

- **Matched full fine-tuning while training 0.95% of the parameters.** With no Swahili training labels, LoRA
  scored 85.1 F1 against 84.5 for full fine-tuning, a tie within seed-to-seed variation. Each language costs
  a 10 MB adapter file instead of a 1 GB model copy, about 100× less storage.
- **Found where the accuracy gap appears.** Once even 100 labelled Swahili sentences are added, full fine-tuning
  pulls ahead of every PEFT method (+1.4 F1 over LoRA with 1,000 sentences, significant in a paired bootstrap).
- **Traced the gap to annotation conventions, not language.** Classifying every wrong entity across all 45 runs
  showed that most zero-shot errors come from English-style labels that the Swahili dataset does not use, such
  as tagging ministries as organizations. Full fine-tuning unlearns this convention faster.
- **Showed when QLoRA does not pay off.** 4-bit quantization cut peak training memory by only 2% and made
  training 43% slower, because most of XLM-R's weights are unquantized embeddings.

![Swahili test F1 as labelled Swahili data is added, and each PEFT method's gap to full fine-tuning](results/main_study/analysis/fig_f1_vs_swahili_data.png)

## Results

Swahili test F1 (entity-level, strict), mean ± standard deviation over 3 seeds, all runs on one A100 GPU:

| Method | Trainable params | Zero-shot | +100 Swahili | +1,000 Swahili | Stored per language |
|---|---:|---:|---:|---:|---:|
| Full fine-tuning | 277.5M (100%) | 84.50 ± 0.69 | **88.06 ± 0.52** | **92.06 ± 0.15** | 1,058 MB |
| LoRA | 2.66M (0.95%) | **85.09 ± 0.30** | 86.93 ± 0.03 | 90.71 ± 0.17 | 10.2 MB |
| QLoRA | 2.66M (0.95%) | 84.39 ± 0.48 | 86.14 ± 0.92 | 90.41 ± 0.30 | 10.2 MB |
| Adapters | 1.79M (0.64%) | 82.79 ± 0.66 | 85.00 ± 0.19 | 89.58 ± 0.31 | 6.9 MB |
| Head only | 5,383 (0.002%) | 65.44 ± 0.67 | 69.60 ± 0.83 | 75.32 ± 0.89 | 21 KB |

| Cost per zero-shot run (A100) | Full FT | LoRA | QLoRA | Adapters | Head only |
|---|---:|---:|---:|---:|---:|
| Peak training memory | 5.57 GB | 4.16 GB | 4.07 GB | 2.92 GB | 1.27 GB |
| Training time | 1.4 min | 2.3 min | 3.3 min | 1.9 min | 0.7 min |

**Practical takeaway:** with no target-language labels, or when one base model has to serve many languages,
LoRA gives full fine-tuning accuracy at about 1% of the storage. With labelled target data and a single
language, full fine-tuning is worth its cost. Labelling 100 target sentences (+3.6 F1 for full fine-tuning)
helps more than any switch between PEFT methods.

## Approach

Every method starts from the same pretrained [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base)
encoder and the same token-classification head. The methods differ only in which weights training may update:

![What each method trains: yellow blocks are trained, grey blocks are frozen](docs/images/methods.png)

- **Data:** trained on English [CoNLL-2003](https://aclanthology.org/W03-0419/) news; tested on Swahili
  [MasakhaNER 2.0](https://aclanthology.org/2022.emnlp-main.298/). The label spaces are aligned to PER, ORG
  and LOC.
- **Settings:** zero-shot (English only), and English plus 100 or 1,000 labelled Swahili sentences.
- **Protocol:** hyperparameters chosen on English dev only, so the Swahili test set is never used for
  selection. Scoring uses strict entity-level F1 (seqeval). Results are reported as the mean of 3 seeds,
  differences are checked with a paired bootstrap, and memory, time and storage are logged for every run.

## What the error analysis found

Overall F1 hides *why* methods differ, so every wrong entity in all 45 prediction files was classified as
missed, spurious, wrong type or wrong boundary.

1. **The biggest zero-shot problem is over-labelling.** Spurious entities are 43% of full fine-tuning's
   zero-shot errors. Adding 1,000 Swahili sentences halves the total number of errors (855 → 422 per run),
   and spurious entities fall the most (−66%).
2. **Most false entities follow an English labelling rule.** CoNLL-2003 labels bodies such as *the Health
   Ministry* as organizations, but MasakhaNER labels their Swahili equivalents as ordinary words: *Wizara*
   (Ministry) is `O` in all 70 of its training uses. Zero-shot models follow the English rule. A few Swahili
   examples teach the new one, and full fine-tuning learns it about twice as fast as LoRA (−42% vs −22% of
   these errors with 100 sentences). The PEFT gap therefore reflects how quickly each method relearns a
   labelling rule, not a weaker grasp of Swahili.
3. **Adapters split Swahili organization names.** Many Swahili names join words with a lowercase connector,
   as in *Umoja wa Mataifa* (United Nations). Zero-shot adapters often stop at *wa*. They label this name
   correctly 40 times out of 108, against 101 for full fine-tuning.
4. **No sign of bias toward names seen in English.** Zero-shot person-name recall is about 93% whether or not
   the name appears in the English training data.

## Engineering

- **One-command, resumable pipeline.** `run_experiments.py --phase all` runs the smoke tests, learning-rate
  search, all 45 runs and the summary tables. It skips completed runs, so a dropped Colab session costs nothing.
- **Reproducible analysis.** Every run writes a JSON record (config, metrics, cost, library versions) and its
  predictions. `analyze_results.py` rebuilds every table and figure from those files in about 10 seconds on a
  CPU, with byte-identical output.
- **Cost instrumentation.** Peak GPU memory, training time, trainable parameters (counting packed 4-bit weights
  at their logical size) and the size of the weights stored per task.
- **Controlled comparisons.** Fixed, nested few-shot samples (the 100 sentences sit inside the 1,000), shared
  hyperparameters across methods, and ties called when a difference is smaller than the seed variance.
- **Unit tests** for IOB conversion, label mapping, sub-word alignment, strict scoring, the bootstrap, few-shot
  sampling and per-method parameter counts, run on every push by GitHub Actions.

## Quickstart

Reproduce every table and figure from the committed results. This needs no GPU:

```bash
git clone https://github.com/Ande404/FrozenWeights.git && cd FrozenWeights
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py          # ~6 MB: CoNLL-2003 and MasakhaNER 2.0 Swahili
python scripts/analyze_results.py        # rebuilds results/main_study/analysis/
python -m pytest tests/ -q
```

To re-train all 45 models (about 3 hours on an A100), open
[`notebooks/02_run_full_study.ipynb`](notebooks/02_run_full_study.ipynb) in Colab, or run:

```bash
python scripts/run_experiments.py --phase all --results-dir results/new_runs
```

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) covers the environment, protocol, outputs and hardware
in detail. The [full report](docs/FrozenWeights_Report.pdf) gives the complete method, every table and the
related work.

## Project structure

```
src/frozenweights/        library code
  models.py               build_model(method): XLM-R + head, set up for each fine-tuning method
  data.py                 CoNLL reading, label alignment, few-shot sampling, sub-word labels
  metrics.py              strict entity-level P/R/F1 (seqeval) and paired bootstrap
  cost.py                 parameter counts, peak GPU memory, timing, checkpoint size
scripts/
  download_data.py        fetch and preprocess both datasets
  run_experiments.py      experiment runner: smoke / tune / final / table / all
  analyze_results.py      significance tests, error analysis and figures
  make_fewshot_splits.py  fixed Swahili few-shot samples
  dataset_stats.py        dataset statistics
configs/                  one YAML per method: hyperparameters and chosen learning rate
notebooks/
  01_walkthrough_single_run.ipynb   train and evaluate one model step by step
  02_run_full_study.ipynb           run the whole study on Colab
  archive/                          pilot study on a T4
results/
  main_study/             45 final runs + learning-rate search: per-run JSON, predictions, summary tables
    analysis/             bootstrap, error analysis, per-type scores, figures
  pilot_t4/               pilot runs on a T4 (kept separate from the main results)
  dataset/                dataset statistics
data/                     download instructions, licences and fixed few-shot splits
docs/
  FrozenWeights_Report.pdf   full report: method, results, error analysis, related work
  REPRODUCIBILITY.md         environment, protocol, outputs, hardware
  images/                    banner and methods diagram
  milestone_reports/         earlier progress reports
tests/                    unit tests
LICENSE                   MIT
```

## Limitations and next steps

- **Scope.** One source and one target language, one model size, and three seeds. The findings about QLoRA in
  particular are specific to a base-size model, where embeddings dominate the parameter count.
- **Annotation mismatch.** Part of the zero-shot gap measures the difference between two datasets' labelling
  guidelines, not cross-lingual ability alone.
- **Name-origin check.** "Seen in English training data" stands in for "foreign vs. local name"; a proper check
  needs Swahili speakers to label name origin.
- **Next:** other MasakhaNER languages (including related African source languages), XLM-R large, where QLoRA
  may pay off, and sweeps of LoRA rank and adapter size.

## Acknowledgements

Datasets: CoNLL-2003 (Tjong Kim Sang and De Meulder, 2003) and MasakhaNER 2.0 (Adelani et al., 2022). Model:
XLM-R (Conneau et al., 2020). Libraries: Hugging Face Transformers, PEFT, AdapterHub, bitsandbytes and seqeval.
Dataset licences and sources are listed in [`data/README.md`](data/README.md).

## License

The code is released under the [MIT License](LICENSE). The datasets are not covered by it and keep their own
licences (CC BY-NC 4.0 for MasakhaNER 2.0; research use only for the CoNLL-2003 Reuters text).
