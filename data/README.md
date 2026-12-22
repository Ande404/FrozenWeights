# Data

The datasets are not committed because their licences do not allow redistribution. One script downloads
and prepares both (about 6 MB):

```bash
python scripts/download_data.py      # writes data/raw/ and data/processed/, checks sentence counts
```

| | Dataset | Role | Train | Dev | Test | Licence |
|---|---|---|---:|---:|---:|---|
| English | [CoNLL-2003](https://aclanthology.org/W03-0419/) | training, model selection | 14,041 | 3,250 | 3,453 | Reuters text: research use only |
| Swahili | [MasakhaNER 2.0](https://aclanthology.org/2022.emnlp-main.298/) (`swa`) | evaluation, few-shot samples | 6,593 | 942 | 1,883 | CC BY-NC 4.0 |

**Sources.** CoNLL-2003 comes from `https://data.deepai.org/conll2003.zip`, the same files the Hugging Face
loader `eriktks/conll2003` uses. MasakhaNER 2.0 comes from the
[masakhane-ner repository](https://github.com/masakhane-io/masakhane-ner/tree/main/MasakhaNER2.0/data/swa).
Both Hugging Face repositories are loading scripts, which recent `datasets` releases no longer run, so the
script fetches the raw files directly. The CoNLL-2003 annotations are public, but the Reuters (RCV1) text is
covered by the Reuters corpus agreement administered by NIST; do not redistribute it.

## Layout

```
data/
  raw/conll2003/{train,valid,test}.txt          downloaded       (git-ignored)
  raw/masakhaner2_swa/{train,dev,test}.txt      downloaded       (git-ignored)
  processed/{en,sw}/{train,dev,test}.jsonl      converted        (git-ignored)
  splits/sw_fewshot_{100,1000}_seed{1,2,3}.json few-shot indices (committed)
```

Each processed line is one sentence: `{"tokens": [...], "tags": [...], "orig_tags": [...]}`.

## Preprocessing

Implemented in [`src/frozenweights/data.py`](../src/frozenweights/data.py):

- **IOB2 everywhere.** CoNLL-2003 ships in IOB1 and is converted; MasakhaNER is already IOB2.
- **Shared label space.** Only the types both datasets annotate are kept: PER, ORG, LOC. English MISC and
  Swahili DATE become `O`, so the model is never scored on a type it was not trained on. The original tags
  stay in `orig_tags`.
- **Sub-word alignment.** Words are split into XLM-R sub-words, and each word's label goes on its first
  sub-word only. The other positions get `-100` and are ignored by the loss and the metric.

## Few-shot samples

`data/splits/` holds the indices of the Swahili *training* sentences added in the +100 and +1,000 settings
(never dev or test). For each seed, the 100-sentence sample is a subset of the 1,000-sentence sample, so the
two settings differ only by the extra 900 sentences. Training seed N always uses sample seed N.
`python scripts/make_fewshot_splits.py` regenerates the same files.

## Pretrained model

`xlm-roberta-base` (MIT licence) is downloaded from the
[Hugging Face Hub](https://huggingface.co/FacebookAI/xlm-roberta-base) on first use.
