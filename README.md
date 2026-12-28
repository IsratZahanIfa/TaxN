# TaxK: bilingual RAG for the Bangladesh Income Tax Act 2023

Question answering over the Bangladesh Income Tax Act 2023 in Bangla and English, with section citations.
Capstone project. Compares three systems on a 184-question ground-truth set:

| System | What it is |
| --- | --- |
| **Vanilla RAG** (baseline) | BGE-M3 dense search over raw chunks, no metadata |
| **HyDE** | Hypothetical-passage retrieval with section metadata |
| **MB-HyDE** (proposed) | HyDE + dual-query dense search, metadata index (PART > chapter, section title), cross-reference expansion, hierarchy prior |

Answers are written by `gemma3:12b` (Ollama) from the top-5 sections of the proposed method and scored by automatic metrics and an LLM judge.

![MB-HyDE architecture](docs/MB_HyDE_architecture.png)

## Repository layout

```
src/tax_rag.py                          all code: index loading, retrievers, benchmark, generation, judge
notebooks/Tax_RAG_MB_HyDE_proposed.ipynb   Run-All Kaggle notebook
docs/                                   architecture diagram and the script that draws it
tests/test_mbhyde.py                    unit test of MB-HyDE on a synthetic index (no GPU, no models)
```

## Run on Kaggle

1. New notebook, upload `notebooks/Tax_RAG_MB_HyDE_proposed.ipynb`.
2. Session options: Internet **on**, accelerator **GPU T4 x2**.
3. Add Input: the `index-file` dataset (FAISS index, chunk metadata, contextual embeddings).
4. Share the question Google Sheet as "Anyone with the link: Viewer".
5. Run All. Outputs: `rag_scores.csv`, `significance.csv`, `ablation_table.csv`, `generation_answers.csv`, `generation_table.csv`.

All LLM calls are cached on disk, so a stopped session resumes where it stopped.

## Settings (first cell of the notebook)

`GEN_MODEL`, `SHEET_URL`, `METHODS_TO_COMPARE`, `RUN_ABLATION`, `ANSWER_STYLE_PLUS`, `GEN_BASELINES`.

## Local unit test

```
pip install numpy pandas
python tests/test_mbhyde.py
```

## Data

The Act text, the index files and the question sheet are not stored in this repository.
