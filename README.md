# Evidence-Grounded and Actionable AI Feedback for Scientific Paper Revision

A machine learning project exploring how to generate evidence-backed, actionable feedback to guide scientific paper revisions using the **ARIES** dataset.

---

## 📌 Project Overview

When authors revise research papers based on peer reviews, identifying the exact passages that need modification can be challenging. This project develops and evaluates an AI feedback system comparing two approaches:

1. **Baseline System:** An instruction-tuned LLM that generates revision recommendations directly from the manuscript passage and issue type.
2. **Proposed System (Retrieval-Augmented):** Uses **Sentence-BERT** embeddings and cosine similarity to retrieve the top relevant manuscript sentences as explicit evidence before prompting the LLM for structured, actionable feedback.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[ARIES Dataset: Manuscript + Review Comments + Author Edits] --> B[Preprocessing & Test Set Selection]
    B --> C1[Baseline Pipeline: Passage + Issue Type -> LLM]
    B --> C2[Proposed Pipeline: Sentence-BERT Retrieval -> Top Evidence -> LLM]
    C1 --> D1[Generic Feedback]
    C2 --> D2[Evidence-Grounded Feedback]
    D1 --> E[Comparative Evaluation: Evidence Correctness, Actionability, Alignment]
    D2 --> E
```

---

## 📂 Repository Structure

```text
├── 01_aries_exploration.ipynb      # ARIES dataset inspection, schemas & candidate manifest creation
├── output/
│   └── 01_exploration/             # Data quality reports, file inventory & candidate manifests
├── Evidence-grounded and...pdf      # Project proposal & architecture documentation
├── .gitignore                      # Excludes raw data archives & virtual environments
└── README.md
```

> **Note:** The `data/` directory contains large raw ARIES JSONL files and extracted S2ORC full-text parses (~300MB+), which are automatically downloaded and managed within the exploration notebook.

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- Recommended packages:
  ```bash
  pip install pandas requests sentence-transformers spacy scikit-learn
  ```

### 2. Run the Exploration Notebook
To inspect the ARIES dataset, run data quality audits, and extract candidate samples:
```bash
jupyter notebook 01_aries_exploration.ipynb
```

---

## 📚 Key References
- **ARIES Dataset:** D'Arcy et al., *"ARIES: A Corpus of Scientific Paper Edits Made in Response to Peer Reviews"*, ACL 2024. [arXiv:2306.12587](https://arxiv.org/abs/2306.12587)
- **Sentence-BERT:** Reimers & Gurevych, *"Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"*, EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)


## Validated data preparation

Run `01_aries_exploration.ipynb` to download and inspect ARIES, then run
`02_data_preparation.ipynb` to prepare all three original splits. Both notebooks
have an optional commented Colab configuration. Preparation writes only to
`output/02_preparation/` and does not overwrite exploration reports.

The preparation notebook retains modifications, insertions, deletions, mixed
comments, and comments with no positive alignment. It checks IDs, paragraph
bounds, reconstruction completeness, and paper/PDF separation across splits.
Invalid examples are saved separately with reasons in `<split>_rejected.jsonl`.
See `preparation_summary.csv` for actual retained counts and
`preparation_report.json` for input hashes and schema version.

`train.jsonl`, `dev.jsonl`, and `test.jsonl` include original manuscript paragraphs
and their stable IDs. These large generated files are ignored by Git; regenerate
them with notebook 02 or transfer them to another Colab session. Run the same
preparation code for each split; use development data for configuration and keep
test for final evaluation. No automatic sampling is performed.

Use `comment_text`, `comment_context`, and `manuscript_*` fields as inputs.
`aligned_edits`, `source_text`, `target_text`, and aligned paragraph/edit IDs are
evaluation references; do not pass them to a full-manuscript retrieval model.
Synthetic train/dev data does not provide confirmed same-paper negatives.
An insertion without a source paragraph has no directly aligned original passage;
evaluate those cases separately from source-paragraph retrieval.

`02_evidence_retrieval.ipynb` and `03_feedback_generation.ipynb` now read these
exports. Their model experiments remain separate from preparation validation.
`03_evidence_retrieval_and_baseline.ipynb` remains an explicitly labeled
aligned-passage diagnostic, selects records with both reference passages, and
uses dev by default; it is not a whole-paper retrieval benchmark.

Run preparation regression checks with:

```bash
python3 -m unittest discover -s tests -v
```
