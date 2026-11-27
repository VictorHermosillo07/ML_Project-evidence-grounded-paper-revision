# Evidence-Grounded and Actionable AI Feedback for Scientific Paper Revision

A machine learning project exploring how to generate evidence-backed, actionable feedback to guide scientific paper revisions using the **ARIES** dataset.

---

## Project Overview

When authors revise research papers based on peer reviews, identifying the exact passages that need modification can be challenging. The planned feedback comparison has two approaches:

1. **Baseline System:** An instruction-tuned LLM that generates revision recommendations directly from the manuscript passage and issue type.
2. **Proposed System (Retrieval-Augmented):** Uses **Sentence-BERT** embeddings and cosine similarity to retrieve the top relevant manuscript paragraphs as explicit evidence before prompting the LLM for structured, actionable feedback.

---

## System Architecture

```mermaid
flowchart TD
    A[ARIES Dataset: Manuscript + Review Comments + Author Edits] --> B[Preprocessing & Test Set Selection]
    B --> C1[Baseline Pipeline: Passage + Issue Type -> LLM]
    B --> C2[Proposed Pipeline: Paragraph Retrieval -> Top Evidence -> LLM]
    C1 --> D1[Generic Feedback]
    C2 --> D2[Evidence-Grounded Feedback]
    D1 --> E[Comparative Evaluation: Evidence Correctness, Actionability, Alignment]
    D2 --> E
```

---

## Repository Structure

```text
├── 01_aries_exploration.ipynb      # Download, inspection, and data quality
├── 02_data_preparation.ipynb       # Prepare and validate train/dev/test
├── 03_evidence_retrieval_and_baseline.ipynb  # TF-IDF and pretrained MiniLM
├── output/
│   ├── 01_exploration/             # Data quality reports and file inventory
│   ├── 02_preparation/             # Prepared data and validation reports
│   └── 03_retrieval/               # Evidence, metrics, and manual review tables
├── Evidence-grounded and...pdf      # Project proposal & architecture documentation
├── .gitignore                      # Excludes raw data archives & virtual environments
└── README.md
```

> **Note:** The `data/` directory contains large raw ARIES JSONL files and extracted S2ORC full-text parses (~300MB+), which are automatically downloaded and managed within the exploration notebook.

---

## Getting Started

### 1. Project environment

Use the single `.venv` environment for notebooks 01–03. The local environment
was verified with Python 3.15.2. From the project directory:

```bash
python3.15 -m venv .venv  # Only when .venv does not already exist.
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name aries_env --display-name "Python (aries_env)"
python -m jupyterlab
```

In your notebook editor, select **Python (aries_env)** (or the project's
`.venv/bin/python`), then restart the kernel. Activating a terminal environment
does not switch an already-open notebook kernel. Verify with:

```python
import sys
import torch
print(sys.executable)
print(torch.__version__)
```

The executable should end in `Project/.venv/bin/python`. All three project
notebooks declare this kernel. The requirements include data preparation,
retrieval, Jupyter, and Transformers/Accelerate for the planned generation stage.
Tui's unchanged reference notebooks contain Colab-specific setup; `google.colab`
and GPU-specific optional packages are not required by our local notebooks.
For Colab, upload `requirements.txt` and run `%pip install -r requirements.txt`
before imports, then use the notebook's commented Colab paths.

### 2. Run the Exploration Notebook
To inspect the ARIES dataset, and run data quality audits:
```bash
python -m jupyterlab 01_aries_exploration.ipynb
```

---

## Key References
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

`03_evidence_retrieval_and_baseline.ipynb` now retrieves paragraphs from complete
original manuscripts using TF-IDF and pretrained MiniLM. Choose one `MAX_PAPERS` assignment: `50` (the default small run), `"half"`
(half of each split, rounded up), or `None` (all papers). Metrics for train
and dev remain separate. At the bottom, the inspection section compares
comments, reference paragraphs, and retrieved evidence. Change `CASE_NUMBER`
and rerun only the final cell to inspect another case without rerunning models.
Train results are diagnostic; use dev for model selection and reserve test
for the final comparison. These runs do not fine-tune the models.
Run from the project root using the prepared exports from 02. Optional commented
Colab paths are provided. Each run saves evidence, alignment metrics, manual
annotations, and configuration under `output/03_retrieval/train_dev/<run_id>/`.
Comments without original paragraph alignments receive evidence but are excluded
from automatic alignment metrics. These proxy scores do not measure feedback quality.

`03b_retriever_fine_tuning.ipynb` supports two modes:
- `RUN_MODE = "evaluate_saved"` (default): compare original MiniLM with the
  existing checkpoint on all dev, without training. Set `SAVED_MODEL_DIR` to
  the local checkpoint folder; Colab needs the complete folder uploaded.
- `RUN_MODE = "train"`: start a new candidate from original MiniLM using all
  train papers and one epoch. Choose `TRAINING_OBJECTIVE = "standard"` or
  `"symmetric"`; the latter averages both retrieval directions.

Use the same dev coverage and seed for objective comparisons. Each run saves
its own configuration, per-comment metrics, and comparison under
`output/03b_fine_tuning/<run_id>/`. Training runs also save model weights,
training logs, and sampled pair IDs. No additional dependencies are required.
Restart the kernel and run in order when changing modes. The new modes have
been syntax-checked but have not been executed by the assistant.

Planned notebook 04 will generate feedback
from the saved evidence; 05 will compare final results. Tui's local reference
notebooks remain unchanged and are ignored by Git.

Run preparation and retrieval regression checks in an environment with the notebook dependencies:

```bash
python -m unittest discover -s tests -v
```
