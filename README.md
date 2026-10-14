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
