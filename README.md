# Evidence-grounded feedback for paper revision

Given a scientific paper and a reviewer comment, this project retrieves relevant
paragraphs and uses a language model to suggest revisions. It uses the
[ARIES dataset](https://arxiv.org/abs/2306.12587), which links reviewer comments to
changes made by paper authors. Revised papers are not given to the generator.

This repository contains Victor Hermosillo's reviewer-comment approach from a
UTEP Machine Learning team project with Nazmun Nahar Tui and Jose Perez Becerra.
Victor developed the exploration and preparation notebooks (01 and 02), also
used in the team's final pipeline, and the experiments documented here. Tui
developed a separate issue-category approach and contributed experimental ideas,
including quotation verification, that informed this work. Jose contributed to
project ideas and the report and presentation. The team's separate study and
its human-rating results are not the experiments reported in this repository.

## Notebooks

Run the notebooks in order. Fine-tuning is optional.

| Notebook | What it does |
| --- | --- |
| `01_aries_exploration.ipynb` | Downloads and explores ARIES. |
| `02_data_preparation.ipynb` | Checks the data and prepares train, development, and test files. |
| `03_evidence_retrieval_and_baseline.ipynb` | Compares TF-IDF and pretrained MiniLM paragraph retrieval. |
| `03b_retriever_fine_tuning.ipynb` | Tests whether additional training improves MiniLM. |
| `04_feedback_generation.ipynb` | Generates suggestions and compares models and context choices. |
| `05_results_analysis.ipynb` | Analyses saved results without running the models again. |

## Results

On 176 development comments with usable paragraph alignments, MiniLM found a
linked paragraph among its top five results in **38.6%** of cases, compared with
**35.8%** for TF-IDF. The tested fine-tuning setup reduced this to **32.4%**, so we
kept the pretrained model.

We explored Qwen2.5-3B-Instruct, Phi-4-mini-instruct, and Qwen2.5-7B-Instruct.
The final paired comparison used Qwen2.5-3B-Instruct on 20 development comments
from 19 papers:

| Measure | Retrieved paragraphs | Beginning of the paper |
| --- | --- | --- |
| Responses passing automatic checks | 17/20 (85%) | 7/20 (35%) |
| Average generation time | 7.54 seconds | 27.97 seconds |

The baseline includes only the manuscript paragraphs that fit the input budget,
not necessarily the full paper. Passing checks means meeting structure and
reference requirements, **not that the advice is correct**. These examples were
also used during development; this is not a held-out test or a human evaluation.
Timing depends on hardware and input and output lengths. The project is an
experimental prototype, not a validated automatic reviewer.

Saved tables and summaries are in [`output/05_analysis/`](output/05_analysis/).
Earlier experiment outputs are retained for comparison.

## Run locally or in Colab

The recorded Python version is in `.python-version`; package versions are in
`requirements.txt`. With that Python version available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name aries_env --display-name "Python (aries_env)"
python -m jupyterlab
```

Select the `aries_env` kernel. For Colab, use the setup cells and adjust the data
paths. Upload the helper files `feedback_evaluation.py`, `quote_verification.py`,
and `results_analysis.py` alongside the notebooks. Review model and sample
settings before running generation or training.

Raw data, full prepared datasets, environments, model weights, and the local
`tui/` reference folder are excluded from Git. Run 01 and 02 to recreate the data.
Saved results allow notebook 05 to run without downloading or executing models.

To run the code checks:

```bash
python -m unittest discover -s tests -v
```

AI tools, including ChatGPT and Codex, assisted with code, debugging, analysis,
and documentation. Dataset and model usage remains subject to their respective
licenses and terms.
