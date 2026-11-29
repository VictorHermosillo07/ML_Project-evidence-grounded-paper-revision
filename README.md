# Evidence-grounded feedback for paper revision

This project uses ARIES to retrieve passages from an original scientific paper
and suggest how an author could address a real reviewer comment. Author revisions
and gold paragraph alignments are evaluation references, never generation inputs.

## Workflow

| Notebook | Purpose | Current status |
|---|---|---|
| 01_aries_exploration.ipynb | Download and inspect ARIES | Completed |
| 02_data_preparation.ipynb | Validate and export train/dev/test | Completed |
| 03_evidence_retrieval_and_baseline.ipynb | Compare TF-IDF and original MiniLM | Saved train/dev results |
| 03b_retriever_fine_tuning.ipynb | Compare original and fine-tuned MiniLM | Standard fine-tuning did not improve dev |
| 04_feedback_generation.ipynb | Generate feedback and compare context conditions | Multi-model results saved; paired context run pending |
| 05_results_analysis.ipynb | Analyze saved experiments and export tables | Ready; no model execution |

Helpers: `feedback_evaluation.py` checks outputs; `results_analysis.py` summarizes
saved runs. Tui reference notebooks and the downloaded `tui/` directory remain
local and unchanged. A Svelte viewer is an optional next deliverable, not implemented.

## Run locally or in Colab

Use the existing project `.venv`, install `requirements.txt`, and select the
`aries_env` Jupyter kernel. To create the environment if absent:

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name aries_env --display-name "Python (aries_env)"
python -m jupyterlab
```

The recorded local environment uses Python 3.15.2. Restart the kernel and run cells
in order after editing configuration. Generation is run by the project owner.
Colab requires the notebooks, helper `.py` files, and selected input/output folders;
update paths in the configuration cells. No Hugging Face token belongs in source.
Gemma is optional and disabled; it requires separate access approval.

Raw data, full preparation exports, environments, model checkpoints, and Tui's
reference archive are ignored by Git. Recreate `output/02_preparation/dev.jsonl`
with 02, or transfer that prepared file to Colab.

## Current experiment in 04

The default runs Qwen2.5-3B-Instruct with bfloat16 and SDPA on the same 20 saved
dev comments, under two conditions (40 new responses):

- `retrieved`: saved MiniLM evidence, preserving the earlier text exactly.
- `manuscript_prefix`: complete original paragraphs in order until the 4096-token
  prompt budget is reached. This is a truncated manuscript baseline, not full text.

The model, system prompt, comments, decoding, and input/output caps are shared.
Actual context lengths differ. No retriever training is repeated. Both conditions
are run together rather than mixing earlier configurations. Set `CONDITIONS =
("retrieved",)` to return to a multi-generator experiment.

Each run gets a new timestamped folder under `output/04_generation/`, with exact
messages, context, omitted IDs, condition, generation settings, responses, checks,
and selectors. Earlier runs are preserved. The selector considers retrieved-only
responses; it is not a judge of factual accuracy. This runner saves incremental
results but starts a new run on rerun; it does not silently resume across prompts.

## Analysis and evidence so far

05 reads explicitly selected saved runs. It discovers the latest complete paired run (or pin `PAIRED_RUN`); until
then, it prints PENDING and claims no retrieval benefit. It exports CSV tables and
input hashes under `output/05_analysis/`. Comparisons recompute checks with the same
evaluator. The test split remains reserved; this development sample has already
informed prompt changes and cannot be treated as an unbiased final test.

- On 176 dev comments with original-paragraph references, MiniLM hit@5 was 38.6%,
  compared with TF-IDF 35.8%. The other 365 dev comments are excluded from that
  alignment metric, not from generation.
- Standard fine-tuning reduced MiniLM dev hit@5 to 32.4%; retain original MiniLM.
- Generator experiments show incorrect interpretations even when references exist.
  MPS float16 Qwen 7B produced degenerate repetitions; bfloat16 and then SDPA were
  investigated separately. These runs compare practical configurations, not size alone.
- Rule checks measure formatting, missing evidence, unknown references, prompt
  echoes, and truncation. Passing is not factual correctness or actionability.
- Recorded timings exclude loading and reflect different output lengths and settings.

Useful historical sources: `output/04_generation/20261128T074735124782Z` (Qwen 3B
and Phi V5), `20261128T212717469195Z` (20 Qwen 7B SDPA examples), and the review
notes in `20261128T204722386690Z/review.json` (earlier eager-attention run). Review
notes are assistant observations, not validated human accuracy labels.

## Checks and remaining work

```bash
python -m unittest discover -s tests -v
```

Complete the paired run and run 05; it identifies the latest complete paired run.
Then present successes, failures, and limitations; do not infer factual superiority
from formatting scores. A frozen test protocol and independent content evaluation
would be needed for stronger scientific claims. The baseline prototype can be
presented without claiming reliable automatic revision advice.

ARIES: D'Arcy et al., ACL 2024, https://arxiv.org/abs/2306.12587.

## Small integration from Tui's approach

After checkpoint `405363d`, quotation verification and paired analysis were added
without replacing the notebooks or changing the task. `quote_verification.py`
checks explicit quotations (at least four words) against supplied context using
exact normalized matching. It rejects changed numbers; it does not verify claim
support, and unmatched proposed wording is not automatically called hallucination.
No quotations means not assessed. The selector still uses structural checks only.

05 includes descriptive bootstrap intervals for the equal-paper mean difference
in check-pass rates. It resamples papers to account for multiple comments from one
paper. It refuses incomplete paired runs. These intervals are not evidence of
factual accuracy and do not remove the bias from development-sample reuse.
Upload `quote_verification.py` alongside the other helper modules in Colab.
Tui's source folder and original experiments remain unchanged and ignored by Git.
