"""Analyze saved experiments without loading models or accessing the network."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from feedback_evaluation import evaluate_response


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_responses(paths):
    responses = []
    for path in map(Path, paths):
        for raw in read_jsonl(path):
            response = evaluate_response(raw)
            response.update(condition=raw.get("condition", "retrieved"), source_run=path.parent.name)
            responses.append(response)
    keys = [(r['source_run'], r['model'], r['condition'], r['doc_id'], r['comment_id']) for r in responses]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate outputs in selected input files; choose a single completed run.")
    return responses


def response_table(responses):
    return pd.DataFrame([{
        "source_run": r['source_run'], "model": r['model'], "condition": r['condition'],
        "doc_id": r['doc_id'], "comment_id": r['comment_id'],
        "passes_checks": not r['warnings'] and not r['format_issues'],
        "unknown_reference": bool(r['unknown_citation_ids']),
        "no_usable_evidence": 'no_usable_evidence' in r['warnings'],
        "prompt_echo": 'prompt_echo' in r['warnings'],
        "output_limit": r['reached_output_limit'], "seconds": r['seconds'],
        "input_tokens": r['input_tokens'], "output_tokens": r['output_tokens'],
    } for r in responses])


def summarize(frame):
    return frame.groupby(['source_run', 'model', 'condition']).agg(
        responses=('doc_id', 'size'), papers=('doc_id', 'nunique'),
        passes_checks=('passes_checks', 'sum'), unknown_references=('unknown_reference', 'sum'),
        no_usable_evidence=('no_usable_evidence', 'sum'), prompt_echoes=('prompt_echo', 'sum'),
        output_limits=('output_limit', 'sum'), mean_seconds=('seconds', 'mean'),
    ).reset_index()


def paired_results(responses):
    """Compare only complete same-run/model pairs with matching generation settings."""
    groups = {}
    for r in responses:
        key = (r['source_run'], r['model'], r['doc_id'], r['comment_id'])
        groups.setdefault(key, {})[r['condition']] = r
    rows = []
    for key, conditions in groups.items():
        if not {'retrieved', 'manuscript_prefix'} <= conditions.keys():
            continue
        retrieved, baseline = conditions['retrieved'], conditions['manuscript_prefix']
        for field in ('model_id', 'dtype', 'attention_implementation', 'prompt_version', 'query'):
            if retrieved.get(field) != baseline.get(field):
                raise ValueError(f"Unmatched paired setting: {field}")
        if retrieved['messages'][0] != baseline['messages'][0]:
            raise ValueError("Paired system prompts differ")
        rows.append(dict(source_run=key[0], model=key[1], doc_id=key[2], comment_id=key[3],
                         retrieved_pass=not retrieved['warnings'] and not retrieved['format_issues'],
                         baseline_pass=not baseline['warnings'] and not baseline['format_issues']))
    return pd.DataFrame(rows)


def source_manifest(paths):
    return [{'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()} for path in paths]


def paper_bootstrap(pairs, repetitions=5000, seed=42):
    """Equal-paper mean difference in check pass rates, with papers resampled as clusters.

    Descriptive development-sample interval, not a held-out quality claim.
    """
    import numpy as np
    rows = []
    if pairs.empty:
        return pd.DataFrame(rows)
    for (source_run, model), group in pairs.groupby(['source_run', 'model']):
        differences = group.assign(difference=group.retrieved_pass.astype(float) - group.baseline_pass.astype(float))
        paper_means = differences.groupby('doc_id')['difference'].mean().to_numpy()
        rng = np.random.default_rng(seed)
        samples = paper_means[rng.integers(len(paper_means), size=(repetitions, len(paper_means)))].mean(axis=1)
        rows.append(dict(source_run=source_run, model=model, papers=len(paper_means), pairs=len(group),
                         mean_difference=paper_means.mean(),
                         ci_low=float(np.quantile(samples, .025)) if len(paper_means) > 1 else None,
                         ci_high=float(np.quantile(samples, .975)) if len(paper_means) > 1 else None))
    return pd.DataFrame(rows)


def latest_complete_paired_run(root=Path('output/04_generation')):
    """Find a completed two-condition run; ignore diagnostic and interrupted runs."""
    for directory in sorted(Path(root).iterdir(), reverse=True):
        config_path = directory / 'run_config.json'
        if not config_path.is_file():
            continue
        settings = json.loads(config_path.read_text())
        if set(settings.get('conditions', [])) != {'retrieved', 'manuscript_prefix'}:
            continue
        expected = {(model, condition, doc, comment)
                    for model in settings['models'] for condition in settings['conditions']
                    for doc, comment in settings['selected_comments']}
        try:
            outputs = [r for file in directory.glob('*_feedback.jsonl') for r in read_jsonl(file)]
        except json.JSONDecodeError:
            continue  # A writer may not have finished the last line yet.
        actual = [(r['model'], r.get('condition'), r['doc_id'], r['comment_id']) for r in outputs]
        if expected and len(actual) == len(expected) and set(actual) == expected:
            return directory
    return None
