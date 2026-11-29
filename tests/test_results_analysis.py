import unittest
import tempfile
import json
from pathlib import Path
from results_analysis import paired_results, paper_bootstrap, latest_complete_paired_run
import pandas as pd


def result(condition):
    return dict(source_run='run', model='qwen', doc_id='paper', comment_id=1,
                condition=condition, model_id='model', dtype='bfloat16', attention_implementation='sdpa',
                prompt_version='v5', query='comment', messages=[{'role':'system','content':'same'}],
                warnings=[], format_issues=[])


class AnalysisTests(unittest.TestCase):
    def test_bootstrap_weights_papers_equally(self):
        pairs = pd.DataFrame([
            dict(source_run='run',model='qwen',doc_id='a',retrieved_pass=True,baseline_pass=False),
            dict(source_run='run',model='qwen',doc_id='a',retrieved_pass=True,baseline_pass=False),
            dict(source_run='run',model='qwen',doc_id='b',retrieved_pass=False,baseline_pass=True),
        ])
        summary = paper_bootstrap(pairs, repetitions=100)
        self.assertEqual(summary.iloc[0]['mean_difference'], 0)
        self.assertEqual(summary.iloc[0]['papers'], 2)

    def test_discovery_skips_incomplete_latest_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = dict(conditions=['retrieved','manuscript_prefix'], models={'qwen':{}}, selected_comments=[['paper',1]])
            for name, conditions in [('001',['retrieved','manuscript_prefix']),('002',['retrieved'])]:
                run = root / name; run.mkdir()
                (run/'run_config.json').write_text(json.dumps(settings))
                (run/'qwen_feedback.jsonl').write_text(''.join(json.dumps(result(c))+'\n' for c in conditions))
            self.assertEqual(latest_complete_paired_run(root).name,'001')

    def test_complete_pair(self):
        pair = paired_results([result('retrieved'),result('manuscript_prefix')])
        self.assertEqual(len(pair),1)

    def test_incomplete_not_counted(self):
        self.assertTrue(paired_results([result('retrieved')]).empty)

    def test_different_precision_rejected(self):
        other=result('manuscript_prefix'); other['dtype']='float16'
        with self.assertRaises(ValueError): paired_results([result('retrieved'),other])

    def test_different_system_prompt_rejected(self):
        other=result('manuscript_prefix'); other['messages']=[{'role':'system','content':'changed'}]
        with self.assertRaises(ValueError): paired_results([result('retrieved'),other])
