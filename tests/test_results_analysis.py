import unittest
from results_analysis import paired_results


def result(condition):
    return dict(source_run='run', model='qwen', doc_id='paper', comment_id=1,
                condition=condition, model_id='model', dtype='bfloat16', attention_implementation='sdpa',
                prompt_version='v5', query='comment', messages=[{'role':'system','content':'same'}],
                warnings=[], format_issues=[])


class AnalysisTests(unittest.TestCase):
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
