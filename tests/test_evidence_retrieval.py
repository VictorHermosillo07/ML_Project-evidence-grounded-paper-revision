"""Check retrieval logic without loading a model or running notebook experiments."""
import ast
import json
import unittest
import random
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

notebook_path = Path(__file__).resolve().parents[1] / '03_evidence_retrieval_and_baseline.ipynb'
namespace = dict(random=random, pd=pd, np=np, TfidfVectorizer=TfidfVectorizer, cosine_similarity=cosine_similarity)
for cell in json.loads(notebook_path.read_text())['cells']:
    if cell['cell_type'] == 'code':
        functions = [node for node in ast.parse(''.join(cell['source'])).body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(notebook_path), 'exec'), namespace)


class FakeEncoder:
    max_seq_length = 10
    def tokenizer(self, text, **kwargs):
        return {'input_ids': [0] + list(text) + [1]}
    def encode(self, texts, **kwargs):
        self.seen_texts = texts
        vectors = np.array([[len(text), 1.0] for text in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class RetrievalTests(unittest.TestCase):
    def test_sample_modes_are_reproducible_and_bounded(self):
        select = namespace['select_paper_ids']
        papers = list(range(189))
        self.assertEqual(len(select(papers, 50, 42)), 50)
        self.assertEqual(len(select(papers, 'half', 42)), 95)
        self.assertEqual(select(papers, None, 42), papers)
        self.assertEqual(select(papers, 50, 42), select(papers[::-1], 50, 42))
        self.assertEqual(select([1, 2], 50, 42), [1, 2])
        for invalid in [0, -1, True, 'invalid']:
            with self.assertRaises(ValueError):
                select(papers, invalid, 42)

    def test_inspection_groups_distinguish_unscorable_cases(self):
        classify = namespace['describe_case']
        for lexical, semantic, expected in [(1, 1, 'both_hit'), (0, 0, 'both_miss'),
                                            (1, 0, 'only_tfidf_hits'), (0, 1, 'only_minilm_hits'),
                                            (np.nan, np.nan, 'no_original_reference')]:
            self.assertEqual(classify({'tfidf': lexical, 'sbert': semantic}), expected)

    def test_empty_filter_preserves_ids_and_short_paragraphs(self):
        result = namespace['prepare_paragraphs']({'manuscript_paragraphs': ['', 'Short.', 'Appendix'], 'manuscript_paragraph_ids': [0, 1, 2], 'manuscript_sections': ['', 'Body', 'Back']})
        self.assertEqual([p['paragraph_id'] for p in result], [1, 2])

    def test_tfidf_finds_full_manuscript_match(self):
        scores = namespace['score_tfidf'](['apples grow', 'quantum experiment results'], ['quantum experiment'])
        self.assertGreater(scores[0, 1], scores[0, 0])

    def test_tfidf_unknown_query_and_empty_vocabulary(self):
        for paragraphs, query in [(['apple pear'], ['quantum']), (['the and'], ['apple'])]:
            np.testing.assert_array_equal(namespace['score_tfidf'](paragraphs, query), [[0]])

    def test_ties_are_stable_and_invalid_scores_fail(self):
        paragraphs = [{'paragraph_id': 4}, {'paragraph_id': 8}]
        ranked = namespace['rank_paragraphs'](paragraphs, [0, 0], 5)
        self.assertEqual([p['paragraph_id'] for p in ranked], [4, 8])
        with self.assertRaises(ValueError):
            namespace['rank_paragraphs'](paragraphs, [np.nan, 0], 1)

    def test_chunking_retains_all_characters_and_respects_limit(self):
        model = FakeEncoder()
        for text in ['alpha beta gamma delta ' * 5, 'x' * 100, 'short']:
            chunks = namespace['split_long_text'](text, model.tokenizer, model.max_seq_length)
            self.assertEqual(''.join(chunks), text)
            self.assertTrue(all(len(model.tokenizer(chunk)['input_ids']) <= model.max_seq_length for chunk in chunks))

    def test_pooling_encodes_all_chunks_and_normalizes(self):
        model = FakeEncoder()
        texts = ['a long paragraph that needs several chunks', 'short']
        vectors, counts = namespace['encode_complete_texts'](texts, model, 2)
        self.assertEqual(''.join(model.seen_texts), ''.join(texts))
        self.assertEqual(sum(counts), len(model.seen_texts))
        self.assertGreater(counts[0], 1)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1])

    def test_metrics_known_ranking_and_cutoff(self):
        evidence = [{'paragraph_id': i} for i in [0, 1, 2, 3]]
        result = namespace['evaluate_ranking'](evidence, [1, 3], [0, 1, 2, 3], (1, 3), True)
        self.assertEqual(result['hit@1'], 0)
        self.assertEqual(result['recall@3'], .5)
        self.assertEqual(result['rr@3'], .5)
        result = namespace['evaluate_ranking'](evidence, [3], [0, 1, 2, 3], (1, 3), True)
        self.assertEqual(result['rr@3'], 0)

    def test_unaligned_queries_are_not_zero_and_missing_gold_fails(self):
        for positive, reason in [(True, 'no_original_paragraph_alignment'), (False, 'no_positive_alignment')]:
            result = namespace['evaluate_ranking']([], [], [0], (1, 3), positive)
            self.assertFalse(result['eligible'])
            self.assertIsNone(result['hit@1'])
            self.assertEqual(result['exclusion_reason'], reason)
        with self.assertRaises(ValueError):
            namespace['evaluate_ranking']([], [5], [0], (1,), True)


if __name__ == '__main__':
    unittest.main()
