"""Regression checks for notebook 02 without running downloads or exports."""
import ast
import json
import tempfile
import unittest
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / '02_data_preparation.ipynb'
namespace = {}
for cell in json.loads(NOTEBOOK_PATH.read_text())['cells']:
    if cell['cell_type'] != 'code':
        continue
    syntax_tree = ast.parse(''.join(cell['source']))
    declarations = [statement for statement in syntax_tree.body if isinstance(statement, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    exec(compile(ast.Module(body=declarations, type_ignores=[]), str(NOTEBOOK_PATH), 'exec'), namespace)
namespace['PREPARATION_SCHEMA_VERSION'] = 2


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.original = [{'text': 'Original zero.'}, {'text': 'Original one.'}]
        self.revised = [{'text': 'Revised zero.'}, {'text': 'Added paragraph.'}]
        self.edits = {'edits': [
            {'edit_id': 0, 'source_idxs': [0], 'target_idxs': [0]},
            {'edit_id': 1, 'source_idxs': [], 'target_idxs': [1]},
            {'edit_id': 2, 'source_idxs': [1], 'target_idxs': []},
        ]}

    def reconstruct(self, positive_ids, negative_ids=None):
        return namespace['reconstruct_aligned_edits'](self.edits, positive_ids, negative_ids or [], self.original, self.revised)

    def test_all_edit_types_and_no_alignment(self):
        for positive_ids, expected in [([0], 'modification'), ([1], 'insertion'), ([2], 'deletion'), ([0, 1, 2], 'mixed'), ([], 'no_aligned_edit')]:
            self.assertEqual(self.reconstruct(positive_ids)['edit_type'], expected)
        self.revised[0]['text'] = self.original[0]['text']
        self.assertEqual(self.reconstruct([0])['edit_type'], 'unchanged')

    def test_rejects_invalid_positive_and_negative_labels(self):
        for positive_ids, negative_ids in [([99], []), ([0], [99]), ([0], [0]), ([0, 0], [])]:
            with self.assertRaises(ValueError):
                self.reconstruct(positive_ids, negative_ids)

    def test_rejects_negative_out_of_range_and_empty_paragraphs(self):
        for invalid_indices in [[-1], [2], [True], [0, 0]]:
            self.edits['edits'][0]['source_idxs'] = invalid_indices
            with self.assertRaises(ValueError):
                self.reconstruct([0])
        self.edits['edits'][0]['source_idxs'] = [0]
        self.original[0]['text'] = ' '
        with self.assertRaises(ValueError):
            self.reconstruct([0])

    def test_negative_references_allow_empty_text_but_not_invalid_indices(self):
        self.original[1]['text'] = ''
        self.assertEqual(self.reconstruct([0], [2])['edit_type'], 'modification')
        self.edits['edits'][2]['source_idxs'] = [-1]
        with self.assertRaises(ValueError):
            self.reconstruct([0], [2])

    def test_combined_text_deduplicates_and_preserves_manuscript_order(self):
        self.edits['edits'].append({'edit_id': 3, 'source_idxs': [0, 1], 'target_idxs': [0]})
        result = self.reconstruct([2, 3, 0])
        self.assertEqual(result['source_paragraph_ids'], [0, 1])
        self.assertEqual(result['source_text'], 'Original zero.\n\nOriginal one.')
        self.assertEqual(result['matched_edit_ids'], [2, 3, 0])

    def test_duplicate_ids_do_not_overwrite_records(self):
        with self.assertRaises(ValueError):
            namespace['build_unique_lookup']([{'doc_id': 'a'}, {'doc_id': 'a'}], ('doc_id',))

    def test_split_overlap_before_filtering(self):
        records = {'train': [{'doc_id': 'a', 'comment_id': 0, 'split': 'train'}], 'test': [{'doc_id': 'a', 'comment_id': 1, 'split': 'test'}]}
        with self.assertRaises(ValueError):
            namespace['validate_split_separation'](records, {})
        records['test'][0]['doc_id'] = 'b'
        papers = {('a',): {'source_pdf_id': 'same'}, ('b',): {'target_pdf_id': 'same'}}
        with self.assertRaises(ValueError):
            namespace['validate_split_separation'](records, papers)

    def test_back_matter_and_empty_paragraph_positions_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace['S2ORC_DIR'] = Path(directory)
            namespace['load_manuscript_paragraphs'].cache_clear()
            (Path(directory) / 'source.json').write_text(json.dumps({'pdf_parse': {'body_text': [{'text': ''}, {'text': 'Body'}], 'back_matter': [{'text': 'Appendix'}]}}))
            paragraphs = namespace['load_manuscript_paragraphs']('source')
            self.assertEqual([paragraph['text'] for paragraph in paragraphs], ['', 'Body', 'Appendix'])

    def test_preparation_retains_insertions_and_unaligned_comments_but_quarantines_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace['S2ORC_DIR'] = Path(directory)
            namespace['load_manuscript_paragraphs'].cache_clear()
            for identifier, paragraphs in [('source', self.original), ('target', self.revised)]:
                (Path(directory) / f'{identifier}.json').write_text(json.dumps({'pdf_parse': {'body_text': paragraphs, 'back_matter': []}}))
            paper = {**self.edits, 'source_pdf_id': 'source', 'target_pdf_id': 'target'}
            labels = [{'doc_id': 'a', 'comment_id': index, 'positive_edits': ids, 'negative_edits': []} for index, ids in enumerate([[1], [], [99]])]
            comments = {('a', index): {'comment': 'Please explain the method.'} for index in range(3)}
            valid, rejected = namespace['prepare_split']('dev', labels, comments, {('a',): paper})
            self.assertEqual([record['edit_type'] for record in valid], ['insertion', 'no_aligned_edit'])
            self.assertEqual(len(rejected), 1)
            self.assertEqual(valid[0]['source_text'], '')
            self.assertEqual(valid[0]['manuscript_paragraphs'], ['Original zero.', 'Original one.'])
            self.assertNotIn('Revised zero.', valid[0]['manuscript_text'])


if __name__ == '__main__':
    unittest.main()
