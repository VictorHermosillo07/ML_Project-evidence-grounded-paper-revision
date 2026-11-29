import unittest
from feedback_evaluation import evaluate_response, select_responses, usable_evidence


def response(model="qwen", text=None):
    return {"model": model, "doc_id": "paper", "comment_id": 1,
            "feedback": text or "Evidence: A fact [Paragraph 1]\nMissing context: Unknown.\nSuggested revision: Please clarify.",
            "evidence": [{"paragraph_id": 1, "text": "A real excerpt."}], "reached_output_limit": False}


class FeedbackChecks(unittest.TestCase):
    def test_placeholder(self):
        self.assertFalse(usable_evidence("EQUATION\n EQUATION"))
        self.assertFalse(usable_evidence(""))
        self.assertTrue(usable_evidence("The equation describes training."))

    def test_parentheses_count_as_references(self):
        r = response(); r['feedback'] = r['feedback'].replace('[Paragraph 1]', '(Paragraph 1)')
        checked = evaluate_response(r)
        self.assertTrue(checked['has_citation'])
        self.assertEqual(checked['format_issues'], ['citation_style'])
        self.assertEqual(checked['warnings'], [])

    def test_bold_headings_and_bare_unknown_reference(self):
        r = response(text="**Evidence:** Paragraph 55 states a fact.\n**Missing context:** Unknown.\n**Suggested revision:** Please clarify.")
        checked = evaluate_response(r)
        self.assertEqual(checked['unknown_citation_ids'], [55])
        self.assertEqual(checked['format_issues'], ['citation_style'])
        self.assertIn('unknown_citation_id', checked['warnings'])
        self.assertTrue(checked['evidence_has_citation'])

    def test_bold_heading_colon_outside_and_grouped_references(self):
        r = response(text="**Evidence**: See (Paragraph 1, Paragraph 9).\n**Missing context**: Unknown.\n**Suggested revision**: Please clarify.")
        checked = evaluate_response(r)
        self.assertEqual(checked['cited_paragraph_ids'], [1, 9])
        self.assertEqual(checked['unknown_citation_ids'], [9])
        self.assertNotIn('missing_section_content', checked['format_issues'])

    def test_prompt_echo_and_repetition(self):
        echoed = response(text="Evidence: [Paragraph 1] A fact.\nuser\nReviewer comment: copied input")
        self.assertIn('prompt_echo', evaluate_response(echoed)['warnings'])
        repeated = response(text="Evidence: " + "!" * 30)
        self.assertIn('repetitive_output', evaluate_response(repeated)['warnings'])
        self.assertNotIn('prompt_echo', evaluate_response(response())['warnings'])

    def test_unknown_reference(self):
        r = response(); r['feedback'] = r['feedback'].replace('Paragraph 1', 'Paragraph 9')
        self.assertIn('unknown_citation_id', evaluate_response(r)['warnings'])

    def test_tie_and_recommendation(self):
        a, b = response(), response('phi')
        self.assertEqual(select_responses([a,b])[0]['status'], 'tie')
        b['reached_output_limit'] = True
        self.assertEqual(select_responses([a,b])[0]['display_models'], ['qwen'])
        a['reached_output_limit'] = True
        self.assertEqual(select_responses([a,b])[0]['status'], 'needs_review')

    def test_single_preserves_warnings(self):
        r = response(); r['evidence'] = []
        selected = select_responses([r])[0]
        self.assertEqual(selected['status'], 'single_available')
        self.assertIn('no_usable_evidence', selected['responses'][0]['warnings'])
        self.assertEqual(select_responses([]), [])


if __name__ == '__main__':
    unittest.main()
