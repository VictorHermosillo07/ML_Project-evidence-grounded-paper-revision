import unittest
from quote_verification import verify_quotations


class QuotationTests(unittest.TestCase):
    def test_exact_normalized_quote(self):
        result = verify_quotations({'feedback':'Evidence: “We use 5000 samples.”',
                                   'evidence':[{'paragraph_id':7,'text':'We use   5000 samples. More context.'}]})
        self.assertEqual(result[0]['matched_paragraph_ids'], [7])

    def test_changed_number_is_not_accepted(self):
        result = verify_quotations({'feedback':'Evidence: "We use 5505 samples."',
                                   'evidence':[{'paragraph_id':7,'text':'We use 5000 samples.'}]})
        self.assertEqual(result[0]['status'], 'not_found_in_context')

    def test_no_quotation_is_not_perfect_score(self):
        self.assertEqual(verify_quotations({'feedback':'No quoted evidence.', 'evidence':[]}), [])
