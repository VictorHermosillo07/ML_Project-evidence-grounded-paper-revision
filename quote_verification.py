"""Exact quotation checks inspired by Tui's evidence verification approach.

Checks only text inside double quotation marks (at least four words). A match
shows that wording exists in the supplied context, not that it supports a claim.
Unmatched quotes may be proposed revisions; they require interpretation.
"""
import re
import unicodedata


def normalize_quote(text):
    text = unicodedata.normalize('NFKC', text)
    return ' '.join(text.replace('“', '"').replace('”', '"').replace('’', "'").split()).casefold()


def verify_quotations(response):
    evidence = response['evidence']
    passages = [(item['paragraph_id'], normalize_quote(item['text'])) for item in evidence]
    text = response['feedback'].replace('“', '"').replace('”', '"')
    quotes = list(dict.fromkeys(re.findall(r'"([^"\n]+)"', text)))
    checks = []
    for quote in quotes:
        if len(quote.split()) < 4:
            continue
        normalized = normalize_quote(quote)
        matched_ids = [pid for pid, passage in passages if normalized in passage]
        checks.append({'quote': quote, 'status': 'exact_match' if matched_ids else 'not_found_in_context',
                       'matched_paragraph_ids': matched_ids})
    return checks
