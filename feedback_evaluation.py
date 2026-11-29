"""Lightweight checks for saved feedback; these do not establish factual accuracy."""
import re
from collections import defaultdict
from quote_verification import verify_quotations

EVALUATOR_VERSION = "rules_v4"
CITATION_PATTERN = r"\bParagraph\s+(\d+)\b"


def usable_evidence(text):
    """Reject empty excerpts and extraction placeholders, not short real sentences."""
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and not set(words) <= {"equation", "table", "figure", "image", "formula"}


def citation_ids(text):
    return {int(number) for number in re.findall(CITATION_PATTERN, text)}


def check_feedback_format(feedback, supplied_ids):
    headings = ("Evidence", "Missing context", "Suggested revision")
    matches = list(re.finditer(r"(?m)^[ \t]*(?:\*\*)?(Evidence|Missing context|Suggested revision)(?:\*\*)?:(?:\*\*)?[ \t]*", feedback))
    sections = {match.group(1): feedback[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(feedback)].strip()
                for i, match in enumerate(matches)}
    cited = citation_ids(feedback)
    issues = []
    if tuple(match.group(1) for match in matches) != headings:
        issues.append("heading_format")
    if any(not sections.get(heading) for heading in headings):
        issues.append("missing_section_content")
    if any(feedback[max(0, match.start() - 1):match.end() + 1] != f"[{match.group(0)}]"
           for match in re.finditer(CITATION_PATTERN, feedback)):
        issues.append("citation_style")
    return {"cited_paragraph_ids": sorted(cited), "unknown_citation_ids": sorted(cited - supplied_ids),
            "has_citation": bool(cited), "evidence_has_citation": bool(citation_ids(sections.get("Evidence", ""))),
            "format_issues": issues}


def evaluate_response(response):
    evidence = response["evidence"]
    usable_ids = {item["paragraph_id"] for item in evidence if usable_evidence(item["text"])}
    checks = check_feedback_format(response["feedback"], {item["paragraph_id"] for item in evidence})
    warnings = []
    if not response["feedback"].strip():
        warnings.append("empty_response")
    if not usable_ids:
        warnings.append("no_usable_evidence")
    elif not checks["evidence_has_citation"]:
        warnings.append("no_evidence_reference")
    if checks["unknown_citation_ids"]:
        warnings.append("unknown_citation_id")
    if set(checks["cited_paragraph_ids"]) & ({item["paragraph_id"] for item in evidence} - usable_ids):
        warnings.append("placeholder_citation")
    if re.search(r"(?im)^\s*(?:Reviewer comment:|Original-paper excerpts:|[\"\']?user[\"\']?\s*$)", response["feedback"]):
        warnings.append("prompt_echo")
    if re.search(r"(.)\1{19,}", response["feedback"]):
        warnings.append("repetitive_output")
    if response.get("reached_output_limit", False):
        warnings.append("output_limit")
    return {**response, **checks, "quote_checks": verify_quotations(response), "warnings": warnings, "evaluator_version": EVALUATOR_VERSION,
            "factual_accuracy": "not_evaluated"}


def select_responses(responses):
    """Rank observable problems, preserve ties, and never endorse two flawed options."""
    groups = defaultdict(list)
    for response in responses:
        groups[(response["doc_id"], response["comment_id"])].append(evaluate_response(response))
    selections = []
    for (doc_id, comment_id), candidates in groups.items():
        if len(candidates) == 1:
            status, selected, reason = "single_available", candidates, "Only one response is available; keep its warnings visible."
        else:
            clean = [r for r in candidates if not r["warnings"] and not r["format_issues"]]
            if len(clean) == 1:
                status, selected, reason = "recommended_by_checks", clean, "Only this response passes the automatic checks."
            elif len(clean) > 1:
                status, selected, reason = "tie", clean, "Multiple responses pass; the checks cannot distinguish their accuracy."
            else:
                status, selected, reason = "needs_review", candidates, "Every response has issues; no recommendation is made."
        selections.append({"doc_id": doc_id, "comment_id": comment_id, "status": status,
                           "display_models": [r["model"] for r in selected], "reason": reason,
                           "factual_accuracy": "not_evaluated", "evaluator_version": EVALUATOR_VERSION,
                           "responses": candidates})
    return selections
