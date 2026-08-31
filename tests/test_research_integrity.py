"""Regression tests for the hackathon threat-research evidence contract."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LANDSCAPE = ROOT / "genai_payment_fraud_landscape.md"


def _text() -> str:
    return LANDSCAPE.read_text(encoding="utf-8")


def test_catalog_has_exactly_40_numbered_vectors() -> None:
    vectors = re.findall(r"^### (\d+)\.(\d+)\s+", _text(), flags=re.MULTILINE)
    assert len(vectors) == 40
    assert "40+" not in _text()


def test_evidence_register_covers_every_vector_once() -> None:
    register = _text().split("## 12. Evidence, Confidence & Applicability Register", 1)[1]
    register = register.split("## 13. Numbered References", 1)[0]
    rows = re.findall(
        r"^\|\s*(\d+)\s*\|.*?\|\s*\*\*(Observed|Emerging|Plausible|Speculative)\*\*\s*\|",
        register,
        flags=re.MULTILINE,
    )
    assert [int(number) for number, _ in rows] == list(range(1, 41))
    counts = {label: sum(value == label for _, value in rows) for label in {
        "Observed", "Emerging", "Plausible", "Speculative"
    }}
    assert counts == {"Observed": 7, "Emerging": 20, "Plausible": 12, "Speculative": 1}


def test_all_numbered_citations_resolve_to_references() -> None:
    text = _text()
    cited = {int(value) for value in re.findall(r"\[\d+\]\(#ref-(\d+)\)", text)}
    defined = {int(value) for value in re.findall(r'<a id="ref-(\d+)"></a>', text)}
    assert cited == defined == set(range(1, 25))


def test_quantitative_money_claims_have_inline_citations() -> None:
    claims = _text().split("## 13. Numbered References", 1)[0]
    money_lines = [line for line in claims.splitlines() if re.search(r"(?:US|HK)?\$\d", line)]
    assert money_lines
    assert all(re.search(r"\[\d+\]\(#ref-\d+\)", line) for line in money_lines)


def test_retracted_unsupported_claims_do_not_return() -> None:
    text = _text().lower()
    for claim in ("188%", "$26.6 billion", "4x more profitable", "$17 billion", "$6.7 billion"):
        assert claim not in text

