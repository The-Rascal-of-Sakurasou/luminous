import pytest

from luminous.council import analyze, format_report


def test_council_returns_separate_specialist_reviews():
    report = analyze("月面基地の電力システムを検討したい")
    assert report.domain == "space"
    assert len(report.findings) == 7
    assert any("質量" in item for item in report.findings[-1].checks)
    assert report.next_steps


def test_finance_question_adds_domain_specific_caution():
    report = analyze("この株式投資を評価したい", domain="auto")
    assert report.domain == "finance"
    assert any("finance" in item for item in report.unresolved_questions)


def test_explicit_domain_overrides_automatic_detection():
    report = analyze("宇宙開発について勉強したい", domain="study")
    assert report.domain == "study"


@pytest.mark.parametrize("question", ["", "   "])
def test_rejects_empty_question(question):
    with pytest.raises(ValueError):
        analyze(question)


def test_rejects_unknown_domain_and_oversized_question():
    with pytest.raises(ValueError):
        analyze("質問", domain="unknown")
    with pytest.raises(ValueError):
        analyze("x" * 12001)


def test_report_can_be_exported_as_dict_and_text():
    report = analyze("実験計画を作りたい", domain="science")
    data = report.to_dict()
    text = format_report(report)
    assert data["domain"] == "science"
    assert "専門レビュー" in text
    assert "制約" in text
