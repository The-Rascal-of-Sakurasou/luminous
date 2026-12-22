import pytest

from luminous.council import analyze, format_report


def test_council_routes_space_question_to_science_technology():
    report = analyze("月面基地の電力システムを検討したい")
    assert report.domain == "science"
    assert report.domains == ("science",)
    assert len(report.findings) == 7
    assert any("質量" not in item for item in report.findings[-1].checks)
    assert any("実証済み技術" in item for item in report.findings[-1].checks)
    assert report.next_steps


def test_finance_question_routes_to_society_economy_and_adds_caution():
    report = analyze("この株式投資を評価したい", domain="auto")
    assert report.domain == "society"
    assert report.domains == ("society",)
    assert any("finance" in item for item in report.unresolved_questions)


def test_multi_domain_question_selects_relevant_domains():
    report = analyze("半導体企業への投資を経済と技術の両面から評価したい")
    assert "science" in report.domains
    assert "society" in report.domains
    assert len(report.domains) <= 3
    assert len(report.findings) == 6 + len(report.domains)


def test_legacy_domain_names_remain_compatible():
    assert analyze("宇宙開発", domain="space").domains == ("science",)
    assert analyze("勉強", domain="study").domains == ("learning",)
    assert analyze("投資", domain="finance").domains == ("society",)


def test_explicit_domain_overrides_automatic_detection():
    report = analyze("宇宙開発について勉強したい", domain="learning")
    assert report.domains == ("learning",)


def test_tuple_domain_selection_is_supported_and_deduplicated():
    report = analyze("複合課題", domain=("science", "society", "science"))
    assert report.domains == ("science", "society")


@pytest.mark.parametrize("question", ["", "   "])
def test_rejects_empty_question(question):
    with pytest.raises(ValueError):
        analyze(question)


def test_rejects_unknown_domain_and_oversized_question():
    with pytest.raises(ValueError):
        analyze("質問", domain="unknown")
    with pytest.raises(ValueError):
        analyze("質問", domain=("science", "society", "human", "creative"))
    with pytest.raises(ValueError):
        analyze("x" * 12001)


def test_report_can_be_exported_as_dict_and_text():
    report = analyze("実験計画を作りたい", domain="science")
    data = report.to_dict()
    text = format_report(report)
    assert data["domain"] == "science"
    assert data["domains"] == ("science",)
    assert "専門レビュー" in text
    assert "制約" in text
