from datetime import datetime, timedelta, timezone

import pytest

from luminous.evidence import ClaimRecord, SourceRecord, review_claims, validate_source


NOW = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)


def source(**changes):
    values = {
        "id": "src-1",
        "title": "Official statistics",
        "url": "https://example.gov/data",
        "publisher": "Example agency",
        "accessed_at": NOW,
        "published_at": NOW - timedelta(days=10),
        "source_type": "government",
        "is_primary": True,
    }
    values.update(changes)
    return SourceRecord(**values)


def test_fact_with_registered_source_is_traceable_not_proven():
    report = review_claims(
        [ClaimRecord("c1", "A measurable claim", "fact", ("src-1",))],
        [source()],
        as_of=NOW,
    )
    assert report.reviews[0].traceability == "traceable"
    assert report.reviews[0].freshness == "recent"
    assert "真偽を証明しません" in report.limitations[0]


def test_missing_source_and_assumptions_are_reported():
    report = review_claims(
        [ClaimRecord("c1", "A forecast", "forecast", ("missing",))],
        [],
        as_of=NOW,
    )
    assert report.reviews[0].traceability == "incomplete"
    assert any("出典ID" in warning for warning in report.reviews[0].warnings)
    assert any("前提条件" in warning for warning in report.reviews[0].warnings)


def test_old_source_is_marked_for_recheck():
    report = review_claims(
        [ClaimRecord("c1", "A fact", "fact", ("src-1",))],
        [source(published_at=NOW - timedelta(days=400))],
        as_of=NOW,
        freshness_days=90,
    )
    assert report.reviews[0].freshness == "recheck"


def test_undated_source_is_not_called_recent():
    report = review_claims(
        [ClaimRecord("c1", "A fact", "fact", ("src-1",))],
        [source(published_at=None)],
        as_of=NOW,
    )
    assert report.reviews[0].freshness == "undated"


def test_source_requires_https_and_timezone():
    with pytest.raises(ValueError):
        validate_source(source(url="http://example.gov/data"))
    with pytest.raises(ValueError):
        validate_source(source(accessed_at=datetime(2026, 12, 20)))


def test_duplicate_ids_and_invalid_freshness_are_rejected():
    claim = ClaimRecord("c1", "A fact", "fact", ("src-1",))
    with pytest.raises(ValueError):
        review_claims([claim, claim], [source()], as_of=NOW)
    with pytest.raises(ValueError):
        review_claims([], [], freshness_days=-1, as_of=NOW)


def test_opinion_can_be_marked_not_required():
    report = review_claims(
        [ClaimRecord("c1", "A preference", "opinion")],
        [],
        as_of=NOW,
    )
    assert report.reviews[0].traceability == "not_required"


def test_one_source_is_not_described_as_independently_verified():
    report = review_claims(
        [ClaimRecord("c1", "A factual claim", "fact", ("src-1",))],
        [source()],
        as_of=NOW,
    )
    review = report.reviews[0]
    assert review.publisher_count == 1
    assert review.primary_source_count == 1
    assert any("独立した裏付けは確認されていません" in warning for warning in review.warnings)


def test_multiple_publishers_are_not_assumed_to_be_independent():
    report = review_claims(
        [ClaimRecord("c1", "A factual claim", "fact", ("src-1", "src-2"))],
        [source(), source(id="src-2", publisher="Another publisher", is_primary=False)],
        as_of=NOW,
    )
    review = report.reviews[0]
    assert review.publisher_count == 2
    assert review.primary_source_count == 1
    assert any("独立性" in warning for warning in review.warnings)


def test_same_publisher_sources_are_not_counted_as_independent():
    report = review_claims(
        [ClaimRecord("c1", "A factual claim", "fact", ("src-1", "src-2"))],
        [source(), source(id="src-2", title="Second item")],
        as_of=NOW,
    )
    review = report.reviews[0]
    assert review.publisher_count == 1
    assert any("同一発行元" in warning for warning in review.warnings)
