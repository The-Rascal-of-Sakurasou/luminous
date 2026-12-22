"""Evidence provenance and claim-traceability utilities.

This module records where claims came from. Traceability is not proof of truth:
source quality, interpretation, and factual correctness still require review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal
from urllib.parse import urlparse

ClaimKind = Literal["fact", "inference", "forecast", "opinion", "unknown"]


@dataclass(frozen=True)
class SourceRecord:
    id: str
    title: str
    url: str
    publisher: str
    accessed_at: datetime
    published_at: datetime | None = None
    source_type: str = "unspecified"
    is_primary: bool = False


@dataclass(frozen=True)
class ClaimRecord:
    id: str
    statement: str
    kind: ClaimKind
    source_ids: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimReview:
    claim_id: str
    traceability: Literal["traceable", "incomplete", "not_required"]
    source_ids: tuple[str, ...]
    freshness: Literal["recent", "recheck", "undated", "not_applicable"]
    publisher_count: int
    primary_source_count: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceReport:
    reviews: tuple[ClaimReview, ...]
    source_count: int
    claim_count: int
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly report."""
        return asdict(self)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("datetime values must include a timezone")
    return value.astimezone(timezone.utc)


def validate_source(source: SourceRecord) -> None:
    """Reject incomplete or unsafe source metadata."""
    if not source.id.strip() or not source.title.strip() or not source.publisher.strip():
        raise ValueError("source id, title, and publisher are required")
    parsed = urlparse(source.url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("source URL must be an absolute HTTPS URL")
    _utc(source.accessed_at)
    if source.published_at is not None:
        _utc(source.published_at)


def review_claims(
    claims: tuple[ClaimRecord, ...] | list[ClaimRecord],
    sources: tuple[SourceRecord, ...] | list[SourceRecord],
    *,
    as_of: datetime | None = None,
    freshness_days: int = 365,
) -> EvidenceReport:
    """Check provenance completeness and source age without judging truth.

    A 'traceable' result means only that source references are present and valid.
    It does not mean the claim has been proven or independently corroborated.
    """
    if freshness_days < 0:
        raise ValueError("freshness_days must be non-negative")
    now = _utc(as_of or datetime.now(timezone.utc))
    source_map: dict[str, SourceRecord] = {}
    for source in sources:
        validate_source(source)
        if source.id in source_map:
            raise ValueError(f"duplicate source id: {source.id}")
        source_map[source.id] = source

    claim_ids: set[str] = set()
    reviews: list[ClaimReview] = []
    valid_kinds = {"fact", "inference", "forecast", "opinion", "unknown"}
    for claim in claims:
        if not claim.id.strip() or not claim.statement.strip():
            raise ValueError("claim id and statement are required")
        if claim.id in claim_ids:
            raise ValueError(f"duplicate claim id: {claim.id}")
        claim_ids.add(claim.id)
        if claim.kind not in valid_kinds:
            raise ValueError(f"unsupported claim kind: {claim.kind}")

        warnings: list[str] = []
        resolved = [source_map[sid] for sid in claim.source_ids if sid in source_map]
        missing = [sid for sid in claim.source_ids if sid not in source_map]
        if missing:
            warnings.append("登録されていない出典ID: " + ", ".join(missing))
        if claim.kind in {"fact", "inference"} and not claim.source_ids:
            warnings.append("事実・推論の根拠となる出典が登録されていません")
        if claim.kind in {"inference", "forecast"} and not claim.assumptions:
            warnings.append("推論・予測の前提条件が記録されていません")
        if claim.kind == "unknown":
            warnings.append("主張の種類が未分類です")

        # Publisher diversity is a transparency signal, not proof of independence.
        publisher_count = len({s.publisher.strip().casefold() for s in resolved})
        primary_source_count = sum(1 for s in resolved if s.is_primary)
        if claim.kind in {"fact", "inference", "forecast"}:
            if len(resolved) == 1:
                warnings.append("出典は1件のみです。独立した裏付けは確認されていません")
            elif publisher_count > 1:
                warnings.append("複数の発行元が登録されていますが、情報源の独立性と主張への直接対応は未検証です")
            elif len(resolved) > 1:
                warnings.append("複数の出典が同一発行元です。独立した裏付けとはみなせません")
            if resolved and primary_source_count == 0:
                warnings.append("一次資料として登録された出典がありません")

        dated = [s for s in resolved if s.published_at is not None]
        if resolved and not dated:
            freshness: Literal["recent", "recheck", "undated", "not_applicable"] = "undated"
            warnings.append("出典の公開日が不明です")
        elif dated:
            newest = max(_utc(s.published_at) for s in dated if s.published_at is not None)
            age = now - newest
            if age < timedelta(0):
                freshness = "recheck"
                warnings.append("出典の公開日が確認日時より未来です")
            elif age > timedelta(days=freshness_days):
                freshness = "recheck"
                warnings.append("出典が設定した鮮度基準より古いため再確認が必要です")
            else:
                freshness = "recent"
        else:
            freshness = "not_applicable"

        incomplete = bool(missing) or (
            claim.kind in {"fact", "inference"} and not claim.source_ids
        ) or (claim.kind in {"inference", "forecast"} and not claim.assumptions)
        traceability: Literal["traceable", "incomplete", "not_required"]
        if claim.kind in {"opinion", "unknown"} and not claim.source_ids:
            traceability = "not_required" if claim.kind == "opinion" else "incomplete"
        else:
            traceability = "incomplete" if incomplete else "traceable"
        reviews.append(ClaimReview(
            claim_id=claim.id,
            traceability=traceability,
            source_ids=tuple(s.id for s in resolved),
            freshness=freshness,
            publisher_count=publisher_count,
            primary_source_count=primary_source_count,
            warnings=tuple(warnings),
        ))

    return EvidenceReport(
        reviews=tuple(reviews),
        source_count=len(source_map),
        claim_count=len(claim_ids),
        limitations=(
            "出典の登録と鮮度の確認は、主張の真偽を証明しません。",
            "出典の信頼性・独立性・文脈・引用箇所は人または別工程で確認する必要があります。",
            "鮮度基準は分野ごとに設定してください。法律・医療・市場情報などは短い基準が必要な場合があります。",
        ),
    )
