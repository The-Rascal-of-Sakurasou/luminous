"""Structured, transparent specialist-review workflow for Luminous.

This module is a deterministic review framework, not a collection of AI models.
It organizes questions into five subject domains and explicit review roles.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

Domain = Literal["science", "society", "human", "learning", "creative"]

@dataclass(frozen=True)
class Finding:
    role: str
    focus: str
    checks: tuple[str, ...]
    questions: tuple[str, ...]

@dataclass(frozen=True)
class CouncilReport:
    question: str
    domain: str
    domains: tuple[str, ...]
    findings: tuple[Finding, ...]
    shared_requirements: tuple[str, ...]
    unresolved_questions: tuple[str, ...]
    next_steps: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable report without losing role structure."""
        return asdict(self)

_DOMAIN_ALIASES = {
    "business": "learning",
    "study": "learning",
    "finance": "society",
    "space": "science",
    "daily": "human",
}

_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "science": (
        "科学", "研究", "実験", "仮説", "物理", "化学", "生物", "数学", "量子",
        "半導体", "技術", "エネルギー", "ai", "人工知能", "プログラミング", "コード",
        "ソフトウェア", "ロボット", "工学", "宇宙", "月面", "火星", "ロケット",
        "衛星", "軌道", "宇宙船", "探査", "発電",
    ),
    "society": (
        "投資", "株", "株価", "銘柄", "金融", "資産", "ポートフォリオ", "為替",
        "金利", "配当", "経済", "市場", "企業", "会社", "経営", "事業", "売上",
        "顧客", "起業", "政治", "法律", "法令", "国際", "外交", "社会", "統計", "税金",
    ),
    "human": (
        "心理", "心理学", "脳科学", "脳", "健康", "睡眠", "食事", "運動", "生活",
        "人間関係", "コミュニケーション", "悩み", "習慣", "安全", "医療",
    ),
    "learning": (
        "勉強", "学習", "試験", "受験", "英語", "宿題", "教育", "学校", "授業",
        "研究計画", "レポート", "文章", "資料", "仕事", "業務", "効率化", "分析",
        "要約", "翻訳",
    ),
    "creative": (
        "アニメ", "映画", "小説", "音楽", "デザイン", "創作", "ゲーム", "趣味",
        "イラスト", "物語", "企画", "漫画", "エンタメ",
    ),
}

_DOMAIN_REVIEWS: dict[str, tuple[str, ...]] = {
    "science": ("確立した知見・仮説・未検証事項を分ける", "単位・前提・測定方法・再現性を確認する", "概念設計と実証済み技術を区別する"),
    "society": ("情報の基準日・出典・定義を揃える", "制度・市場・利害関係者・反対シナリオを確認する", "予測の前提と不確実性、損失可能性を明示する"),
    "human": ("一般情報と個別条件を区別する", "生活上の制約・負担・安全性を確認する", "健康・安全に関する個別判断は適切な専門家や公的情報で確認する"),
    "learning": ("目的・到達目標・現在の理解度を明確にする", "説明・演習・応用で理解を確認する", "成果物や業務の条件・評価基準を明示する"),
    "creative": ("対象者・表現意図・制約を明確にする", "複数案を同じ評価軸で比較する", "試作品への反応を確認して改善する"),
}

_ROLE_CHECKS = {
    "logic": ("論理・前提", ("目的、前提、制約、結論を分ける", "用語と成功条件を定義する"), ("結論を支える前提は何か", "前提が変わると結論はどう変わるか")),
    "quantitative": ("数学・統計", ("数値の単位・期間・母集団を揃える", "計算式と入力値の出典を記録する"), ("どの量を測定すべきか", "誤差や不確実性をどう扱うか")),
    "evidence": ("根拠・情報検証", ("重要な主張ごとに一次資料を対応させる", "情報の公開日・更新日・適用範囲を確認する"), ("どの主張が未確認か", "独立した情報源で照合できるか")),
    "red_team": ("反対意見・反証", ("失敗条件と反例を先に検討する", "代替仮説と見落としを探す"), ("最も強い反対意見は何か", "どの観測結果なら案を棄却するか")),
    "risk": ("リスク・安全", ("影響度・発生可能性・可逆性を分ける", "停止条件と早期警戒指標を定義する"), ("最悪時の影響は何か", "小さく安全に検証できるか")),
    "synthesis": ("統合・意思決定", ("合意点と意見の相違を分けて記録する", "判断基準と重み付けを明示する"), ("不足情報のうち結論を最も変えるものは何か", "次に実施すべき検証は何か")),
}

_RISK_TERMS = {
    "finance": ("投資", "株", "資産", "金融", "借入", "融資", "売買"),
    "health": ("医療", "診断", "薬", "治療", "症状", "健康"),
    "safety": ("安全", "危険", "装置", "実験", "飛行", "爆発"),
    "law": ("法律", "契約", "訴訟", "税金", "税務"),
}

def _canonical_domain(domain: str) -> str:
    return _DOMAIN_ALIASES.get(domain, domain)

def _infer_domains(question: str) -> tuple[str, ...]:
    normalized = question.casefold()
    scores = {
        name: sum(term.casefold() in normalized for term in terms)
        for name, terms in _DOMAIN_TERMS.items()
    }
    ranked = sorted(
        ((name, score) for name, score in scores.items() if score > 0),
        key=lambda item: (-item[1], item[0]),
    )
    if not ranked:
        return ("human",)
    best = ranked[0][1]
    return tuple(name for name, score in ranked if score >= max(1, best - 1))[:3]

def analyze(question: str, domain: str | tuple[str, ...] = "auto") -> CouncilReport:
    """Run deterministic role-based reviews for one or more specialist domains."""
    if not isinstance(question, str):
        raise TypeError("question must be a string")
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    if len(question) > 12000:
        raise ValueError("question must be at most 12000 characters")

    if domain == "auto":
        domains = _infer_domains(question)
    elif isinstance(domain, str):
        domains = (_canonical_domain(domain),)
    elif isinstance(domain, tuple) and domain:
        domains = tuple(dict.fromkeys(_canonical_domain(item) for item in domain))
    else:
        raise ValueError("domain must be 'auto', a domain name, or a non-empty tuple")

    if len(domains) > 3 or any(item not in _DOMAIN_REVIEWS for item in domains):
        raise ValueError(f"unsupported domain selection: {domains!r}")

    findings = [
        Finding(role=name, focus=focus, checks=checks, questions=questions)
        for name, (focus, checks, questions) in _ROLE_CHECKS.items()
    ]
    for selected in domains:
        findings.append(Finding(
            role=f"専門領域レビュー（{selected}）",
            focus="分野固有の条件と検証方法",
            checks=_DOMAIN_REVIEWS[selected],
            questions=("この分野で適用される規格・制度・専門的合意は何か", "実行前に誰が独立確認すべきか"),
        ))

    unresolved = [
        "成功条件・優先順位・利用可能な資源が明示されているか",
        "重要な事実を裏付ける一次資料や実測データがあるか",
        "代替案と失敗条件を同じ評価基準で比較できるか",
    ]
    for category, terms in _RISK_TERMS.items():
        if any(term in question for term in terms):
            unresolved.append(f"{category}に関係する個別条件・最新要件・専門家確認が必要")

    next_steps = (
        "目的・成功条件・制約を短い文章と測定可能な指標にする",
        "結論を左右する主張を列挙し、それぞれに信頼できる根拠を集める",
        "少なくとも二つの代替案と、各案が失敗する条件を記録する",
        "低コストで可逆的な検証から実施し、結果に応じて判断を更新する",
    )
    limitations = (
        "このエンジンは決定論的なチェックリストであり、独立したAIモデルではない",
        "外部検索・最新データ取得・数値計算・専門家による承認は実行していない",
        "提示された質問文だけでは、事実の正しさや唯一の最適解を確定できない",
    )
    return CouncilReport(
        question=question, domain=domains[0], domains=domains, findings=tuple(findings),
        shared_requirements=("目的と制約の明文化", "根拠と主張の対応付け", "反証・リスク・不確実性の明示"),
        unresolved_questions=tuple(unresolved), next_steps=next_steps, limitations=limitations,
    )

def format_report(report: CouncilReport) -> str:
    """Format a compact Japanese plain-text report for CLI or logs."""
    labels = {
        "science": "科学・技術", "society": "社会・経済", "human": "人間・生活",
        "learning": "学習・仕事", "creative": "創作・趣味",
    }
    selected = "・".join(labels[item] for item in report.domains)
    lines = ["# Luminous 評議会レポート", f"領域: {selected}", f"課題: {report.question}", "", "## 専門レビュー"]
    for finding in report.findings:
        lines.append(f"### {finding.role} — {finding.focus}")
        lines.extend(f"- {item}" for item in finding.checks)
        lines.extend(f"? {item}" for item in finding.questions)
    lines.extend(("", "## 共通要件"))
    lines.extend(f"- {item}" for item in report.shared_requirements)
    lines.extend(("", "## 未解決事項"))
    lines.extend(f"- {item}" for item in report.unresolved_questions)
    lines.extend(("", "## 次の検証"))
    lines.extend(f"{index}. {item}" for index, item in enumerate(report.next_steps, start=1))
    lines.extend(("", "## 制約"))
    lines.extend(f"- {item}" for item in report.limitations)
    return "\n".join(lines)
