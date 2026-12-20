# luminous

日本語を扱える小規模な言語モデルを、基礎から研究・実装するためのプロジェクトです。

## 現在の段階

**Milestone 0: 開発基盤**
- Pythonパッケージの基本構成
- UTF-8バイト単位の最小トークナイザー
- 自動テスト

## 開発方針

- まずは仕組みを理解できる小さなモデルから作る
- 既存の学習済みLLMや外部AI APIに依存せず、モデルの構造・学習処理を段階的に実装する
- 開発環境と計算資源は無料枠を優先する
- 学習データの利用条件・著作権を確認する

## 現実的な目標設定

ChatGPT・Claude・Gemini級の性能を、個人の無料環境だけで一から学習して実現することはできません。このプロジェクトでは、まず小規模な言語モデルの原理を実装・検証し、段階的に機能を拡張します。

## 開発環境

- Python 3.10以上
- 開発依存関係: pytest

## セットアップ

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -e ".[dev]"
pytest
```

## ディレクトリ構成

```text
src/luminous/       本体コード
tests/              自動テスト
.github/workflows/  GitHub Actions
```

## ロードマップ

1. 開発基盤とトークナイザー
2. 小規模Transformerモデル
3. 学習・生成処理
4. 評価データと品質評価
5. 日本語データの整備と安全性評価
