# luminous

日本語を扱える小規模な言語モデルを、基礎から研究・実装するためのプロジェクトです。

## 現在の段階

**Milestone 1: 最初のTransformer**
- UTF-8バイト単位のトークナイザー
- Decoder-only Transformer（GPT型）の実装
- 因果的Self-Attention、位置埋め込み、Feed-Forward層
- 次トークン予測用の損失計算と文章生成
- pytestによる基本テスト

## モデル構成

現在の初期設定は小規模な実験用です。

| 設定 | 初期値 |
|---|---:|
| 語彙数 | 256（UTF-8バイト） |
| コンテキスト長 | 128 |
| Transformer層数 | 2 |
| Attentionヘッド数 | 2 |
| 埋め込み次元 | 64 |

この設定は仕組みを検証するためのもので、高い日本語性能を持つ完成モデルではありません。

## 開発方針

- まずは仕組みを理解できる小さなモデルから作る
- 既存の学習済みLLMや外部AI APIに依存せず、モデルの構造・学習処理を段階的に実装する
- 開発環境と計算資源は無料枠を優先する
- 学習データの利用条件・著作権を確認する

## 現実的な目標設定

ChatGPT・Claude・Gemini級の性能を、個人の無料環境だけで一から学習して実現することはできません。このプロジェクトでは、まず小規模な言語モデルの原理を実装・検証し、段階的に機能を拡張します。

## 開発環境

- Python 3.10以上
- PyTorch 2.2以上
- 開発依存関係: pytest

## セットアップ

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -e ".[dev]"
pytest
```

## ディレクトリ構成

```text
src/luminous/
  tokenizer.py   UTF-8バイトトークナイザー
  model.py       Decoder-only Transformer
tests/
  test_tokenizer.py
  test_model.py
.github/workflows/
  tests.yml      GitHub Actionsの自動テスト
```

## ロードマップ

1. [完了] 開発基盤とトークナイザー
2. [完了] 小規模Transformerモデルの初版
3. 学習データ処理と学習ループ
4. 文章生成・評価処理の改善
5. 日本語データの整備と安全性評価
6. モデルの拡張と性能改善
