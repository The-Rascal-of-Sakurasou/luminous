# Luminous

Luminousは、日本語中心の汎用AIを目指す研究・開発プロジェクトです。公開WebアプリはGitHub Pagesで配信し、対応端末では小型モデルによる推論をブラウザー内で実行します。

## Webアプリの現在の構成

- Webアプリ：`index.html`、`local-ai-worker.js`、`sw.js`
- ローカル推論：WebLLMとQwen2.5 0.5B量子化モデルを使用。質問本文は通常、外部AI推論サーバーへ送信しません。
- 対応端末：WebGPU対応のデスクトップ、スマートフォン、タブレット。端末・OS・ブラウザーによってはWebGPU非対応またはメモリ不足で利用できません。
- モバイル：コンテキスト長と生成トークン数を抑えた軽量設定を使用します。端末の性能や空きメモリはブラウザーから完全には判定できません。
- ローカルモデルの実行時コンテキスト上限：現在の同梱WebLLMモデルでは1,024トークンです。質問・参考資料・専門知識を短く制限し、上限超過時は直近の質問だけに絞って1回だけ再試行します。モデル自体のコンテキスト上限を超えて拡張するものではありません。
- 公開情報検索：有効時は質問に関連する検索語を外部の公開サービスへ送信します。取得資料は未検証の参考情報であり、検索結果だけで正しさを保証しません。
- クラウドAI：Cloudflare Workerのソースはありますが、公開アプリの接続先URLは未設定です。したがって、クラウドAIは現時点で利用できません。
- 翻訳：DeepL APIをアプリ内で使うには、APIキーを安全に保持するバックエンドが必要です。未設定時はDeepL公式ページを利用します。
- データ：会話履歴・プロジェクト・設定は原則として利用中のブラウザー内に保存されます。ブラウザーのデータ消去や端末変更に備え、バックアップ機能を利用してください。

ローカルモデルは小型のため、回答品質・長文処理・最新情報の正確性は大規模クラウドAIに及ばない場合があります。独立した複数モデルによる検証を実施したとは主張しません。

日本語を扱える小規模な言語モデルを、基礎から研究・実装するためのプロジェクトです。

## 製品方針

- 一般的で自然な対話スタイルを採用し、特定の人格・キャラクターを押し付けない。
- 空でない入力には可能な範囲で必ず応答する。意図が不明な場合は、決めつけずに受け取ったことを伝えて確認する。
- 目標はChatGPT・Gemini・Claudeを超えること。使いやすさ・回答精度・速度を最優先し、比較試験なしに優位性を主張しない。
- 翻訳エンジンはDeepLを使用する。DeepL APIキーはブラウザーに置かず、サーバー側プロキシ経由でのみ利用する。

## 現在の実装

- UTF-8バイト単位の基礎トークナイザー（256トークン）
- 日本語・多言語テキスト向けの学習可能なByte-level BPEトークナイザー
- Decoder-only Transformer（GPT型）
- 因果的Self-Attention、位置埋め込み、Feed-Forward層
- 次トークン予測用の損失計算と文章生成
- 学習・検証データの分割
- AdamWによる学習、勾配蓄積、勾配クリッピング、損失評価
- Optimizerと乱数状態を含む再開可能なチェックポイント（原子的保存）
- pytestによる自動テスト（GitHub Actionsで実行）

## セットアップ

Python 3.10以上を用意し、リポジトリのルートで実行します。

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## 学習の実行

利用許諾を確認したUTF-8テキストファイルを用意し、次のように実行します。

```bash
python -m luminous.train --text data.txt --steps 1000
```

主なオプション:

- `--output`: チェックポイントの保存先（既定値: `checkpoints/luminous.pt`）
- `--steps`: 学習の最終ステップ数（再開時は追加ステップ数ではなく、到達したい合計ステップ数）
- `--resume`: `--output` のチェックポイントからモデル・Optimizer・乱数状態を復元
- `--train-split`: 学習用データの割合（既定値: 0.9）
- `--batch-size`: 1回のマイクロバッチのサイズ
- `--gradient-accumulation-steps`: 勾配を蓄積するマイクロバッチ数（実効バッチサイズは両者の積）
- `--block-size`: コンテキスト長
- `--layers`: Transformer層数
- `--heads`: Attentionヘッド数
- `--embedding-size`: 埋め込み次元
- `--learning-rate` / `--weight-decay`: AdamWの学習率と重み減衰
- `--gradient-clip`: 勾配ノルムの上限
- `--eval-interval` / `--eval-batches`: 評価頻度と評価バッチ数
- `--seed`: 再現性確認用の乱数シード
- `--device`: `cpu`、`cuda`、`mps`

BPEトークナイザーをコーパスから学習して使う場合:

```bash
python -m luminous.train --text data.txt --train-bpe --vocab-size 2048 --tokenizer-output tokenizers/luminous-bpe.json
```

学習済みトークナイザーを再利用する場合:

```bash
python -m luminous.train --text data.txt --tokenizer tokenizers/luminous-bpe.json
```

BPEは日本語のUTF-8バイト列から頻出する部分列を学習し、同じ文章をより少ないトークンで表現できるようにします。BPE語彙には `<|system|>`、`<|user|>`、`<|assistant|>`、`<|end|>` の専用トークンも含まれます。`--vocab-size` は通常のバイト・部分列語彙数で、専用トークン4個は別に追加されます。学習CLIはBPEの規則を学習用テキストだけから作り、検証用テキストを語彙学習に混ぜないように分離して符号化します。チェックポイントにはトークナイザーの指紋とデータ分割位置も保存し、異なるトークナイザーやデータ分割での誤った再開を防ぎます。トークナイザーの改善だけでモデルが知識を得たり、回答品質が自動的に上がったりするわけではありません。モデル学習時と生成時には、必ず同じトークナイザーを使用してください。

学習は評価タイミングごとに最新チェックポイントを保存します。中断後は同じデータ、モデル設定、トークナイザーを指定して再開できます:

```bash
python -m luminous.train --text data.txt --steps 2000 --resume --output checkpoints/luminous.pt
```

`--steps 2000` は合計2,000ステップまで進める指定です。チェックポイントが1,000ステップなら、残り1,000ステップを学習します。再開時は学習データ、分割、トークナイザー、モデル構造、主要な学習設定を一致させてください。保存されるファイルは最良モデルではなく、再開用の最新モデルです。

メモリが限られる環境では、`--batch-size 2 --gradient-accumulation-steps 8` のように設定すると、マイクロバッチ2件ずつ勾配を蓄積して実効バッチサイズ16相当で更新できます。これは一度に大きなバッチを載せる方法よりメモリ使用量を抑えられますが、処理時間は増えます。

初期値はCPUで動かす小規模実験向けです。データが少ない場合や学習ステップが少ない場合、自然な文章を生成できるとは限りません。



## 学習済みモデルから文章を生成

バイト単位トークナイザーで学習したモデル:

```bash
python -m luminous.generate --checkpoint checkpoints/luminous.pt --prompt "人工知能とは" --chat
```

BPEトークナイザーで学習したモデルは、学習時と同じJSONを指定します:

```bash
python -m luminous.generate --checkpoint checkpoints/luminous.pt --tokenizer tokenizers/luminous-bpe.json --prompt "人工知能とは" --chat --max-new-tokens 120
```

`--chat` を付けると、system/user/assistantの会話形式で入力します。この形式のデータで学習したモデル向けです。生成時は `<|end|>` が出力された時点で停止し、終端マーカーを表示から除きます。通常の文章継続を試す場合は `--chat` を外します。生成CLIはチェックポイントの語彙数に加え、トークナイザーの指紋も照合します。同じ語彙数でも異なるマージ規則なら実行を停止します。小規模モデルでは不自然な文章が出る場合があります。生成機能が動くことと、高い日本語能力があることは別です。


## 学習済みモデルの評価

学習に使っていない文章を評価用ファイルとして用意します:

```bash
python -m luminous.evaluate --checkpoint checkpoints/luminous.pt --text heldout.txt
```

BPEの場合:

```bash
python -m luminous.evaluate --checkpoint checkpoints/luminous.pt --tokenizer tokenizers/luminous-bpe.json --text heldout.txt
```

評価では、各トークンについて直前の最大コンテキスト長を使い、次トークン予測の平均損失（NLL）とPerplexityを算出します。正確なコンテキストを使うため、現在はトークンごとに推論する低速な方式です。モデルを比較するときは、同じ評価文章・同じトークナイザーを使ってください。Perplexityは文章の予測しやすさを測る指標であり、事実の正しさや会話能力を直接示すものではありません。

## 自然な対話に向けた実装

- `src/luminous/dialogue.py` は、system/user/assistant の会話を一貫した形式に整えます。
- `LuminousLanguageModel.generate()` は temperature、top-k、top-p、repetition penalty を利用できます。
- 会話形式のデータを学習させることで、単なる文章の続きではなく、発話の役割を区別する学習を試せます。

使用例:

```python
from luminous.dialogue import format_conversation

prompt = format_conversation([
    {"role": "system", "content": "正確で自然な日本語で回答してください。"},
    {"role": "user", "content": "量子コンピューターを簡単に説明して。"},
], include_open_assistant=True)
```

生成時の `top_p` や `repetition_penalty` は出力の傾向を調整する仕組みであり、それだけで自然さや正確さが保証されるわけではありません。現行のバイト単位トークナイザーと小規模モデルでは、自然な日本語会話の品質はまだ限定的です。自然さを本格的に改善するには、日本語の高品質な対話データ、より適切なトークナイザー、十分な学習量、継続的な人手評価が必要です。

## 現在のモデル設定

| 設定 | 初期値 |
|---|---:|
| 語彙数 | 256（UTF-8バイト） |
| コンテキスト長 | 128 |
| Transformer層数 | 2 |
| Attentionヘッド数 | 2 |
| 埋め込み次元 | 64 |

## 開発方針と制約

- まずは仕組みを理解できる小さなモデルから作る
- 独自モデル研究では、モデル構造・トークナイザー・学習処理を段階的に実装する
- Webアプリの推論は利用者の端末内で完結させ、外部AI推論サーバーに依存しない
- 無料の開発環境と計算資源を優先する
- 学習データは自作、パブリックドメイン、または利用目的に合った許諾があるものに限定し、出典とライセンスを記録する

ChatGPT・Claude・Gemini級の性能を、個人の無料環境だけで一から学習して実現することはできません。このプロジェクトでは、小規模モデルの原理を実装・検証し、データ品質、評価、学習安定性を段階的に改善します。

## ロードマップ

1. [完了] 開発基盤とトークナイザー
2. [完了] 小規模Transformerモデルの初版
3. [一部完了] 学習ループ・評価・再開可能なチェックポイント
4. [一部完了] Byte-level BPEトークナイザーと学習CLIへの接続
5. [一部完了] 学習済みモデルからの文章生成CLIとトークナイザー整合性検証
6. 再現可能な日本語ベンチマークの整備
7. 学習データの品質・利用許諾・安全性の検証
8. モデルの拡張と性能改善


## Experimental image-generation branch

The repository now also contains an independent, unconditional image-generation research baseline:

- `src/luminous/image_model.py`: timestep-conditioned convolutional U-Net that predicts noise
- `src/luminous/diffusion.py`: DDPM forward noising, denoising loss, and sampling loop
- `tests/test_image_generation.py`: shape, loss, and sampling tests

This is **not yet prompt-to-image generation**. It does not understand text prompts and will not produce useful images until trained on a suitable, permitted image dataset. The first stage is intentionally unconditional so that the diffusion mechanics can be tested separately. Text conditioning and a shared multimodal interface are later milestones.

For the current image model, image dimensions must be divisible by 4 and training images should be normalized to the range [-1, 1].

## Local browser inference (no AI server)

The web application uses WebLLM with the compact `Qwen2.5-0.5B-Instruct` model (q4f32 on Intel GPUs and q4f16 on supported non-Intel GPUs). Inference runs in the user's browser on the local device through WebGPU. The application does not send prompts to an AI inference server and has no AI server URL or API-key setting.

- The first model setup requires an internet connection to load the WebLLM runtime and download the Qwen2.5 0.5B model files. There is no larger-model fallback, avoiding extra model downloads. A preconnect hint reduces connection setup delay to the runtime CDN. Cached model files are reused when the browser storage remains available.
- Model weights are cached by the browser/runtime where supported. Browser storage may be cleared or evicted; offline availability after a restart is therefore not guaranteed on every device.
- Once the model is loaded, inference is performed on-device. A supported WebGPU browser and sufficient device memory are required.
- Devices without WebGPU cannot run this model in the current web app. There is intentionally no remote AI fallback.
- The default model is a compact 0.5B-parameter model, not a frontier-scale system. Smaller size reduces download and memory requirements but also limits Japanese reasoning and complex-task performance. Its Japanese reasoning, factual reliability, and speed vary by device and task.
- Each answer is generated by one local model in a single inference pass. Format checks and a short limitations note do not constitute independent review or multi-model verification.

The WebLLM JavaScript runtime is loaded from a public package CDN and model artifacts are obtained on first setup. This is distribution of software/model files, not remote inference: prompts are processed locally after loading. The GitHub Pages host serves static app files only.

## Web application prototype

The repository root now includes `index.html`, the GitHub Pages entry point for the Japanese Luminous workspace.

- Responsive workspace UI for general problem-solving and conversation history
- One local-model answer per request, with bounded recent-turn context
- Five specialist domains: science & technology, society & economy, human life, learning & work, and creativity & hobbies
- Each specialist receives a compact, curated starter-knowledge pack of durable concepts and domain-specific reasoning checklists; only the selected domains are injected into the prompt to limit context size and device load.
- Automatic selection of every relevant domain for cross-disciplinary questions; no fixed collaboration-count limit
- Optional public-source discovery with selected source snippets and a reference list

### Implementation status

The browser UI uses WebLLM and the compact `Qwen2.5-0.5B-Instruct` model for local inference. The AI request is processed on the user's device through WebGPU; no AI inference endpoint, API key, or remote fallback is configured. The Python/PyTorch model remains a separate research implementation and is not yet connected to the browser UI.

The app uses the 0.5B Qwen2.5 model to reduce initial download, memory use, and model initialization time. Intel GPU devices use the q4f32 build for compatibility; other supported devices may use q4f16 when shader-f16 is available. Actual download size and runtime memory depend on the selected build, browser, context, and device. See the [official WebLLM model catalogue](https://webllm.mlc.ai/models/) and [WebLLM project](https://github.com/mlc-ai/web-llm).

## Cross-device and installable web app

The GitHub Pages interface is responsive for desktop, tablet, and mobile layouts. The mobile layout keeps the main navigation available as a horizontally scrollable touch-friendly strip. The page also includes safe-area spacing, visible keyboard focus, and reduced-motion support.

The repository includes:
- `manifest.webmanifest` for installable PWA metadata
- `sw.js` for caching the static app shell, local AI worker, and WebLLM runtime for repeat/offline visits
- `icon.svg` for the app icon

PWA installation prompts and offline behavior depend on the browser and operating system. This does not provide native-app features on every device. The interface remains hosted as a static site. AI inference runs in the browser; the site does not require a separate AI server.

### Local analysis history

The browser UI stores up to 40 recent analysis prompts and their generated prototype report in the current browser's localStorage. Users can reopen an entry or export the history as JSON. The data is local to that browser profile and is not synchronized across devices; clearing site data or changing browsers can remove access to it. The history UI remains accessible on mobile through a horizontal strip.

## Retrieval-based learning from prior conversations

When a new question has sufficient keyword overlap, the browser searches user-authored messages in other saved conversations and may pass up to two relevant excerpts to the local or cloud response path. These excerpts are labelled as the user's prior statements, not verified facts. Existing conversation history is not modified. This is retrieval-augmented memory, not model-weight training or automatic validation of user claims. The feature uses the same browser-local history store, so it is not synchronized across devices and is lost if that local data is cleared.

## Structured specialist council engine

`src/luminous/council.py` adds a deterministic, auditable review workflow that can be reused independently of the web page:

```python
from luminous.council import analyze, format_report

report = analyze("半導体企業への投資を技術と経済の両面から評価したい", domain="auto")
print(format_report(report))
```

The report contains six shared review roles (logic, quantitative checks, evidence, red-team critique, risk, and synthesis), plus one domain-specific review for each of up to three selected domains. The five domains are science & technology, society & economy, human life, learning & work, and creativity & hobbies. Legacy domain names are mapped to their new categories for compatibility. `CouncilReport.to_dict()` provides a JSON-serializable structure.

**Important:** these are deterministic checklists, not independent AI agents or model-generated findings. No web research, live data, or expert validation is performed. The engine is an orchestration and reporting foundation; model adapters and evidence retrieval must be added and evaluated separately.
## Evidence provenance and claim review

Claim reviews report the number of distinct publishers and sources marked as primary. These are transparency signals only: publisher diversity does not establish independence, and a traceable source does not prove that the cited passage supports the claim.

`src/luminous/evidence.py` provides a reusable evidence ledger for recording source metadata and checking whether claims are traceable:

- Claims are classified as fact, inference, forecast, opinion, or unknown.
- Each source records its title, publisher, HTTPS URL, access time, optional publication time, and whether it is a primary source.
- Missing source IDs and missing assumptions are surfaced as warnings.
- Publication dates can be checked against a configurable freshness window.
- The report explicitly distinguishes traceability from truth: a registered source does not prove a claim.

Example:

```python
from datetime import datetime, timezone
from luminous.evidence import ClaimRecord, SourceRecord, review_claims

now = datetime.now(timezone.utc)
sources = [
    SourceRecord(
        id="official-1",
        title="Official report",
        url="https://example.gov/report",
        publisher="Example agency",
        accessed_at=now,
        is_primary=True,
    )
]
claims = [
    ClaimRecord(
        id="claim-1",
        statement="A statement that needs checking",
        kind="fact",
        source_ids=("official-1",),
    )
]
report = review_claims(claims, sources, as_of=now)
print(report.to_dict())
```

This module is a Python foundation and is not yet connected to the GitHub Pages browser interface. It checks source registration, dates, publisher diversity, and primary-source metadata, but does not prove a claim or source independence. Source quality, context, and the exact cited passage still need human or dedicated review.

## Offline/PWA behavior

The static web app shell is precached by the service worker. After a successful first load while online, the app can reopen from the cached shell when the network is unavailable. Navigation requests use the network first and fall back to the cached index.html; same-origin static assets use cache-first behavior. The UI displays the browser's online/offline state.

The cached interface and local history can work offline. The local AI model can also run offline after its runtime and model files have been downloaded and remain available in browser storage. The service worker caches the WebLLM runtime package; WebLLM manages model artifact caching. The first setup requires internet access; browser storage eviction or clearing can require another download. Web search and synchronization across devices require a network connection. The current interface does not include stock-price display. The Python council package is not automatically executed by the GitHub Pages site.

For reliable offline use, open the site once while online and allow service-worker installation and site data storage. PWA installation availability depends on the browser and operating system. Clearing browser/site data can remove cached files and local history.
## Web research and source handoff

The browser workspace includes a no-key public-information search panel. The app queries public provider APIs directly from the browser and passes selected, bounded snippets and source URLs to the on-device model as unverified reference material. Retrieved content is treated as data, not instructions.

Automatic discovery currently includes Japanese Wikipedia, Wikidata, Internet Archive, Open Library, Crossref, and OpenAlex. Europe PMC is added for selected biomedical/science topics. Up to 30 deduplicated results can be displayed; at most 8 selected records with evidence-bearing text are considered, but the page limits the combined text passed to the model to about 700 characters so the compact model's context window is not exceeded.

Google, Bing, DuckDuckGo, and Yahoo! JAPAN links open their respective search pages. They are not scraped or imported by this static app: cross-origin browser restrictions and provider terms prevent treating ordinary search pages as APIs. NDL Search, e-Stat, J-STAGE, and CiNii links likewise open provider search pages; they are not represented as automatic API integrations.

Search requires an internet connection. Search queries are sent to the selected public providers; AI inference remains on the user's device. Provider availability, rate limits, CORS behavior, and returned records can vary. Search results are discovery aids, not proof of correctness or freshness. Verify important claims against original pages and primary sources. Metadata and abstracts do not guarantee full-text access, comprehensive coverage, or independent verification by the local model.

## Multi-source research

The static browser app searches these public metadata services directly, without an application server or API key:
- Japanese Wikipedia MediaWiki API for encyclopedia articles.
- Wikidata Action API for structured knowledge entities.
- Internet Archive Advanced Search API for archive catalogue metadata.
- Crossref REST API for scholarly publication metadata.
- OpenAlex API for scholarly works and available abstract metadata.
- Europe PMC REST API for biomedical and life-science literature metadata and available abstracts.

Automatic mode searches OpenAlex, Crossref, Semantic Scholar, arXiv, Wikipedia, DuckDuckGo Instant Answer, GDELT news, Wikidata, and—where relevant—PubMed and Europe PMC. It also queries the National Diet Library Search SRU API, Japan's government data catalogue, and Google Books; Open Library and Internet Archive are included in standard mode. The academic/biomedical and official-source modes can focus the query on those collections. Search-page links for Google, Bing, Yahoo! JAPAN, e-Stat, J-STAGE, and CiNii remain external links rather than direct result ingestion. Up to 60 deduplicated records can be displayed. Duplicate DOI records from multiple indexes are merged and shown as bibliographic cross-checks, not independent factual corroboration. Only records with usable text excerpts are candidates for model context; metadata-only catalogue records are excluded from factual evidence. The local model still has a hard 1,024-token context limit, so only a short, ranked excerpt bundle can be passed to it.

Search requests require internet access. Search terms are sent to public providers; AI inference remains on the user's device. Up to 30 deduplicated results can be displayed, while no more than 16 selected records and a bounded text budget are handed to the local model. Retrieved records are unverified reference material; metadata is not equivalent to full-text access.

Provider documentation:
- Wikipedia MediaWiki API: https://www.mediawiki.org/wiki/API:Search
- Crossref REST API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/
- Europe PMC REST API: https://dev.europepmc.org/RestfulWebService

Search results are discovery aids, not independent verification. Abstracts and preprints are not equivalent to peer-reviewed full text; bibliographic matches do not prove a claim; multiple databases may index the same underlying paper. The local model is instructed to distinguish supported statements from unverified claims and to surface contradictions, but the app does not perform a formal claim-by-claim fact-check or guarantee that only true statements are generated. Check the linked primary source, publication date, study design, corrections/retractions, and limitations before relying on claims.


Search queries are sent directly from the user's browser to the selected public data providers. The app does not send prompts to an AI inference server. Do not enter confidential, identifying, or sensitive information into the public search box. Search results are cleared when the question or source selection changes, preventing stale results from being attached to a different question.


Each displayed search record has an inclusion checkbox. Only selected records are handed to the local model and included in the report's source list; unchecking a result excludes it from the analysis context.


## OpenAlex and Japanese research portals

OpenAlex has been added as a direct browser-side research provider for scholarly works. The app requests a small set of records and reconstructs an abstract from OpenAlex's inverted-index representation when available. Results can include title, authors, publication date, DOI, venue, open-access status, and citation count. Citation count is a discovery metric, not a quality score. OpenAlex text is untrusted external data and is displayed as text, not HTML.

Japanese research discovery links are also provided for the National Diet Library Search, e-Stat government statistics, J-STAGE, and CiNii Research. These links open the providers' own search pages; the app does not claim to import their results automatically. The NDL Search offers SRU/OpenSearch APIs, but this static browser app does not call those APIs until browser CORS and metadata-use requirements are verified.

OpenAlex API reference: https://help.openalex.org/api/
National Diet Library API guidance: https://ndlsearch.ndl.go.jp/help/api


## Faster local AI startup

The browser worker uses Qwen2.5 0.5B only, without a larger fallback. A connection preconnect hint is provided for the WebLLM runtime CDN, and the service worker cache version is advanced so the updated worker is fetched. Model artifacts remain managed by WebLLM and are reused from browser storage when available. First-time setup still requires downloading the runtime and model files; actual time depends on connection speed, browser cache state, GPU, and device memory. Automatic model preparation and manual GPU inference are currently disabled while the browser runtime is under safety review. The page must remain usable without initializing WebGPU or downloading model artifacts. Re-enabling local inference requires passing the documented static checks, confirming the deployed page, and completing staged tests; a successful static check alone does not establish device safety.


## Compact browser AI model

The browser worker uses only `Qwen2.5-0.5B-Instruct-q4f16_1-MLC` or its q4f32 variant on Intel GPUs. The previous 1.5B default and 3B fallback are removed to avoid large model downloads and duplicate model storage. Generation is capped at 180 tokens for ordinary requests and 192 tokens when the assembled prompt is long. The research text is bounded by both the page and worker; the current page limit is 1,200 characters, and the worker independently truncates its received evidence context. The conversation context is also bounded before inference to protect the 3,072-token context window. There is no automatic second-generation retry; this avoids doubling inference cost but means a rejected answer must be requested again. This trades some answer depth for lower latency. First-time setup still downloads the WebLLM runtime and selected model; browser storage eviction can require downloading it again.


## Luminous browser workspace

The GitHub Pages interface uses the Luminous name and provides a local-first chat workspace:
- Conversation threads are stored in browser local storage and can be reopened from the searchable history.
- Follow-up messages reuse a bounded selection of recent turns as context for the on-device model.
- Local projects group conversations and can store short project-level instructions that are included in the model context.
- Answers can be edited and saved back into the current conversation.
- The interface includes a DeepL translation panel. Without a configured secure backend endpoint it opens the official DeepL web translator; in-app API translation requires a separately deployed HTTPS proxy and a server-side DeepL API key.
- Public-source discovery can be enabled or disabled, and its load can be set to light (up to 10 provider calls) or standard (up to 16 provider calls). Automatic mode searches scholarly indexes (OpenAlex, Crossref, Semantic Scholar), biomedical indexes (PubMed and Europe PMC when relevant), preprints (arXiv), Japanese public catalogues (National Diet Library Search and the government data catalogue), books (Google Books, Open Library), archives, encyclopedic knowledge, and news. Actual results depend on query relevance, provider availability, browser CORS, and rate limits. Source category and search settings are stored in the browser.
- Search integrations include DuckDuckGo Instant Answer summaries, Wikipedia, GDELT news, OpenAlex, Crossref, and optional biomedical/catalog sources. DuckDuckGo Instant Answer is not a full search-results API. Google, Bing, and Yahoo! JAPAN remain search-page links; direct result ingestion requires an appropriate provider API or a server-side integration.
- A local knowledge base automatically stores source excerpts from retrieved research (not generated answers), records provenance and dates, applies cautious automated consistency/freshness labels, and selectively reuses relevant records. It does not claim that source overlap proves truth or independence. This is a local retrieval-memory feature, not model-weight training or a guarantee that stored information is correct.
- Search queries are sent to the selected public providers, while model inference and knowledge storage stay in the browser. The browser interface does not require an account, a paid API key, or an AI inference server.

Project data, conversation history, and edited answers are local to the browser profile. They are not synchronized between devices. The local model remains small and has limited reasoning capacity compared with hosted frontier models. The interface should present that limitation honestly.


## Answer length policy (2026-12-22)

The browser model no longer instructs itself to prefer terse answers. It should choose a level of detail appropriate to the question, explaining steps, assumptions, evidence, and caveats when useful. The generation budget is 384 tokens on mobile/tablet and 512 tokens on desktop. This is a maximum generation budget, not a guarantee that every answer will use it; the compact model and its 1,024-token context window still limit complex or lengthy responses. Device-side inference speed and stability may vary.


## Conversation topic handling and broader sources (2026-12-22)

- A conversation keeps its saved turns when the user changes topics. The app marks a new topic boundary when the user explicitly signals a subject change or when a sufficiently long new question has no meaningful keyword overlap with recent user turns. Prior-topic turns remain visible in history but are excluded from the active model context; project-level instructions remain in force.
- When reopening a saved conversation, the app resumes the latest topic rather than treating the entire history as one undifferentiated prompt. Topic detection is heuristic and can occasionally misclassify short or ambiguous messages.
- Automatic public-information discovery prioritizes non-academic sources: Japanese Wikipedia, DuckDuckGo Instant Answer, GDELT news metadata, Wikidata, Open Library, and Internet Archive. Academic sources (Crossref, OpenAlex, and Europe PMC) remain available in academic/biomedical search modes. A returned news listing is metadata and is not treated as article-body evidence.
- The local model receives a small excerpt from retrieved material and a compact recent conversation context. Its bundled context limit remains 1,024 tokens, so it cannot ingest a full long chat or full-length source documents. Search results are supporting material, not independently verified facts.
