# LUMINOUS AI Worker

GitHub Pages上のLUMINOUS画面から呼び出す推論バックエンドです。

## 実装

- Cloudflare Workers AI の `@cf/zai-org/glm-4.7-flash` を利用
- 1回の分析で3段階の推論（初期分析・批判的レビュー・統合）
- 入力検証、CORS、簡易的なIP単位のリクエスト制限
- 質問は最大8,000文字、同一IPからの目安は1分5リクエスト

## サーバー不要のローカルAI（推奨）

通常の利用ではCloudflare Workerを用意する必要はありません。LUMINOUSの画面から **「ローカルAIを準備」** を押すと、WebLLMを読み込み、対応ブラウザーのWebGPUを使って端末内でモデルを実行します。

- 使用モデル：`Llama-3.2-1B-Instruct-q4f16_1-MLC`
- AI推論はブラウザー内で実行し、質問文をLUMINOUSのAIサーバーへ送信しません。
- 初回はモデルデータと実行エンジンの取得が必要です。通信環境や端末性能によって準備時間・必要メモリが変わります。
- WebGPU非対応のブラウザー、GPUメモリ不足などでは動作しません。その場合のみ、下の任意のCloudflare Worker接続を利用できます。
- ローカルモデルは小型モデルです。大規模クラウドAIと同等の性能ではなく、Web検索や最新情報の取得も行いません。
- 初回取得後のオフライン動作はブラウザーのキャッシュ状態などに左右され、保証されません。

WebLLMはブラウザー内推論を行うオープンソースエンジンです。詳細は [WebLLM公式リポジトリ](https://github.com/mlc-ai/web-llm) と [対応モデル一覧](https://webllm.mlc.ai/models/) を確認してください。

## 初回セットアップについて

Cloudflareアカウントの作成・管理、利用規約の確認、認証情報の発行は、保護者など成人の管理者が行ってください。未成年者本人がアカウント年齢条件を回避したり、認証情報を共有・管理したりしないでください。管理者が利用可否を確認できない場合は、この外部AI接続を有効にしないでください。

## デプロイを簡単にする方法

このリポジトリには GitHub Actions の自動デプロイ設定があります。成人の管理者がCloudflare側の利用可否を確認し、GitHubリポジトリの Actions secrets に次の2項目を登録すると、以後 `api/` 以下の変更時に自動デプロイされます。

- `CLOUDFLARE_API_TOKEN`: Workerをデプロイするための権限に限定したAPIトークン
- `CLOUDFLARE_ACCOUNT_ID`: CloudflareアカウントID

トークンはコード、チャット、公開Issueに貼らず、GitHub Actions secretsにのみ保存してください。権限は必要最小限にし、管理者が保管・更新してください。

設定後、GitHubの Actions から **Deploy LUMINOUS AI Worker** を手動実行するか、`api/` 内のファイルを更新して `main` に反映するとデプロイされます。成功するとCloudflareから `https://luminous-ai.<管理者アカウントのサブドメイン>.workers.dev` 形式のURLが発行されます。

## LUMINOUS画面との接続

デプロイ成功後、管理者が発行URLを確認し、LUMINOUSのAI接続欄に一度入力して「保存して接続テスト」を押します。URLはそのブラウザーに保存され、次回から再入力は不要です。

## 無料枠と制約

Workers AIの無料枠・モデルの提供状況・料金は変更される場合があります。利用前に公式料金ページを管理者が確認してください。無料枠は無制限ではありません。

このWorkerは同じ基盤モデルを3段階で呼び出します。独立した複数モデルによる合議ではなく、Web検索や外部データ取得も実装していません。回答には誤りが含まれる可能性があります。

Worker URLは公開エンドポイントです。現在の簡易レート制限だけでは濫用を完全には防げません。個人情報・機密情報を入力しないでください。

## 公式資料

- [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/)
- [Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/)
- [Wrangler GitHub Action](https://github.com/cloudflare/wrangler-action)
