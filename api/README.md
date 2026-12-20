# LUMINOUS AI Worker

GitHub Pages上のLUMINOUS画面から呼び出す、実際の推論バックエンドです。

## 実装

- Cloudflare Workers AI の `@cf/zai-org/glm-4.7-flash` を利用
- 1回の分析で3段階の推論を実行
  1. 多角的な初期分析
  2. 批判的レビュー
  3. 指摘を反映した統合回答
- 入力検証、CORS、簡易的なIP単位のリクエスト制限を実装
- 質問は最大8,000文字、同一IPからの目安は1分5リクエスト

## デプロイ

1. Cloudflareアカウントを用意し、Workers AIを利用可能にする。
2. このリポジトリの `api/` ディレクトリをCloudflare Workerとしてデプロイする。
3. Worker設定ファイルは `wrangler.jsonc`。AI binding名は `AI`。
4. デプロイ後に発行される `https://....workers.dev` のURLをLUMINOUS画面の「AI接続先」に入力する。
5. 「接続を確認」で `/health` が成功することを確認する。

Wrangler CLIを使う場合は、Node.jsを導入した環境で `api/` に移動して `npx wrangler deploy` を実行する。初回はCloudflareへのログインとデプロイ承認が必要。

## 無料枠と制約

Cloudflare Workers AIの無料枠は、公式料金ページ記載時点で1日10,000 Neurons。上限到達後は無料プランでは推論が失敗する。モデル・入力・出力により消費量は変わるため、無制限ではない。利用状況はCloudflareダッシュボードで確認すること。

このWorkerは同じ基盤モデルを3段階で呼び出す。役割ごとの指示は異なるが、独立したAIモデル群ではない。Web検索、外部データ取得、出典照合は未実装。生成回答は誤る可能性があり、重要な判断は一次資料で確認する。

このWorker URLは公開エンドポイント。CORSと簡易レート制限は濫用防止の完全な仕組みではない。個人情報・機密情報を入力しないこと。公開運用を拡大する前に、Cloudflare側の強固なレート制限・認証・監視を追加する。
