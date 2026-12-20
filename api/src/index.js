const MODEL = "@cf/zai-org/glm-4.7-flash";
const ALLOWED_ORIGINS = new Set([
  "https://the-rascal-of-sakurasou.github.io",
  "http://localhost:8787",
  "http://127.0.0.1:8787"
]);
const WINDOW_MS = 60_000;
const MAX_REQUESTS_PER_WINDOW = 5;
const requestWindows = new Map();

function json(data, status = 200, origin = "*") {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      "access-control-allow-origin": origin,
      "access-control-allow-methods": "GET, POST, OPTIONS",
      "access-control-allow-headers": "Content-Type",
      "vary": "Origin"
    }
  });
}

function rateLimited(request) {
  const ip = request.headers.get("CF-Connecting-IP") || "unknown";
  const now = Date.now();
  const record = requestWindows.get(ip);
  if (!record || now - record.startedAt >= WINDOW_MS) {
    requestWindows.set(ip, { startedAt: now, count: 1 });
    return false;
  }
  record.count += 1;
  return record.count > MAX_REQUESTS_PER_WINDOW;
}

function getText(result) {
  const text = result?.choices?.[0]?.message?.content;
  if (typeof text === "string" && text.trim()) return text.trim();
  if (Array.isArray(text)) {
    return text.map((part) => typeof part === "string" ? part : part?.text || "").join("").trim();
  }
  throw new Error("AI model returned an empty or unsupported response.");
}

async function generate(env, messages, maxTokens) {
  const result = await env.AI.run(MODEL, {
    messages,
    max_tokens: maxTokens,
    temperature: 0.35
  });
  return getText(result);
}

const BASE_RULES = `あなたはLUMINOUSの推論エンジンです。
必ず日本語で回答してください。
確認できた事実、推論、仮説、予測、意見、不明点を明確に区別してください。
与えられていない出典・数値・引用・URLを作らないでください。
外部検索をしていない場合、最新情報や出典を確認したと主張しないでください。
根拠が足りない場合は断定せず、必要な追加情報を示してください。
重大な判断では前提、リスク、例外、専門家による確認の必要性を示してください。
質問の目的に直接役立つ具体的な回答を優先し、一般論の羅列を避けてください。`;

const STAGE_ONE = `次の課題を、以下の観点から多角的に分析してください。
1. 論理・前提：目的、前提、制約、論理の飛躍
2. 定量・科学：測定指標、必要データ、計算や検証方法
3. 専門領域：質問の分野に固有の論点と実務条件
4. 反対仮説：強い反論、代替案、失敗条件
5. リスク：影響、発生可能性、不確実性、可逆性
6. 発想：既存案以外の選択肢や新しい組み合わせ
各観点を見出し付きで記述し、情報不足は不足と明記してください。
これは初期分析です。最終結論を急がないでください。`;

const STAGE_TWO = `あなたは独立した批判的レビュアーの役割を担います。
提示された初期分析を鵜呑みにせず、誤り、見落とし、根拠のない断定、矛盾、実現困難な提案を探してください。
特に、最も強い反論、重要な未確認事項、前提が変わった場合の結論の変化を示してください。
問題がなければ無理に批判を作らず、その理由を説明してください。`;

const STAGE_THREE = `初期分析と批判的レビューを統合し、利用者が次に行動できる最終回答を作成してください。
構成：
## 結論
## 根拠と考え方
## 選択肢・比較（必要な場合）
## リスクと不確実性
## 次に行うこと
## 未確認事項
事実と推論を混同せず、唯一の最適解を証明できない場合はその旨を明示してください。
批判的レビューで見つかった問題を修正し、単なる要約ではなく改善した回答にしてください。`;

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    if (origin && !ALLOWED_ORIGINS.has(origin)) {
      return json({ error: "Origin is not allowed." }, 403, "null");
    }
    const corsOrigin = origin || "https://the-rascal-of-sakurasou.github.io";

    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "access-control-allow-origin": corsOrigin,
          "access-control-allow-methods": "GET, POST, OPTIONS",
          "access-control-allow-headers": "Content-Type",
          "access-control-max-age": "86400",
          "vary": "Origin"
        }
      });
    }

    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return json({ status: "ok", model: MODEL, pipeline: "analysis -> critique -> synthesis" }, 200, corsOrigin);
    }
    if (request.method !== "POST" || url.pathname !== "/api/analyze") {
      return json({ error: "Not found." }, 404, corsOrigin);
    }
    if (rateLimited(request)) {
      return json({ error: "利用回数が一時的な上限に達しました。1分ほど待ってから再試行してください。" }, 429, corsOrigin);
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return json({ error: "JSON形式のリクエストが必要です。" }, 400, corsOrigin);
    }

    const question = typeof body?.question === "string" ? body.question.trim() : "";
    const domain = typeof body?.domain === "string" ? body.domain : "auto";
    const allowedDomains = new Set(["auto", "business", "study", "finance", "science", "space", "creative", "daily"]);
    if (!question) return json({ error: "質問を入力してください。" }, 400, corsOrigin);
    if (question.length > 8000) return json({ error: "質問は8,000文字以内にしてください。" }, 413, corsOrigin);
    if (!allowedDomains.has(domain)) return json({ error: "分析領域が不正です。" }, 400, corsOrigin);

    const domainNames = {
      auto: "自動判定",
      business: "仕事・経営",
      study: "勉強・教育",
      finance: "投資・金融",
      science: "科学・研究",
      space: "宇宙開発",
      creative: "創作・趣味",
      daily: "日常・その他"
    };
    const task = `分析領域：${domainNames[domain]}\n利用者の課題：\n${question}`;

    try {
      const analysis = await generate(env, [
        { role: "system", content: BASE_RULES + "\n\n" + STAGE_ONE },
        { role: "user", content: task }
      ], 1100);

      const critique = await generate(env, [
        { role: "system", content: BASE_RULES + "\n\n" + STAGE_TWO },
        { role: "user", content: `課題：${task}\n\n初期分析：\n${analysis}` }
      ], 700);

      const synthesis = await generate(env, [
        { role: "system", content: BASE_RULES + "\n\n" + STAGE_THREE },
        { role: "user", content: `課題：${task}\n\n初期分析：\n${analysis}\n\n批判的レビュー：\n${critique}` }
      ], 1200);

      return json({
        model: MODEL,
        pipeline: ["多角的な初期分析", "批判的レビュー", "統合・改善"],
        analysis,
        critique,
        synthesis,
        notice: "同一の基盤モデルに異なる役割と段階を与えた3回の推論です。独立した複数社のAIモデルによる合議ではありません。外部ウェブ検索は実行していません。"
      }, 200, corsOrigin);
    } catch (error) {
      return json({
        error: "AI推論に失敗しました。モデルの利用上限、サービス状態、または入力を確認してください。",
        detail: error instanceof Error ? error.message : "Unknown inference error."
      }, 502, corsOrigin);
    }
  }
};
