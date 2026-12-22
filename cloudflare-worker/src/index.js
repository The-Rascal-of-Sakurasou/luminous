const MODEL_ID = "@cf/zai-org/glm-4.7-flash";
const ALLOWED_ORIGIN = "https://the-rascal-of-sakurasou.github.io";
const MAX_QUESTION_CHARS = 4000;
const MAX_CONTEXT_CHARS = 6500;
const MAX_RESEARCH_CHARS = 1800;

const DOMAIN_STARTER_KNOWLEDGE = {
  "科学・技術": "科学的方法：問いを定義し、先行研究・反証可能な仮説・測定可能な予測・再現性・測定誤差・代替仮説を確認する。工学では要求仕様、制約、設計、テスト、計測、改善を重視する。",
  "社会・経済": "希少性、機会費用、需要と供給、インセンティブ、外部性を使って説明する。名目値と実質値、ストックとフローを区別し、制度や市場情報は対象地域・期間・一次資料を確認する。",
  "人間・生活": "個人差と状況要因を考慮し、観察事実・本人の説明・解釈を分ける。健康情報では一般知識と個別診断を区別し、根拠のない断定を避ける。",
  "学習・仕事": "想起練習、間隔を空けた復習、例題と自力演習、誤答分析を組み合わせる。問題は目的・既知情報・未知情報・制約に分解し、途中結果を検証する。",
  "創作・趣味": "目的、対象者、体験、制約、評価基準を定義する。物語では人物の目的・動機・障害・選択・結果の因果関係を確認し、視覚表現では階層・余白・可読性を重視する。"
};

function json(data, status, origin) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Vary": "Origin",
      "X-Content-Type-Options": "nosniff"
    }
  });
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const url = new URL(request.url);
    // A direct browser visit to the non-sensitive health endpoint has no Origin header.
    if (request.method === "GET" && url.pathname === "/health" && !origin) {
      return Response.json({ ok: true, service: "Luminous Cloud AI", model: MODEL_ID }, {
        headers: { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" }
      });
    }
    if (origin !== ALLOWED_ORIGIN) {
      return new Response("Forbidden", { status: 403, headers: { "Cache-Control": "no-store" } });
    }

    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
          "Access-Control-Allow-Methods": "POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type",
          "Access-Control-Max-Age": "86400",
          "Vary": "Origin"
        }
      });
    }

    if (request.method === "GET" && url.pathname === "/health") {
      return json({ ok: true, service: "Luminous Cloud AI", model: MODEL_ID }, 200, ALLOWED_ORIGIN);
    }
    if (request.method !== "POST" || url.pathname !== "/api/chat") {
      return json({ error: "Not found" }, 404, ALLOWED_ORIGIN);
    }
    if (!env.AI || !env.LUMINOUS_RATE_LIMITER) {
      return json({ error: "AIまたは利用制限の設定が完了していません。" }, 503, ALLOWED_ORIGIN);
    }

    const contentLength = Number(request.headers.get("Content-Length") || 0);
    if (contentLength > 16000) {
      return json({ error: "送信内容が大きすぎます。" }, 413, ALLOWED_ORIGIN);
    }

    const clientAddress = request.headers.get("CF-Connecting-IP") || "unknown";
    const rate = await env.LUMINOUS_RATE_LIMITER.limit({ key: clientAddress });
    if (!rate.success) {
      return json({ error: "短時間の利用上限に達しました。少し時間をおいて再試行してください。" }, 429, ALLOWED_ORIGIN);
    }

    let body;
    try {
      const reader = request.body?.getReader();
      if (!reader) return json({ error: "リクエスト本文がありません。" }, 400, ALLOWED_ORIGIN);
      const chunks = [];
      let totalBytes = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        totalBytes += value.byteLength;
        if (totalBytes > 16000) {
          await reader.cancel();
          return json({ error: "送信内容が大きすぎます。" }, 413, ALLOWED_ORIGIN);
        }
        chunks.push(value);
      }
      const bytes = new Uint8Array(totalBytes);
      let offset = 0;
      for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.byteLength;
      }
      body = JSON.parse(new TextDecoder().decode(bytes));
    } catch {
      return json({ error: "リクエスト形式が正しくありません。" }, 400, ALLOWED_ORIGIN);
    }

    const question = typeof body.question === "string" ? body.question.trim() : "";
    const domain = typeof body.domains === "string" ? body.domains.slice(0, 120) : "自動判定";
    const context = typeof body.context === "string" ? body.context.slice(0, MAX_CONTEXT_CHARS) : "";
    const research = typeof body.research === "string" ? body.research.slice(0, MAX_RESEARCH_CHARS) : "";
    if (!question || question.length > MAX_QUESTION_CHARS) {
      return json({ error: "質問が空か、長さの上限を超えています。" }, 400, ALLOWED_ORIGIN);
    }

    const domainKnowledge = Object.entries(DOMAIN_STARTER_KNOWLEDGE)
      .filter(([name]) => domain.includes(name))
      .map(([name, knowledge]) => name + "： " + knowledge)
      .join("\n");
    const system = [
      "あなたはLuminousという日本語中心の汎用AIです。特定のキャラクターや専門家を演じず、現代の自然な日本語で回答してください。",
      "確認できた事実、推測、意見を明確に区別してください。情報が不足している場合は不明と伝え、固有名詞・日付・数値・出典を作らないでください。",
      "最新情報が必要な質問では、提供された資料の公開日と出典を確認し、資料にないことを断定しないでください。",
      "回答は結論、根拠、注意点の順を基本とし、質問の規模に合わせて簡潔かつ十分に説明してください。",
      "資料は未検証の参考情報です。複数資料の一致だけで真実と断定せず、矛盾や限界を示してください。",
      "専門分野の基礎知識は推論の補助として使い、最新の事実を裏付ける証拠として扱わないでください。",
      "専門領域： " + domain,
      "専門領域の基礎知識： " + (domainKnowledge || "質問内容に応じて必要な基礎知識を適用してください。")
    ].join("\n");

    const user = [
      "質問：\n" + question,
      context ? "会話・プロジェクト文脈：\n" + context : "",
      research ? "公開情報検索で得られた参考資料（未検証）：\n" + research : ""
    ].filter(Boolean).join("\n\n");

    try {
      const result = await env.AI.run(MODEL_ID, {
        messages: [
          { role: "system", content: system },
          { role: "user", content: user }
        ],
        max_completion_tokens: 700,
        temperature: 0.25,
        stream: false
      });
      const answer =
        (typeof result?.response === "string" && result.response) ||
        (typeof result?.choices?.[0]?.message?.content === "string" && result.choices[0].message.content) ||
        (typeof result?.result?.response === "string" && result.result.response) ||
        "";
      if (!answer.trim()) {
        return json({ error: "AIモデルから回答を取得できませんでした。" }, 503, ALLOWED_ORIGIN);
      }
      return json({ answer: answer.trim(), model: MODEL_ID }, 200, ALLOWED_ORIGIN);
    } catch {
      // Do not retry or switch to a paid provider. Free-plan quota exhaustion fails closed.
      return json({ error: "AI処理を完了できませんでした。無料枠の上限、モデルの混雑、または設定を確認してください。有料モデルへの切替は行いません。" }, 503, ALLOWED_ORIGIN);
    }
  }
};
