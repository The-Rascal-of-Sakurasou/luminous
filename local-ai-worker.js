/* LUMINOUS on-device inference worker.
 * All model execution happens in this browser worker via WebGPU.
 * No prompt or model inference request is sent to an AI server.
 */
const MODEL_F16 = "Llama-3.2-1B-Instruct-q4f16_1-MLC";
const MODEL_F32 = "Llama-3.2-1B-Instruct-q4f32_1-MLC";
let MODEL_ID = MODEL_F32;
let engine = null;
let busy = false;

const send = (type, payload = {}) => self.postMessage({ type, ...payload });

async function initialize() {
  if (engine) {
    send("ready", { model: MODEL_ID });
    return;
  }
  try {
    send("progress", { message: "端末内GPUの対応機能を確認しています…" });
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("WebGPUアダプターを利用できません。");
    MODEL_ID = adapter.features?.has("shader-f16") ? MODEL_F16 : MODEL_F32;
    send("progress", {
      message: "利用可能なGPU形式を選択しました: " + MODEL_ID +
        "。端末内AIエンジンを読み込んでいます…"
    });
    const webllm = await import("https://esm.run/@mlc-ai/web-llm");
    engine = await webllm.CreateMLCEngine(MODEL_ID, {
      initProgressCallback(progress) {
        const percent = typeof progress.progress === "number"
          ? Math.round(progress.progress * 100)
          : null;
        send("progress", {
          message: (progress.text || "AIモデルを取得・初期化しています…") +
            (percent === null ? "" : " (" + percent + "%)")
        });
      }
    });
    send("ready", { model: MODEL_ID });
  } catch (error) {
    engine = null;
    send("error", {
      operation: "init",
      message: error instanceof Error ? error.message : String(error)
    });
  }
}

async function analyze(question, domain) {
  if (!engine) {
    send("error", { operation: "analyze", message: "AIモデルがまだ準備されていません。" });
    return;
  }
  if (busy) {
    send("error", { operation: "analyze", message: "別の分析を実行中です。完了後に再試行してください。" });
    return;
  }
  busy = true;
  try {
    const ask = async (system, user, maxTokens) => {
      const response = await engine.chat.completions.create({
        messages: [
          { role: "system", content: system },
          { role: "user", content: user }
        ],
        temperature: 0.35,
        max_tokens: maxTokens
      });
      const content = response.choices?.[0]?.message?.content;
      if (typeof content !== "string" || !content.trim()) {
        throw new Error("モデルから空の回答が返されました。");
      }
      return content.trim();
    };

    const domains = {
      business: "仕事・経営",
      study: "勉強・教育",
      finance: "投資・金融",
      science: "科学・研究",
      space: "宇宙開発",
      creative: "創作・趣味",
      daily: "日常・その他",
      auto: "自動判定"
    };
    const context = "分析領域: " + (domains[domain] || "自動判定") +
      "\n質問: " + question;

    send("stage", { message: "端末内AI：初期分析中…" });
    const analysis = await ask(
      "あなたは日本語で回答する分析AIです。事実と推測を分け、前提・論点・選択肢を整理してください。情報が不足する場合は明示してください。根拠のない数値や出典を作らないでください。",
      context,
      750
    );

    send("stage", { message: "端末内AI：批判的レビュー中…" });
    const critique = await ask(
      "あなたは批判的レビュアーです。初期分析を鵜呑みにせず、論理の飛躍、反証、見落とし、リスク、不明点を指摘してください。新しい事実を捏造しないでください。初期分析と同じモデルによる別工程であり、独立した外部専門家ではありません。\n\n初期分析:\n" + analysis,
      context,
      650
    );

    send("stage", { message: "端末内AI：回答を統合中…" });
    const synthesis = await ask(
      "あなたは最終編集者です。初期分析と批判的レビューを統合し、実用的で読みやすい日本語の回答を作成してください。確認できない最新情報や出典を作らず、限界を明記してください。事実と推測を区別してください。\n\n初期分析:\n" +
        analysis + "\n\n批判的レビュー:\n" + critique,
      context,
      850
    );

    send("result", {
      analysis,
      critique,
      synthesis,
      model: MODEL_ID,
      notice: "ブラウザー内のローカルモデルによる生成結果です。3段階とも同じモデルを使用しており、独立した複数AIの合議ではありません。Web検索・最新情報の取得は行っていません。モデルの知識や推論には限界があるため、重要事項は一次資料で確認してください。"
    });
  } catch (error) {
    send("error", {
      operation: "analyze",
      message: error instanceof Error ? error.message : String(error)
    });
  } finally {
    busy = false;
  }
}

self.addEventListener("message", event => {
  const data = event.data || {};
  if (data.type === "init") {
    initialize();
  } else if (data.type === "analyze") {
    if (typeof data.question !== "string" || !data.question.trim()) {
      send("error", { operation: "analyze", message: "質問が空です。" });
      return;
    }
    analyze(data.question, data.domain || "auto");
  }
});
