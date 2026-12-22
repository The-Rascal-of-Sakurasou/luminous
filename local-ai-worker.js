/* Luminous local inference worker.
 * Model loading and inference stay in the browser; prompts are not sent to an AI server.
 */
const WORKER_BUILD = "luminous-local-ai-2026-12-22-evidence-research-59";
// Model startup is enabled only after conservative browser/device preflight checks.
// Initialization remains user-triggered, single-attempt, and latched after failure.
const LOCAL_INFERENCE_DISABLED = false;
const MODEL_CONFIG = {
  f16: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
  f32: "Qwen2.5-0.5B-Instruct-q4f32_1-MLC",
  label: "Qwen2.5 0.5B（高速優先）"
};
let MODEL_ID = "";
let engine = null;
let initPromise = null;
let initializationFailed = false;
let busy = false;
let analysisQueue = Promise.resolve();
const send = (type, payload = {}) => self.postMessage({ type, ...payload });
const isMobileOrTabletDevice = () => {
  const userAgent = String(navigator.userAgent || "");
  const isIPadOS = /Macintosh/i.test(userAgent) && Number(navigator.maxTouchPoints || 0) > 1;
  return /Android|iPhone|iPad|iPod/i.test(userAgent) || isIPadOS;
};

async function initialize() {
  const initializationStartedAt = performance.now();
  if (engine) {
    send("ready", { model: MODEL_ID, build: WORKER_BUILD, initMs: 0, cachedInWorker: true });
    return;
  }
  if (initializationFailed) {
    send("error", {
      operation: "init",
      runtimeInvalidated: true,
      message: "このWorkerでは初期化に失敗したため、同じセッション内でGPUを再初期化しません。このページを再読み込みしてから、もう一度AIを準備してください。"
    });
    return;
  }
  if (initPromise) {
    await initPromise;
    return;
  }
  initPromise = (async () => {
    try {
      send("progress", { message: "端末の対応状況を確認しています…" });
      const userAgent = String(navigator.userAgent || "");
      const memoryGb = Number(navigator.deviceMemory || 0);
      const isMobile = isMobileOrTabletDevice();
      // Use the compact model profile on mobile/tablet. Do not block devices
      // merely because their UA, reported RAM, or CPU thread count is unknown.
      // A positively reported memory hint below 4 GB is retained as a genuine
      // resource-risk stop; WebGPU availability and one-shot GPU initialization
      // checks below remain mandatory on every device.
      if (memoryGb > 0 && memoryGb < 4) {
        throw new Error("端末のメモリが少ないため、AIモデルの起動を停止しました。");
      }
      if (isMobile) {
        send("progress", { message: "スマートフォン・タブレット向けの軽量設定で対応状況を確認しています…" });
      }
      send("progress", { message: "WebGPUの対応状況を確認しています…" });
      if (!navigator.gpu || typeof navigator.gpu.requestAdapter !== "function") {
        throw new Error("このブラウザー環境ではWebGPUを利用できません。WebGPU対応ブラウザーで開いてください。");
      }
      // Acquire one adapter only. Do not retry with another preference after
      // a timeout or failure: the browser/GPU process may already be unhealthy.
      let adapter;
      let adapterTimeoutId;
      try {
        adapter = await Promise.race([
          navigator.gpu.requestAdapter({ powerPreference: "low-power" }),
          new Promise((_, reject) => {
            adapterTimeoutId = setTimeout(
              () => reject(new Error("GPUアダプターの応答が10秒以内にありませんでした。")),
              10000
            );
          })
        ]);
      } catch (error) {
        throw new Error(
          "GPUアダプターを取得できませんでした。安全のため同じセッション内で再試行しません。詳細: " +
          (error instanceof Error ? error.message : String(error))
        );
      } finally {
        if (adapterTimeoutId) clearTimeout(adapterTimeoutId);
      }
      if (!adapter) {
        throw new Error("省電力GPUアダプターを取得できませんでした。安全のため同じセッション内で再試行しません。");
      }
      const info = await adapter.requestAdapterInfo?.().catch(() => ({})) || {};
      const vendor = String(info.vendor || "").toLowerCase();
      // Some Intel integrated GPUs may be unstable with f16 kernels.
      // Use the f32 build on Intel; the selected model ID stays the same.
      const useF16 = adapter.features?.has("shader-f16") && !vendor.includes("intel");
      const runtimeImportStartedAt = performance.now();
      // Pin WebLLM 0.2.89: it includes the later 0.28.0-dev runtime and
      // upstream ShapeTuple lifetime fixes. Keep the exact version pinned.
      const webllm = await import("https://esm.run/@mlc-ai/web-llm@0.2.89");
      const runtimeImportMs = Math.round(performance.now() - runtimeImportStartedAt);
      if (typeof webllm.CreateMLCEngine !== "function") {
        throw new Error("WebLLMの初期化APIを読み込めません。ページを再読み込みしてください。");
      }
      // Hardware hints are approximate. Unknown or constrained devices stay on the compact model.
      // Reserve the 1.5B model for devices reporting unusually ample memory and CPU capacity.
      // Use the compact model by default. Reported hardware hints cannot reveal
      // currently free RAM or GPU memory, so they are not safe model selectors.
      const choice = MODEL_CONFIG;
      // Select one compact model variant and attempt initialization only once.
      // A failed CreateMLCEngine call may have partially allocated GPU resources;
      // retrying another variant in the same session is therefore unsafe.
      const candidateId = useF16 ? choice.f16 : choice.f32;
      send("progress", {
        message: choice.label + "を準備しています。初回はモデルデータをダウンロードします…"
      });
      const modelLoadStartedAt = performance.now();
      const candidate = await webllm.CreateMLCEngine(candidateId, {
        initProgressCallback(progress) {
          const percent = typeof progress.progress === "number"
            ? Math.round(progress.progress * 100) : null;
          send("progress", {
            message: (progress.text || choice.label + "を準備中…") +
              (percent === null ? "" : " (" + percent + "%)")
          });
        }
      }, {
        context_window_size: 1024
      });
      if (!candidate?.chat?.completions?.create) {
        if (typeof candidate?.unload === "function") {
          let cleanupTimer;
          try {
            await Promise.race([
              Promise.resolve().then(() => candidate.unload()),
              new Promise((_, reject) => {
                cleanupTimer = setTimeout(
                  () => reject(new Error("初期化途中のGPUリソース解放がタイムアウトしました。")),
                  5000
                );
              })
            ]);
          } catch {
            // The worker remains alive and initialization is latched below.
            // Do not start another GPU context if cleanup cannot be confirmed.
          } finally {
            if (cleanupTimer) clearTimeout(cleanupTimer);
          }
        }
        throw new Error("モデルの推論APIを利用できません。安全のため同じセッション内で再初期化しません。");
      }
      engine = candidate;
      MODEL_ID = candidateId;
      send("ready", {
        model: MODEL_ID,
        build: WORKER_BUILD,
        initMs: Math.round(performance.now() - initializationStartedAt),
        runtimeImportMs,
        modelLoadMs: Math.round(performance.now() - modelLoadStartedAt),
        cachedInWorker: false
      });
      return;
    } catch (error) {
      engine = null;
      MODEL_ID = "";
      initializationFailed = true;
      send("error", {
        operation: "init",
        runtimeInvalidated: true,
        message: (error instanceof Error ? error.message : String(error)) +
          " 初期化失敗後のGPU再試行は停止しました。このページを再読み込みしてから、もう一度AIを準備してください。"
      });
    } finally {
      initPromise = null;
    }
  })();
  await initPromise;
}

function hasNonAnswerPattern(text) {
  const value = String(text || "");
  // Reject fabricated meta-analysis and word-presence claims instead of answering.
  return /(?:まず、?ユーザーの質問を解析|質問を解析してみます|「[^」]+」という単語が含まれています|単語が含まれているため|このように解析した結果|質問に対する答えは.{0,30}です)/u.test(value) ||
    /(?:分析領域|解析過程|解析手順)\s*[:：]/u.test(value) ||
    /(?:用户|用戶)の?質問/u.test(value) ||
    /ユーザーの質問に.{0,60}(?:含まれていない|含まれていません)/u.test(value) ||
    /しかし、?ユーザーは.{0,60}(?:含んでいる|含まれている)/u.test(value) ||
    /結論[：:].{0,100}(?:含まれていなかった|含まれていない)/u.test(value) ||
    /(?:要素が見つかりました|接近する単語|単語の有無を解析)/u.test(value);
}

function isQuestionEcho(answer, context) {
  const normalize = value => String(value || "").normalize("NFKC")
    .toLowerCase().replace(/[\s\p{P}\p{S}]/gu, "");
  const source = String(context || "");
  const markers = ["今回のユーザーの質問：", "質問："];
  let question = "";
  for (const marker of markers) {
    const index = source.lastIndexOf(marker);
    if (index >= 0 && index + marker.length < source.length) {
      question = source.slice(index + marker.length).trim();
      break;
    }
  }
  // Callers may pass either the full context or the raw question.
  if (!question) question = source.trim();
  const q = normalize(question);
  const a = normalize(answer);
  if (q.length < 8 || a.length < 8) return false;
  // Reject a response that simply repeats the prompt, with or without a short preamble.
  if (a === q || a.startsWith(q) && a.length <= q.length * 2.2) return true;
  if (a.includes(q) && a.length <= q.length * 2.8) return true;
  return false;
}

function hasSevereRepetition(text) {
  const lines = text.split(/\n+/).map(line => line.trim().replace(/^[-*•\d.、)）\s]+/, "").toLowerCase()).filter(line => line.length >= 12);
  const counts = new Map();
  for (const line of lines) counts.set(line, (counts.get(line) || 0) + 1);
  if ([...counts.values()].some(count => count >= 3)) return true;
  const paragraphs = text.split(/\n\s*\n/).map(x => x.trim()).filter(x => x.length >= 35);
  const unique = new Set(paragraphs);
  if (paragraphs.length >= 4 && unique.size / paragraphs.length < 0.6) return true;
  const compact = text.toLowerCase().replace(/\s+/g, " ");
  for (let size = 28; size <= 100; size += 12) {
    const sample = compact.slice(0, size);
    if (sample.length === size && compact.split(sample).length >= 4) return true;
  }
  return false;
}

function hasInvalidCitation(answer, researchContext) {
  // Do not treat ordinary bracketed list numbers as citations when no sources were supplied.
  if (!String(researchContext || "").trim()) return false;
  const available = new Set();
  for (const match of String(researchContext || "").matchAll(/^\[(\d+)\]\s+/gm)) {
    available.add(match[1]);
  }
  for (const match of String(answer || "").matchAll(/\[(\d{1,3})\]/g)) {
    if (!available.has(match[1])) return true;
  }
  return false;
}

async function releaseEngineAfterRuntimeFailure() {
  const failedEngine = engine;
  engine = null;
  MODEL_ID = "";
  if (!failedEngine || typeof failedEngine.unload !== "function") {
    return { attempted: false, completed: false };
  }

  // WebLLM also starts an asynchronous unload when its GPUDevice is lost.
  // Give that internal cleanup a short head start, then await the public unload
  // API before asking the main thread to create another WebGPU context.
  await new Promise(resolve => setTimeout(resolve, 500));
  let timeoutId;
  try {
    const unload = Promise.resolve().then(() => failedEngine.unload());
    const timeout = new Promise((_, reject) => {
      timeoutId = setTimeout(
        () => reject(new Error("WebLLMのGPUリソース解放がタイムアウトしました。")),
        5000
      );
    });
    await Promise.race([unload, timeout]);
    return { attempted: true, completed: true };
  } catch (error) {
    return {
      attempted: true,
      completed: false,
      message: error instanceof Error ? error.message : String(error)
    };
  } finally {
    if (timeoutId) clearTimeout(timeoutId);
  }
}

async function generateAnswer(messages, onToken = null) {
  const generationStartedAt = performance.now();
  let firstTokenMs = null;
  let streamedCharacters = 0;
  const requestOptions = {
    temperature: 0.35,
    top_p: 0.9,
    repetition_penalty: 1.1,
    frequency_penalty: 0.15,
    // Allow complete explanations while keeping a bounded generation budget for device stability.
    max_tokens: isMobileOrTabletDevice() ? 384 : 512,
    stream: true
  };
  let stream;
  try {
    stream = await engine.chat.completions.create({ ...requestOptions, messages });
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    if (!/Prompt tokens exceed context window size/i.test(reason)) throw error;
    // The bundled model artifact has a hard 1024-token context ceiling.
    // Retry once without long history, project notes, research excerpts, or domain packs.
    const latestInput = String(messages[messages.length - 1]?.content || "").slice(-260);
    send("stage", { message: "入力が長いため、直近の質問だけに絞って再試行しています…" });
    stream = await engine.chat.completions.create({
      ...requestOptions,
      messages: [
        { role: "system", content: "質問に日本語で直接回答してください。事実と推論を区別し、不明な点は明示してください。" },
        { role: "user", content: latestInput }
      ]
    });
  }
  let answer = "";
  for await (const chunk of stream) {
    const delta = chunk.choices?.[0]?.delta?.content;
    if (typeof delta === "string" && delta) {
      if (firstTokenMs === null) firstTokenMs = Math.round(performance.now() - generationStartedAt);
      streamedCharacters += delta.length;
      answer += delta;
      if (onToken) onToken(delta);
    }
  }
  const generationMs = Math.round(performance.now() - generationStartedAt);
  send("generationMetrics", { firstTokenMs, generationMs, streamedCharacters });
  return answer.trim();
}

async function runAgent(instruction, context, onToken = null) {
  const messages = [
    { role: "system", content: [
      "あなたはLuminousです。特定のキャラクターや専門家を演じず、自然な対話をしてください。",
      "現代の自然な日本語で、質問の言語に合わせて正確に答えてください。回答を不必要に短くせず、質問の難しさと依頼内容に見合う十分な説明をしてください。",
      "どのような入力でも、可能な範囲で必ず何らかの応答を返してください。意味が不明な場合は決めつけず、必要な点を確認してください。",
      "事実・推論・予測を区別し、根拠のない数値・日付・出典を作らないでください。",
      instruction
    ].join("\n") },
    { role: "user", content: context }
  ];
  return generateAnswer(messages, onToken);
}

const DOMAIN_GUIDANCE = {
  science: "科学・技術：数学・自然科学・情報技術・AI・プログラミング・半導体・ロボット・工学・宇宙開発・エネルギーを扱います。確立した知見、仮説、未検証の説明を区別し、単位・前提・安全制約・再現性を確認してください。概念設計と実証済み技術を混同しないでください。",
  society: "社会・経済：経済・金融・投資・経営・政治・法律・国際情勢・統計を扱います。事実・仮定・予測を厳密に分離し、時点依存情報の日付を確認してください。上昇要因だけでなく反対シナリオ・下落要因・制度上の例外も示し、投資成果を保証しないでください。",
  human: "人間・生活：心理・脳科学・健康・日常生活・人間関係を扱います。一般情報と個別判断を区別し、個人条件が不明なら一般論と明記してください。健康・安全に関する内容は慎重に扱い、診断や断定を避けてください。",
  learning: "学習・仕事：学校教育・学習・研究・文章作成・資料作成・業務改善を扱います。理解しやすい順序で説明し、必要なら前提知識・途中式・具体例を示してください。依頼された成果物の目的・条件・形式を優先してください。",
  creative: "創作・趣味：アニメ・ゲーム・映画・音楽・芸術・デザイン・物語・企画を扱います。依頼された作風・制約・目的を優先し、主観的な好みを客観的事実として扱わないでください。"
};

// Compact, curated starter knowledge for each specialist. These are stable
// concepts and reasoning frameworks, not a substitute for current sources.
const DOMAIN_KNOWLEDGE = {
  science: [
    "科学的方法：問いを定義→先行研究を確認→反証可能な仮説→測定可能な予測→対照条件を含む検証→不確実性と限界を報告。",
    "定量確認：SI単位・次元・桁・有効数字・境界条件を確認。相関は因果を意味しない。再現性、サンプル数、測定誤差、代替仮説を点検。",
    "工学・計算機：要求仕様→制約→設計→小さな実装→テスト→計測→改善。計算量とメモリ量、故障時の安全側動作、セキュリティを評価。"
  ].join("\n"),
  society: [
    "経済の基本：希少性、機会費用、限界効用、需要・供給、インセンティブ、外部性を使って仕組みを説明。名目値と実質値、ストックとフローを区別。",
    "マクロ指標：GDP、物価、雇用、金利、為替は定義・対象期間・改定を確認。単一指標だけで景気や政策効果を断定しない。",
    "制度・金融：法律や制度は国・地域・施行日で変わるため一次資料を確認。投資の見通しはシナリオとリスクを分け、利益を保証しない。"
  ].join("\n"),
  human: [
    "人間理解：個人差と状況要因を考慮し、観察事実・本人の説明・解釈を分ける。心理学の理論や集団平均を個人へそのまま当てはめない。",
    "健康情報：一般的な知識と個別の診断・治療を区別。年齢、既往歴、症状、緊急性などが不明なら断定せず、信頼できる医療情報と専門家の判断を優先。",
    "生活改善：目標を小さく具体化し、環境調整・休息・継続可能性を重視。単一の習慣や方法を万人に最適と決めつけない。"
  ].join("\n"),
  learning: [
    "学習設計：想起練習、間隔を空けた復習、例題と自力演習、誤答分析を組み合わせる。読むだけの再読より、理解を自分の言葉で説明できるか確認。",
    "問題解決：目的・既知情報・未知情報・制約を整理→小さな手順に分解→途中結果を検証→結論を単位や条件とともに確認。",
    "文章・仕事：読者と目的を定義し、結論→根拠→具体例→注意点で構成。依頼の条件、事実確認、版管理、チェックリストを活用。"
  ].join("\n"),
  creative: [
    "企画設計：目的、対象者、伝えたい体験、制約、評価基準を先に定義。独自性と分かりやすさの両方を検討。",
    "物語：人物の目的・動機・障害・選択・結果をつなぎ、因果関係と伏線の回収を確認。設定説明だけで進行を止めない。",
    "視覚表現：階層、余白、コントラスト、整列、一貫性、可読性を確認。色や装飾は意味とアクセシビリティを損なわない範囲で使う。"
  ].join("\n")
};

async function analyze(question, domain, researchContext = "", recoveryAttempt = false) {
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
    // Keep internal routing labels out of the model context. Small models tend to
    // imitate visible metadata such as "分析領域" and "解析過程" in their answers.
    // Keep the complete prompt comfortably inside the compact model's context window.
    // Preserve the end of the conversation, where the current question is stored.
    // This prebuilt WebLLM artifact reports a 1024-token context ceiling.
    // Keep prompts compact and retry once with a minimal prompt if the runtime rejects one.
    const questionContext = String(question).slice(-360);
    const boundedResearch = String(researchContext || "").slice(0, 300);
    const context = "質問：" + questionContext +
      (boundedResearch ? "\n参考資料（抜粋）：" + boundedResearch : "");

    send("stage", { message: "回答を作成しています…" });
    const selectedDomains = (Array.isArray(domain) ? domain : [domain]).filter(key => DOMAIN_GUIDANCE[key]);
    const domainNames = {
      science: "科学・技術", society: "社会・経済", human: "人間・生活",
      learning: "学習・仕事", creative: "創作・趣味"
    };
    const selectedDomainNames = selectedDomains.map(key => domainNames[key]).join("・") || "質問に応じて判断";
    const knowledgeBudgetPerDomain = selectedDomains.length
      ? Math.floor(60 / selectedDomains.length)
      : 0;
    const domainKnowledge = selectedDomains
      .map(key => DOMAIN_KNOWLEDGE[key])
      .filter(Boolean)
      .map(text => text.slice(0, knowledgeBudgetPerDomain))
      .join(" ");
    const instruction = [
      "対象分野：" + selectedDomainNames + "。必要な分野を横断し、無関係な知識は混ぜない。",
      domainKnowledge ? "基礎知識（最新事実の根拠ではない）：" + domainKnowledge : "",
      "結論を先に述べ、事実と推論を区別する。",
      "根拠のない数値・日付・出典を作らず、不明点は明示する。",
      "参考資料は抜粋が直接裏付ける範囲だけ使う。",
      "同じ論文・報道発表・転載元を複数サイトが掲載していても、独立した複数根拠として数えない。",
      "抄録・検索スニペット・書誌情報だけでは原著本文や研究の質を確認したことにならない。",
      "一次資料や独立した裏付けがない主張は未検証と明記し、正確と断定しない。資料間に矛盾があれば両方を示し、結論を保留する。"
    ].join("\n");
    let answer = await runAgent(
      instruction,
      context,
      delta => send("delta", { text: delta })
    );

    // Keep each request to one inference pass. Automatic second-pass generation
    // can nearly double latency and GPU work on small client devices.
    if (!answer || hasSevereRepetition(answer) || hasNonAnswerPattern(answer) || isQuestionEcho(answer, question) || hasInvalidCitation(answer, researchContext)) {
      throw new Error("回答の形式または出典番号を検証できませんでした。質問を短く具体的にして再試行してください。");
    }

    const critique = "品質上の制約：同一の小型ローカルモデルによる単回生成です。独立した再検証、出典本文との自動照合、専門家による確認は行っていません。参考資料は回答に使った抜粋の範囲に限られ、重要な判断では原資料と最新情報を確認してください。";
    send("result", {
      analysis: answer,
      critique,
      synthesis: answer,
      model: MODEL_ID,
      notice: "この回答は小型ローカルモデル " + MODEL_ID + " による単回生成です。独立した複数モデル検証、出典本文との自動照合、最新情報の保証はありません。重要な事実・数値・判断は原資料で確認してください。"
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    const disposed = /already been disposed|object.*disposed|device.*lost|GPU.*lost/i.test(message);
    if (disposed) {
      // Do not terminate this worker while WebLLM still owns GPU resources.
      // Explicitly unload the failed engine first; only then may the page create
      // a replacement worker and request another GPU device.
      const cleanup = await releaseEngineAfterRuntimeFailure();
      if (!recoveryAttempt) {
        send("recover", {
          message: "GPUリソースの異常を検出しました。旧モデルの解放後にAI環境を再構築します…",
          cleanupCompleted: cleanup.completed,
          cleanupMessage: cleanup.message || ""
        });
        return;
      }
      send("error", {
        operation: "analyze",
        runtimeInvalidated: true,
        cleanupCompleted: cleanup.completed,
        message: "GPUリソースの異常が再発しました。" +
          (cleanup.completed ? "旧モデルの解放は完了しました。" : "旧モデルの解放を完了できませんでした。") +
          "このページを再読み込みしてから、もう一度AIを準備してください。" +
          (cleanup.message ? " 詳細: " + cleanup.message : "")
      });
      return;
    }
    send("error", { operation: "analyze", message });
  } finally {
    busy = false;
  }
}

self.addEventListener("message", event => {
  const data = event.data || {};
  if (LOCAL_INFERENCE_DISABLED) {
    send("error", {
      operation: data.type === "init" ? "init" : "analyze",
      safetyPaused: true,
      message: "安全対策のため端末内AIを停止しています。GPUを使う処理は実行されません。"
    });
    return;
  }
  if (data.type === "init") {
    initialize();
  } else if (data.type === "analyze") {
    if (typeof data.question !== "string" || !data.question.trim()) {
      send("error", { operation: "analyze", message: "質問が空です。" });
      return;
    }
    const request = {
      question: data.question,
      domain: data.domain || "auto",
      researchContext: typeof data.researchContext === "string" ? data.researchContext.slice(0, 4000) : ""
    };
    // Serialize requests so a follow-up cannot collide with the previous inference.
    analysisQueue = analysisQueue.then(() =>
      analyze(request.question, request.domain, request.researchContext, data.recoveryAttempt === true)
    ).catch(error => {
      send("error", {
        operation: "analyze",
        message: error instanceof Error ? error.message : String(error)
      });
    });
  }
});
