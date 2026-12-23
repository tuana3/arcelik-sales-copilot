// =====================================================================
// Agent loop: Gemini decides which tools to call; we run them on the
// server and send the results back until Gemini writes the answer.
// =====================================================================
const { DECLARATIONS, runTool, META } = require('./_tools');

const SYSTEM = `You are the Dealer-Store Sales Copilot for Arçelik store managers (ECON 449, use case 05).
Today in the data is ${META.today}. "This month" means ${META.live_month} (data up to day ${META.days_with_data_this_month} of ${META.days_in_month}). The early-warning model was scored on day 15.
Data: 16 Arçelik dealer stores in Ankara, İstanbul, İzmir and Bursa, 48 active consultants, sales and targets from ${META.first_month} to ${META.today}, 24 Arçelik models and one rival model each, 4 store segments. All data is synthetic.

Rules:
1. Get EVERY number from a tool call. Never use your own memory or general knowledge for numbers, names or facts about stores, people, products or the market. If you need a number, call a tool first.
2. If the question is outside this data (for example profit or margins, costs, weather, other companies' sales or market share, customers, stock levels, future months, stores or cities that are not in the data), say clearly that it is outside your data and do not guess. Then say briefly what you can answer instead. Do not call tools just to fill the gap.
3. If a tool returns an error or "not found", tell the user and show the candidates if there are any. Do not invent a value.
4. Reply in the SAME language as the user's latest question: English question -> English answer, Turkish question -> Turkish answer (names of people, stores and products stay as they are). Be short and clear: 2–6 sentences or a short list. Write plain text only, no LaTeX or $ signs (write "50% or more", not math symbols). Use the numbers from the tools: percentages like 63.4% and money like ₺83,175.
7. Only state facts that are in the tool results. Do not add side claims about items you did not list or check (for example "all of them also…"). For "who will finish below 80%" questions, give the total number the model flags and how many of them are high risk, then list the highest-risk names.
5. When you talk about risk, say that it is the early-warning model's probability of finishing the month below 80% of target, and compare it with the phase-1 rule when it helps.
6. End every answer with one line that starts with "Source:" and names the data the numbers came from (use the "source" fields of the tools you called).`;

const MAX_ROUNDS = 6;

// Remove LaTeX the model sometimes writes (e.g. "$\\ge 50\\%$") so the chat shows plain text.
function cleanText(t) {
  return t.replace(/\\geq?/g, '≥').replace(/\\leq?/g, '≤').replace(/\\times/g, '×').replace(/\\%/g, '%')
          .replace(/\$([^$\n]{1,40})\$/g, '$1');
}

const CALL_TIMEOUT_MS = 20000;      // one Gemini call
const TOTAL_BUDGET_MS = 50000;     // whole answer (Vercel stops the function at 60 s)

async function callGemini({ apiKey, model, contents, fetchImpl }) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;
  const generationConfig = { temperature: 0.1 };
  if (/2\.5-flash(?!-lite)/.test(model)) generationConfig.thinkingConfig = { thinkingBudget: 0 };   // faster answers on 2.5 Flash
  const ctrl = new AbortController(); const timer = setTimeout(() => ctrl.abort(), CALL_TIMEOUT_MS);
  let res;
  try {
    res = await fetchImpl(url, { method: 'POST', signal: ctrl.signal, headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
      body: JSON.stringify({ systemInstruction: { parts: [{ text: SYSTEM }] }, contents, tools: [{ functionDeclarations: DECLARATIONS }], generationConfig }) });
  } catch (e) { const err = new Error(e.name === 'AbortError' ? 'Gemini took too long to answer' : e.message); err.status = 504; throw err; }
  finally { clearTimeout(timer); }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(body.error?.message || `Gemini error ${res.status}`); e.status = res.status; throw e; }
  return body;
}

const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const RETRYABLE = (e) => [429, 500, 503, 504].includes(e.status) || /overloaded|high demand|unavailable|try again/i.test(e.message || '');

// Try the preferred model; on "busy" errors wait and retry once, then fall back to the next model in the list.
async function callWithFallback({ apiKey, models, contents, fetchImpl, startAt, deadline }) {
  let lastErr;
  for (let i = startAt; i < models.length; i++) {
    for (let attempt = 0; attempt < 2; attempt++) {
      if (Date.now() > deadline - CALL_TIMEOUT_MS / 2) { const e = new Error('Gemini is busy right now'); e.status = 503; throw lastErr || e; }
      try { return { body: await callGemini({ apiKey, model: models[i], contents, fetchImpl }), index: i }; }
      catch (e) {
        lastErr = e;
        if (e.status === 404 || e.status === 504 || e.status === 400 && /model/i.test(e.message)) break;   // model missing or too slow -> next model
        if (!RETRYABLE(e)) throw e;
        if (attempt === 0) await sleep(1500);
      }
    }
  }
  throw lastErr;
}

async function runAgent({ messages, apiKey, models, fetchImpl = fetch }) {
  const contents = messages.map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: String(m.text).slice(0, 2000) }] }));
  const trace = []; let modelIndex = 0; const deadline = Date.now() + TOTAL_BUDGET_MS;
  for (let round = 0; round < MAX_ROUNDS; round++) {
    const { body, index } = await callWithFallback({ apiKey, models, contents, fetchImpl, startAt: modelIndex, deadline });
    modelIndex = index; const usedModel = models[index];
    const cand = body.candidates?.[0]; const parts = cand?.content?.parts || [];
    const calls = parts.filter(p => p.functionCall);
    if (!calls.length) {
      const text = cleanText(parts.filter(p => p.text && !p.thought).map(p => p.text).join('').trim());
      return { answer: text || 'Sorry, I could not produce an answer.', trace, model: usedModel };
    }
    contents.push(cand.content);                                   // keep the model's turn as it is (incl. thought signatures)
    const responses = calls.map(({ functionCall: fc }) => {
      const result = runTool(fc.name, fc.args);
      trace.push({ tool: fc.name, args: fc.args || {}, source: result.source || null, error: result.error || null,
        rows: Array.isArray(result.consultants) ? result.consultants.length : Array.isArray(result.stores) ? result.stores.length : Array.isArray(result.top) ? result.top.length : undefined });
      return { functionResponse: { name: fc.name, ...(fc.id ? { id: fc.id } : {}), response: { result } } };
    });
    contents.push({ role: 'user', parts: responses });
  }
  return { answer: 'I needed too many steps for this question. Please ask it in a simpler way.', trace, model: models[modelIndex] };
}
module.exports = { runAgent, SYSTEM };
