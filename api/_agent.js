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
4. Answer in the user's language (Turkish or English). Be short and clear: 2–6 sentences or a short list. Use the numbers from the tools (percentages with % and money with ₺).
5. When you talk about risk, say that it is the early-warning model's probability of finishing the month below 80% of target, and compare it with the phase-1 rule when it helps.
6. End every answer with one line that starts with "Source:" and names the data the numbers came from (use the "source" fields of the tools you called).`;

const MAX_ROUNDS = 6;

async function callGemini({ apiKey, model, contents, fetchImpl }) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;
  const res = await fetchImpl(url, { method: 'POST', headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
    body: JSON.stringify({ systemInstruction: { parts: [{ text: SYSTEM }] }, contents,
      tools: [{ functionDeclarations: DECLARATIONS }], generationConfig: { temperature: 0.1 } }) });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(body.error?.message || `Gemini error ${res.status}`); e.status = res.status; throw e; }
  return body;
}

const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const RETRYABLE = (e) => [429, 500, 503, 504].includes(e.status) || /overloaded|high demand|unavailable|try again/i.test(e.message || '');

// Try the preferred model; on "busy" errors wait and retry once, then fall back to the next model in the list.
async function callWithFallback({ apiKey, models, contents, fetchImpl, startAt }) {
  let lastErr;
  for (let i = startAt; i < models.length; i++) {
    for (let attempt = 0; attempt < 2; attempt++) {
      try { return { body: await callGemini({ apiKey, model: models[i], contents, fetchImpl }), index: i }; }
      catch (e) {
        lastErr = e;
        if (e.status === 404 || e.status === 400 && /model/i.test(e.message)) break;   // model name not available -> next model
        if (!RETRYABLE(e)) throw e;
        if (attempt === 0) await sleep(1500);
      }
    }
  }
  throw lastErr;
}

async function runAgent({ messages, apiKey, models, fetchImpl = fetch }) {
  const contents = messages.map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: String(m.text).slice(0, 2000) }] }));
  const trace = []; let modelIndex = 0;
  for (let round = 0; round < MAX_ROUNDS; round++) {
    const { body, index } = await callWithFallback({ apiKey, models, contents, fetchImpl, startAt: modelIndex });
    modelIndex = index; const usedModel = models[index];
    const cand = body.candidates?.[0]; const parts = cand?.content?.parts || [];
    const calls = parts.filter(p => p.functionCall);
    if (!calls.length) {
      const text = parts.filter(p => p.text && !p.thought).map(p => p.text).join('').trim();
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
