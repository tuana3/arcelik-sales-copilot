// Vercel serverless function: POST /api/chat
// The Gemini API key lives ONLY here, in the GEMINI_API_KEY environment variable (Vercel settings) — never in the browser or in GitHub.
const { runAgent } = require('./_agent');

const hits = new Map();                       // simple rate limit per IP (per server instance)
const LIMIT = 30, WINDOW_MS = 10 * 60 * 1000;

module.exports = async (req, res) => {
  if (req.method !== 'POST') return res.status(405).json({ error: 'Use POST' });
  const body = typeof req.body === 'string' ? JSON.parse(req.body || '{}') : (req.body || {});
  if (process.env.APP_PASSWORD && body.password !== process.env.APP_PASSWORD) return res.status(401).json({ error: 'Wrong or missing access code' });
  if (!process.env.GEMINI_API_KEY) return res.status(500).json({ error: 'Server is missing GEMINI_API_KEY' });
  const ip = (req.headers['x-forwarded-for'] || '').split(',')[0] || 'local', now = Date.now();
  const h = (hits.get(ip) || []).filter(t => now - t < WINDOW_MS); h.push(now); hits.set(ip, h);
  if (h.length > LIMIT) return res.status(429).json({ error: 'Too many questions — please wait a few minutes.' });
  const messages = Array.isArray(body.messages) ? body.messages.slice(-12) : [];
  if (!messages.length || messages[messages.length - 1].role !== 'user') return res.status(400).json({ error: 'No question' });
  if (String(messages[messages.length - 1].text).length > 1500) return res.status(400).json({ error: 'Question is too long' });
  const models = (process.env.GEMINI_MODEL ? [process.env.GEMINI_MODEL] : []).concat(['gemini-2.5-flash', 'gemini-flash-latest', 'gemini-2.5-flash-lite', 'gemini-flash-lite-latest']);
  try {
    const out = await runAgent({ messages, apiKey: process.env.GEMINI_API_KEY, models });
    return res.status(200).json(out);
  } catch (e) {
    const code = e.status === 429 ? 429 : 502;
    return res.status(code).json({ error: code === 429 ? 'The free Gemini quota is used up for now — please try again in a minute.' : 'The AI service is busy right now (Google side). Please try again in a few seconds. Details: ' + e.message });
  }
};
