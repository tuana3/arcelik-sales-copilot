// =====================================================================
// Agent tools: every number the copilot gives comes from one of these
// functions. They read data/agent_data.json (built by the phase-2
// notebook + build_agent_data.py) and run the phase-2 model.
// =====================================================================
const D = require('../data/agent_data.json');
const LIVE = D.meta.live_month, TODAY = D.meta.today, M = D.model;

const norm = (s) => String(s || '').toLocaleLowerCase('tr-TR')
  .replace(/ç/g, 'c').replace(/ğ/g, 'g').replace(/ı/g, 'i').replace(/i̇/g, 'i').replace(/ö/g, 'o').replace(/ş/g, 's').replace(/ü/g, 'u')
  .replace(/[^a-z0-9]+/g, ' ').trim();
const pct = (x) => x == null ? null : Math.round(x * 1000) / 10;   // 0.6338 -> 63.4 (percent)
const tl = (x) => x == null ? null : Math.round(x);
const SRC = {
  pred: `arcelik_predictions — early-warning model (${M.name}), scored on day 15 of ${LIVE}`,
  sales: `arcelik_sales + arcelik_targets — ${LIVE}-01 to ${TODAY}`,
  seg: 'arcelik_store_segments — k-means store profiles, last 12 full months (Nov 2025 – Oct 2026)',
  hist: 'arcelik_sales + arcelik_targets — finished months',
  model: `phase-2 model page — test months ${M.test.period}`,
  prod: 'arcelik_sales — units and net sales by model',
  rival: 'arcelik_products + arcelik_competitors',
};

// ---------- lookups ----------
function findStore(q) {
  const n = norm(q); if (!n) return { error: 'No store given.' };
  const hits = D.stores.filter(s => norm(s.store_id) === n || norm(s.store_name) === n || norm(s.store_name).includes(n) || n.includes(norm(s.store_name).split(' ').slice(1).join(' ')));
  if (hits.length === 1) return { store: hits[0] };
  if (hits.length > 1) return { error: `"${q}" matches several stores`, candidates: hits.map(s => s.store_name) };
  return { error: `No store called "${q}" in the data.`, known_stores: D.stores.map(s => s.store_name) };
}
function findConsultant(q) {
  const n = norm(q); if (!n) return { error: 'No consultant given.' };
  let hits = D.consultants.filter(c => norm(c.consultant_id) === n || norm(c.name) === n);
  if (!hits.length) hits = D.consultants.filter(c => norm(c.name).split(' ').some(p => p === n) || norm(c.name).includes(n));
  if (hits.length === 1) return { c: hits[0] };
  if (hits.length > 1) return { error: `"${q}" matches several consultants`, candidates: hits.map(c => `${c.name} (${c.store_name})`) };
  return { error: `No active consultant called "${q}" in ${LIVE}. (Only the 48 consultants active this month can be looked up.)` };
}
const cityOk = (city, x) => !city || norm(x.city) === norm(city);
const consRow = (c) => ({ name: c.name, store: c.store_name, city: c.city, risk_pct: pct(c.risk), risk_level: c.risk_level,
  model_flag: !!c.model_flag, achievement_today_pct: pct(c.achievement_today), phase1_rule_flag: !!c.rule_flag_today,
  projected_month_end_pct: pct(c.features.projected_ach), sales_mtd_tl: tl(c.sales_mtd), target_month_tl: tl(c.target_month), needed_per_day_tl: tl(c.needed_per_day) });

// ---------- model ----------
function riskFromFeatures(f) {
  let z = M.intercept;
  M.features.forEach((k, i) => { z += M.coef[i] * ((f[k] - M.mean[i]) / M.scale[i]); });
  return 1 / (1 + Math.exp(-z));
}

// ---------- tools ----------
const TOOLS = {
  list_consultants_at_risk({ level = 'flagged', city, store } = {}) {
    let rows = D.consultants.filter(c => cityOk(city, c));
    if (store) { const s = findStore(store); if (s.error) return s; rows = rows.filter(c => c.store_id === s.store.store_id); }
    const all = rows.length;
    if (level === 'high') rows = rows.filter(c => c.risk_level === 'high');
    else if (level === 'watch') rows = rows.filter(c => c.risk_level === 'watch');
    else if (level === 'flagged') rows = rows.filter(c => c.model_flag);
    else if (level === 'rule') rows = rows.filter(c => c.rule_flag_today);
    rows.sort((a, b) => b.risk - a.risk);
    return { month: LIVE, data_up_to: TODAY, scope: { city: city || 'all', store: store || 'all', consultants_in_scope: all },
      level, count: rows.length, high_risk_count: rows.filter(c => c.risk_level === 'high').length,
      definitions: `model_flag = risk >= ${pct(M.threshold)}% (threshold set from costs); high = risk >= ${pct(M.high_risk)}%; phase1_rule_flag = achievement today < 80%`,
      consultants: rows.map(consRow), source: SRC.pred };
  },
  get_consultant({ name }) {
    const f = findConsultant(name); if (f.error) return f; const c = f.c;
    const hist = D.consultant_history.filter(h => h.consultant_id === c.consultant_id).slice(-6).map(h => ({ month: h.month, achievement_pct: pct(h.achievement) }));
    return { ...consRow(c), tenure_months: c.tenure_months,
      model_inputs_day15: Object.fromEntries(M.features.map(k => [M.labels[k], c.features[k] == null ? null : (['pace15', 'projected_ach', 'last_ach', 'avg_ach_3m', 'store_pace15', 'bundle_rate15'].includes(k) ? pct(c.features[k]) + '%' : Math.round(c.features[k] * 100) / 100)])),
      last_6_months: hist, source: `${SRC.pred}; ${SRC.hist}` };
  },
  get_store({ store }) {
    const f = findStore(store); if (f.error) return f; const s = f.store, t = s.this_month;
    const reasons = [];
    if (t.achievement_today < 0.8) reasons.push(`store sales are ${pct(t.achievement_today)}% of the pro-rated target (phase-1 rule: below 80%)`);
    if (s.model_flagged) reasons.push(`${s.model_flagged} of ${s.consultants} consultants are flagged by the early-warning model (${s.high_risk} high risk)`);
    const isKS = s.recommended_bundle.startsWith('Kitchen'), rateNow = isKS ? t.ks_bundle_rate : t.wd_bundle_rate, rateSeg = isKS ? s.segment_avg_12m.ks_bundle_rate : s.segment_avg_12m.wd_bundle_rate;
    if (rateNow != null && rateNow < rateSeg) reasons.push(`its ${isKS ? 'Kitchen Set' : 'Washer + Dryer'} bundle rate this month (${pct(rateNow)}%) is below its segment's 12-month average (${pct(rateSeg)}%)`);
    const team = D.consultants.filter(c => c.store_id === s.store_id).sort((a, b) => b.risk - a.risk).map(consRow);
    return { store: s.store_name, city: s.city, month: LIVE, data_up_to: TODAY, flagged: reasons.length > 0, flag_reasons: reasons,
      sales_mtd_tl: tl(t.sales_mtd), target_month_tl: tl(t.target_month), achievement_today_pct: pct(t.achievement_today),
      segment: s.segment, recommended_bundle: s.recommended_bundle, recommended_action: s.segment_action,
      bundle_rate_this_month_pct: pct(rateNow), bundle_rate_segment_avg_pct: pct(rateSeg), team,
      source: `${SRC.sales}; ${SRC.pred}; ${SRC.seg}` };
  },
  compare_store_pace({ store }) {
    const f = findStore(store); if (f.error) return f; const s = f.store, t = s.this_month;
    const d = (a, b) => (a == null || !b) ? null : Math.round((a / b - 1) * 1000) / 10;
    return { store: s.store_name, segment: s.segment, month: LIVE, days_with_data: t.days_with_data,
      pace_definition: 'transactions per consultant per working day',
      this_month: { pace: t.pace_tx_per_consultant_day, avg_basket_tl: t.avg_basket, wd_bundle_rate_pct: pct(t.wd_bundle_rate), ks_bundle_rate_pct: pct(t.ks_bundle_rate), achievement_today_pct: pct(t.achievement_today) },
      own_last_12_months: { pace: s.profile_12m.pace_tx_per_consultant_day, avg_basket_tl: s.profile_12m.avg_basket, wd_bundle_rate_pct: pct(s.profile_12m.wd_bundle_rate), ks_bundle_rate_pct: pct(s.profile_12m.ks_bundle_rate) },
      segment_average_12m: { pace: s.segment_avg_12m.pace_tx_per_consultant_day, avg_basket_tl: s.segment_avg_12m.avg_basket, wd_bundle_rate_pct: pct(s.segment_avg_12m.wd_bundle_rate), ks_bundle_rate_pct: pct(s.segment_avg_12m.ks_bundle_rate) },
      pace_vs_segment_pct: d(t.pace_tx_per_consultant_day, s.segment_avg_12m.pace_tx_per_consultant_day), basket_vs_segment_pct: d(t.avg_basket, s.segment_avg_12m.avg_basket),
      note: 'The first half of November is usually weaker (Black Friday is in the second half), so a lower pace on day 16 is partly seasonal.',
      source: `${SRC.sales}; ${SRC.seg}` };
  },
  list_stores({ sort_by = 'achievement_today', city, segment } = {}) {
    let rows = D.stores.filter(s => cityOk(city, s) && (!segment || norm(s.segment).includes(norm(segment))));
    const key = { achievement_today: s => s.this_month.achievement_today, model_flagged: s => -s.model_flagged, sales_mtd: s => -s.this_month.sales_mtd, revenue_12m: s => -s.profile_12m.revenue }[sort_by] || (s => s.this_month.achievement_today);
    rows = rows.slice().sort((a, b) => key(a) - key(b));
    return { month: LIVE, data_up_to: TODAY, sort_by, count: rows.length, stores: rows.map(s => ({ store: s.store_name, city: s.city, segment: s.segment,
      achievement_today_pct: pct(s.this_month.achievement_today), sales_mtd_tl: tl(s.this_month.sales_mtd), model_flagged: s.model_flagged, high_risk: s.high_risk,
      consultants: s.consultants, revenue_12m_tl: tl(s.profile_12m.revenue), recommended_bundle: s.recommended_bundle })), source: `${SRC.sales}; ${SRC.pred}; ${SRC.seg}` };
  },
  get_segments({ segment } = {}) {
    let segs = D.segments; if (segment) segs = segs.filter(s => norm(s.name).includes(norm(segment)));
    if (!segs.length) return { error: `No segment "${segment}". Segments: ${D.segments.map(s => s.name).join(', ')}` };
    const nameOf = Object.fromEntries(D.stores.map(s => [s.store_id, s.store_name]));
    return { k: D.segments.length, segments: segs.map(s => ({ name: s.name, stores: s.stores.map(x => nameOf[x]), store_count: s.n_stores, revenue_12m_tl: tl(s.revenue),
      revenue_share_pct: pct(s.revenue_share), avg_basket_tl: tl(s.avg_basket), pace: Math.round(s.pace * 100) / 100, premium_share_pct: pct(s.premium_share),
      recommended_bundle: s.bundle, action: s.action, upside_if_bundle_rate_plus_2pp_tl: tl(s.upside_2pp) })), source: SRC.seg };
  },
  predict_what_if({ consultant, pace15_pct, absent_days15, last_month_achievement_pct, tenure_months, momentum } = {}) {
    let f, base = null, who = 'a hypothetical consultant (other inputs = average)';
    if (consultant) { const r = findConsultant(consultant); if (r.error) return r; f = { ...r.c.features }; base = r.c.risk; who = r.c.name; }
    else f = Object.fromEntries(M.features.map((k, i) => [k, M.mean[i]]));
    const changed = {};
    if (pace15_pct != null) { const p = pace15_pct / 100; f.projected_ach = f.pace15 ? f.projected_ach * p / f.pace15 : p; f.pace15 = p; changed.pace15_pct = pace15_pct; }
    if (absent_days15 != null) { f.absent_days15 = absent_days15; changed.absent_days15 = absent_days15; }
    if (last_month_achievement_pct != null) { f.last_ach = last_month_achievement_pct / 100; changed.last_month_achievement_pct = last_month_achievement_pct; }
    if (tenure_months != null) { f.tenure = tenure_months; changed.tenure_months = tenure_months; }
    if (momentum != null) { f.momentum = momentum; changed.momentum = momentum; }
    const risk = riskFromFeatures(f);
    return { who, changed_inputs: changed, risk_before_pct: pct(base), risk_after_pct: pct(risk), flag_after: risk >= M.threshold,
      risk_level_after: risk >= M.high_risk ? 'high' : risk >= M.threshold ? 'watch' : 'low',
      note: 'Changing pace on day 15 also scales the projected month-end achievement in the same proportion.',
      source: `phase-2 ${M.name} (trained on ${M.trained_on}), run live for this what-if` };
  },
  get_model_info() {
    const drivers = M.features.map((k, i) => ({ feature: M.labels[k], coefficient: Math.round(M.coef[i] * 100) / 100 })).sort((a, b) => Math.abs(b.coefficient) - Math.abs(a.coefficient));
    return { predicts: 'probability that a consultant finishes the month below 80% of target, using data up to day 15', model: M.name,
      threshold_pct: pct(M.threshold), threshold_reason: `a missed weak month costs ${M.cost_fn}x an unnecessary coaching talk; threshold minimises cost on validation months`,
      test_period: M.test.period, test_rows: M.test.rows, results_on_test: M.test.results, drivers_standardised_coefficients: drivers, source: SRC.model };
  },
  top_products({ month, city, store, category, n = 5, by = 'units' } = {}) {
    const mm = month || LIVE; const C = D.product_month_cols; const iM = C.indexOf('month'), iS = C.indexOf('store_id'), iP = C.indexOf('product_id'), iU = C.indexOf('units'), iV = C.indexOf('sales');
    if (!D.product_month.some(r => r[iM] === mm)) return { error: `No sales data for ${mm}. Data covers ${D.meta.first_month} to ${LIVE} (up to ${TODAY}).` };
    let sids = null;
    if (store) { const s = findStore(store); if (s.error) return s; sids = new Set([s.store.store_id]); }
    else if (city) sids = new Set(D.stores.filter(s => cityOk(city, s)).map(s => s.store_id));
    if (sids && !sids.size) return { error: `No stores in city "${city}". Cities: Ankara, İstanbul, İzmir, Bursa.` };
    const prod = Object.fromEntries(D.products.map(p => [p.product_id, p])); const agg = {};
    D.product_month.forEach(r => { if (r[iM] !== mm || (sids && !sids.has(r[iS]))) return; const p = prod[r[iP]];
      if (category && !norm(p.category).includes(norm(category))) return; (agg[r[iP]] = agg[r[iP]] || { units: 0, sales: 0 }); agg[r[iP]].units += r[iU]; agg[r[iP]].sales += r[iV]; });
    const rows = Object.entries(agg).map(([id, v]) => ({ product_id: id, model: prod[id].model, category: prod[id].category, units: v.units, net_sales_tl: tl(v.sales) }))
      .sort((a, b) => by === 'sales' ? b.net_sales_tl - a.net_sales_tl : b.units - a.units).slice(0, Math.min(n, 24));
    const B = D.bundle_month_cols, bM = B.indexOf('month'), bS = B.indexOf('store_id'), bT = B.indexOf('bundle_type'), bN = B.indexOf('bundles'); const bundles = {};
    D.bundle_month.forEach(r => { if (r[bM] === mm && (!sids || sids.has(r[bS]))) bundles[r[bT]] = (bundles[r[bT]] || 0) + r[bN]; });
    return { month: mm, partial_month: mm === LIVE ? `data up to ${TODAY}` : false, scope: { city: city || 'all', store: store || 'all', category: category || 'all' }, ranked_by: by, top: rows, bundles_sold: bundles, source: SRC.prod };
  },
  compare_with_rival({ model }) {
    const n = norm(model); const p = D.products.find(x => norm(x.product_id) === n || norm(x.model) === n) || D.products.find(x => norm(x.model).includes(n));
    if (!p) return { error: `No Arçelik model "${model}" in the data.` };
    const r = D.competitors.find(c => c.arcelik_product_id === p.product_id);
    return { arcelik: p, rival: r, price_gap_pct: Math.round((p.list_price_tl / r.price_tl - 1) * 1000) / 10, flag_more_than_10pct_more_expensive: p.list_price_tl / r.price_tl - 1 >= 0.10, source: SRC.rival };
  },
  get_sales_history({ store, consultant, from_month, to_month } = {}) {
    let rows, who;
    if (consultant) { const f = findConsultant(consultant); if (f.error) return f; who = f.c.name; rows = D.consultant_history.filter(h => h.consultant_id === f.c.consultant_id); }
    else if (store) { const f = findStore(store); if (f.error) return f; who = f.store.store_name; rows = D.store_history.filter(h => h.store_id === f.store.store_id); }
    else return { error: 'Give a store or a consultant.' };
    rows = rows.filter(h => (!from_month || h.month >= from_month) && (!to_month || h.month <= to_month));
    return { who, months: rows.map(h => ({ month: h.month, sales_tl: tl(h.sales), target_tl: tl(h.target), achievement_pct: pct(h.achievement) })),
      note: `Finished months only (${D.meta.first_month} to the month before ${LIVE}). Sales are net of discounts; no cost or profit data exists.`, source: SRC.hist };
  },
};

// ---------- declarations for Gemini (function calling) ----------
const S = (description, extra = {}) => ({ type: 'STRING', description, ...extra });
const N = (description) => ({ type: 'NUMBER', description });
const DECLARATIONS = [
  { name: 'list_consultants_at_risk', description: `List consultants by early-warning risk of finishing ${LIVE} below 80% of target (model scored on day 15), with their phase-1 rule flag. Use for "who is on track to finish below 80%", "who needs coaching".`,
    parameters: { type: 'OBJECT', properties: { level: S('flagged (model flag, default), high (risk>=50%), watch, rule (phase-1 rule: below 80% today), all', { enum: ['flagged', 'high', 'watch', 'rule', 'all'] }), city: S('Ankara, İstanbul, İzmir or Bursa'), store: S('store name or id') } } },
  { name: 'get_consultant', description: 'Look up one consultant this month: risk, achievement today, needed sales per day, model inputs, last 6 months.', parameters: { type: 'OBJECT', properties: { name: S('consultant name or id') }, required: ['name'] } },
  { name: 'get_store', description: 'Look up one store this month: why it is flagged (rule, model, bundle rate), its segment, recommended bundle and action, and its team.', parameters: { type: 'OBJECT', properties: { store: S('store name, district or id, e.g. Kızılay or ANK-01') }, required: ['store'] } },
  { name: 'compare_store_pace', description: "Compare a store's pace (transactions per consultant-day), basket and bundle rates this month with its own last 12 months and its segment (store profile) average.", parameters: { type: 'OBJECT', properties: { store: S('store name, district or id') }, required: ['store'] } },
  { name: 'list_stores', description: 'Rank stores this month.', parameters: { type: 'OBJECT', properties: { sort_by: S('achievement_today (lowest first), model_flagged, sales_mtd, revenue_12m', { enum: ['achievement_today', 'model_flagged', 'sales_mtd', 'revenue_12m'] }), city: S('city'), segment: S('segment name') } } },
  { name: 'get_segments', description: 'Store segments (profiles) from the clustering model: stores, size, value, recommended bundle and action.', parameters: { type: 'OBJECT', properties: { segment: S('optional segment name') } } },
  { name: 'predict_what_if', description: 'Run the early-warning model for a what-if case: change one consultant\'s day-15 inputs (or use an average consultant) and get the new risk.', parameters: { type: 'OBJECT', properties: { consultant: S('consultant name; omit for an average consultant'), pace15_pct: N('pace on day 15 in % of pro-rated target, e.g. 90'), absent_days15: N('absent days in days 1–15'), last_month_achievement_pct: N("last month's achievement in %"), tenure_months: N('tenure in months'), momentum: N('days 9–15 vs 1–8 sales rate, 1 = flat') } } },
  { name: 'get_model_info', description: 'How the early-warning model works and how it did on held-out test months vs the phase-1 rule baseline; threshold and main drivers.', parameters: { type: 'OBJECT', properties: {} } },
  { name: 'top_products', description: 'Best-selling Arçelik models and bundle counts for a month (YYYY-MM), optionally by city, store or category.', parameters: { type: 'OBJECT', properties: { month: S('YYYY-MM, default this month'), city: S('city'), store: S('store'), category: S('category, e.g. Washing Machine'), n: N('how many, default 5'), by: S('units or sales', { enum: ['units', 'sales'] }) } } },
  { name: 'compare_with_rival', description: 'Side-by-side specs and price of an Arçelik model vs its rival model, and the price gap.', parameters: { type: 'OBJECT', properties: { model: S('Arçelik model name or product id, e.g. WM-03') }, required: ['model'] } },
  { name: 'get_sales_history', description: 'Monthly sales, target and achievement for a store or a consultant (finished months).', parameters: { type: 'OBJECT', properties: { store: S('store'), consultant: S('consultant'), from_month: S('YYYY-MM'), to_month: S('YYYY-MM') } } },
];
function runTool(name, args) {
  if (!TOOLS[name]) return { error: `Unknown tool ${name}` };
  try { return TOOLS[name](args || {}); } catch (e) { return { error: 'Tool failed: ' + e.message }; }
}
module.exports = { TOOLS, DECLARATIONS, runTool, META: D.meta };
