/* ═══════════════════════════════════════════════════════════════════════════
   x.ANTIGRAVITY PRIME V18 — ES6 MISSION CONTROL ENGINE
   Zero-Build Pure ES6 • WebSocket /ws/live + 2.5s Fetch Fallback • Retina Canvas
   ═══════════════════════════════════════════════════════════════════════════ */

const MAJOR_COINS = ['BTC', 'ETH', 'SOL', 'AVAX', 'LINK', 'SUI', 'NEAR', 'ADA', 'ARB', 'DOT'];
const ALPHA_COINS = ['WCT', 'INIT', 'KAIA'];
const ALL_13_COINS = [...MAJOR_COINS, ...ALPHA_COINS];
const ALPHA_SET = new Set(ALPHA_COINS);

const STORAGE_KEYS = {
  API_BASE: 'v18_api_base',
  APP_PIN: 'v18_app_pin',
  SNAPSHOT: 'v18_cached_snapshot_v1',
  CHECKLIST: 'v18_golive_checklist_v1'
};

// ── Clean Utility Helpers ──────────────────────────────────────────────────
function num(val, fallback = 0) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function coinFromSymbol(sym) {
  if (!sym) return 'UNKNOWN';
  return String(sym).split('/')[0].split(':')[0].trim().toUpperCase();
}

function fullPerpSymbol(symOrCoin) {
  const raw = String(symOrCoin || '').trim();
  if (raw.includes('/')) return raw;
  return `${raw.toUpperCase()}/USDT:USDT`;
}

function fmtUsd(val, decimals = 2, signed = false) {
  const n = num(val, 0);
  const absStr = Math.abs(n).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals
  });
  if (signed) {
    return `${n >= 0 ? '+' : '-'}$${absStr}`;
  }
  return `${n < 0 ? '-' : ''}$${absStr}`;
}

function fmtPrice(p) {
  const n = num(p, 0);
  if (n === 0) return '0.00';
  if (n >= 1000) return n.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 2 });
  if (n >= 10) return n.toFixed(3);
  if (n >= 1) return n.toFixed(4);
  if (n >= 0.05) return n.toFixed(5);
  return n.toFixed(6);
}

function fmtDurationSince(openedAtOrEpoch) {
  if (!openedAtOrEpoch) return 'LIVE';
  let tsMs = 0;
  if (typeof openedAtOrEpoch === 'number') {
    tsMs = openedAtOrEpoch > 1e12 ? openedAtOrEpoch : openedAtOrEpoch * 1000;
  } else {
    const parsed = Date.parse(String(openedAtOrEpoch));
    if (!Number.isNaN(parsed)) tsMs = parsed;
  }
  if (!tsMs) return 'LIVE';
  const diffSec = Math.max(0, Math.floor((Date.now() - tsMs) / 1000));
  if (diffSec < 60) return `${diffSec}s`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m`;
}

function fmtShortTime(isoStr) {
  if (!isoStr) return '';
  try {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr).slice(0, 16);
    const mon = d.toLocaleString('en-US', { month: 'short' });
    const day = d.getDate();
    const hh = String(d.getHours()).padStart(2, '0');
    const mm = String(d.getMinutes()).padStart(2, '0');
    return `${mon} ${day}, ${hh}:${mm}`;
  } catch {
    return '';
  }
}

// ── Endpoint Auto-Detection (Works on :8580/app, LAN IP, Cloud HTTPS & Capacitor)
function sanitizeApiBase(urlStr) {
  if (!urlStr) return '';
  let clean = String(urlStr).trim().replace(/\/+$/, '');
  clean = clean.replace(/\/app(\/index\.html)?$/i, '');
  return clean;
}

function detectAutoApiBase() {
  const { protocol, origin, port, pathname } = window.location;
  if (protocol === 'http:' || protocol === 'https:') {
    if (port === '8580' || pathname.startsWith('/app')) {
      return origin;
    }
  }
  return 'http://127.0.0.1:8580';
}

function getEffectiveApiBase() {
  const saved = sanitizeApiBase(localStorage.getItem(STORAGE_KEYS.API_BASE) || '');
  return saved || detectAutoApiBase();
}

// ── Central Reactive State ─────────────────────────────────────────────────
const state = {
  activeTab: 'pulse',
  apiBase: getEffectiveApiBase(),
  appPin: localStorage.getItem(STORAGE_KEYS.APP_PIN) || '',
  connMode: 'syncing', // 'ws' | 'poll' | 'offline' | 'syncing'
  lastWsMsgAt: 0,
  lastEquityRendered: null,

  chartRange: '50', // '50' | '150' | 'all'
  scrubIndex: null,

  radarFilter: 'ALL', // 'ALL' | 'MAJOR' | 'ALPHA'
  radarSort: 'SPIKE', // 'SPIKE' | 'BOX'

  ledgerFilter: 'ALL', // 'ALL' | 'WIN' | 'LOSS'

  checklist: loadChecklist(),
  configDirty: false,

  overview: {
    capital: 102.06,
    initialCapital: 100.0,
    unrealizedPnl: 0.10,
    totalEquity: 102.16,
    realizedPnl: 2.06,
    roiPct: 2.16,
    wins: 222,
    losses: 229,
    winRate: 49.2,
    totalFees: 6.49,
    profitFactor: 1.18,
    liveMode: false,
    equityCurve: [
      { label: 'Start', equity: 100.0 },
      { label: 'T#150', equity: 100.85 },
      { label: 'T#300', equity: 101.42 },
      { label: 'T#451', equity: 102.06 },
      { label: 'LIVE', equity: 102.16 }
    ],
    trades: []
  },

  positions: [],

  radar: ALL_13_COINS.map((coin) => ({
    coin,
    symbol: `${coin}/USDT:USDT`,
    tier: ALPHA_SET.has(coin) ? 'ALPHA' : 'MAJOR',
    price: 0,
    volSpike: 1.0,
    volThreshold: ALPHA_SET.has(coin) ? 2.3 : 2.15,
    boxPct: 50,
    hasOpenPos: false,
    openSide: null
  })),

  health: {
    engineAlive: true,
    guardianAlive: true,
    apiAlive: true,
    cpuPct: 14,
    memPct: 68,
    batteryPct: 100,
    powerPlugged: true,
    uptimeText: 'ACTIVE'
  },

  config: {
    risk_per_trade_pct: 4.5,
    major_tier_risk_pct: 8.0,
    aplus_major_risk_pct: 12.0,
    vol_spike_multiplier: 2.3,
    major_vol_spike_multiplier: 2.15,
    max_open_positions: 3,
    leverage: 5,
    max_daily_loss_pct: 5.0,
    live_mode: false
  }
};

function loadChecklist() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEYS.CHECKLIST) || '{}');
    return {
      vps: Boolean(raw.vps),
      ip: Boolean(raw.ip),
      bnb: Boolean(raw.bnb),
      audit: Boolean(raw.audit),
      dd: Boolean(raw.dd)
    };
  } catch {
    return { vps: false, ip: false, bnb: false, audit: false, dd: false };
  }
}

function saveChecklist() {
  try {
    localStorage.setItem(STORAGE_KEYS.CHECKLIST, JSON.stringify(state.checklist));
  } catch { /* ignore quota errors */ }
}

function hydrateCachedSnapshot() {
  try {
    const cached = JSON.parse(localStorage.getItem(STORAGE_KEYS.SNAPSHOT) || 'null');
    if (!cached) return;
    if (cached.overview) state.overview = { ...state.overview, ...cached.overview };
    if (Array.isArray(cached.positions)) state.positions = cached.positions;
    if (Array.isArray(cached.radar) && cached.radar.length) state.radar = cached.radar;
    if (cached.health) state.health = { ...state.health, ...cached.health };
    if (cached.config) state.config = { ...state.config, ...cached.config };
  } catch { /* ignore */ }
}

function persistSnapshot() {
  try {
    localStorage.setItem(
      STORAGE_KEYS.SNAPSHOT,
      JSON.stringify({
        overview: state.overview,
        positions: state.positions,
        radar: state.radar,
        health: state.health,
        config: state.config
      })
    );
  } catch { /* ignore */ }
}

// ── Polymorphic API Schema Normalizers ─────────────────────────────────────
function normalizePositions(raw) {
  if (!raw) return state.positions;
  let items = [];

  const unwrapped = raw.positions ?? raw.active_positions ?? raw.data ?? raw;
  if (Array.isArray(unwrapped)) {
    items = unwrapped;
  } else if (unwrapped && typeof unwrapped === 'object') {
    items = Object.entries(unwrapped).map(([sym, obj]) => ({
      ...(typeof obj === 'object' ? obj : {}),
      symbol: obj?.symbol || sym
    }));
  }

  return items
    .filter((p) => p && (p.symbol || p.coin))
    .map((p) => {
      const symbol = fullPerpSymbol(p.symbol || p.coin);
      const coin = coinFromSymbol(symbol);
      const side = String(p.side || 'BUY').toUpperCase();
      const isBuy = side === 'BUY' || side === 'LONG';
      const entryPrice = num(p.entry_price ?? p.entry, 0);
      const currentPrice = num(p.current_price ?? p.live_price ?? p.mark_price ?? p.price, entryPrice);
      const qty = num(p.qty ?? p.contracts ?? p.amount, 0);
      const origQty = num(p.orig_qty ?? p.initial_qty, qty);
      const leverage = num(p.leverage, state.config.leverage || 5);
      const notional = num(p.notional ?? p.size_usd, qty * entryPrice);

      const sgn = isBuy ? 1 : -1;
      const calcUpnl = entryPrice > 0 ? qty * entryPrice * (sgn * (currentPrice - entryPrice) / entryPrice) : 0;
      const unrealizedPnl = num(p.unrealized_pnl ?? p.upnl, calcUpnl);

      const margin = Math.max(notional / Math.max(leverage, 1), 0.01);
      const calcRoe = entryPrice > 0
        ? sgn * ((currentPrice - entryPrice) / entryPrice) * leverage * 100
        : (unrealizedPnl / margin) * 100;
      const roePct = num(p.roe_pct ?? p.roe, calcRoe);

      const tier1Banked = Boolean(
        p.partial_50_banked ?? p.tier1_banked ?? p.tier_1_banked ?? p.banked_50
      );
      const tier2Banked = Boolean(
        p.partial_70_banked ?? p.partial_75_banked ?? p.tier2_banked ?? p.tier_2_banked ?? p.banked_75
      );
      const trailingActive = Boolean(p.trailing_active ?? p.moonbag_active);
      const isMaker = p.entry_is_maker !== undefined
        ? Boolean(p.entry_is_maker)
        : (p.is_maker !== undefined ? Boolean(p.is_maker) : !String(p.entry_badge || '').toUpperCase().includes('TAKER'));

      return {
        symbol,
        coin,
        tier: ALPHA_SET.has(coin) ? 'ALPHA' : 'MAJOR',
        side: isBuy ? 'BUY' : 'SELL',
        sideLabel: isBuy ? 'LONG' : 'SHORT',
        entryPrice,
        currentPrice,
        qty,
        origQty,
        notional,
        leverage,
        tp: num(p.tp ?? p.take_profit, 0),
        sl: num(p.sl ?? p.stop_loss, 0),
        peakPrice: num(p.peak_price, currentPrice),
        unrealizedPnl,
        roePct,
        isMaker,
        tier1Banked,
        tier2Banked,
        trailingActive,
        breakevenLocked: Boolean(p.breakeven_locked ?? tier1Banked),
        bankedPnl: num(p.partial_banked_pnl ?? p.banked_pnl, 0),
        openedAt: p.opened_at ?? p.time ?? null
      };
    });
}

function normalizeOverview(raw) {
  if (!raw) return state.overview;
  const d = raw.overview ?? raw.data ?? raw;

  const capital = num(d.capital ?? d.wallet_capital ?? d.wallet ?? d.balance, state.overview.capital);
  const initialCapital = num(d.initial_capital ?? d.starting_capital, 100);
  const posUpnlSum = state.positions.reduce((acc, p) => acc + num(p.unrealizedPnl, 0), 0);
  const unrealizedPnl = num(
    d.unrealized_pnl ?? d.live_unrealized_pnl ?? d.upnl ?? d.open_unrealized_pnl,
    posUpnlSum
  );
  const totalEquity = num(d.total_equity ?? d.equity, capital + unrealizedPnl);
  const realizedPnl = num(d.total_pnl ?? d.realized_pnl ?? d.net_pnl, capital - initialCapital);
  const roiPct = num(
    d.roi_pct ?? d.return_pct ?? d.total_return_pct,
    ((totalEquity - initialCapital) / Math.max(initialCapital, 1)) * 100
  );

  const wins = num(d.total_wins ?? d.wins, state.overview.wins);
  const losses = num(d.total_losses ?? d.losses, state.overview.losses);
  const winRate = num(
    d.win_rate ?? d.wr,
    wins + losses > 0 ? (wins / (wins + losses)) * 100 : 0
  );
  const totalFees = num(d.total_fees_paid ?? d.fees_paid ?? d.total_fees, state.overview.totalFees);
  const liveMode = Boolean(
    d.live_mode ?? d.is_live ?? (String(d.mode || '').toUpperCase() === 'LIVE')
  );

  // Normalize closed trades (preserve original chronological array for curve/PF, reverse for Ledger)
  const rawTrades = Array.isArray(d.recent_trades)
    ? d.recent_trades
    : (Array.isArray(d.trades) ? d.trades : []);

  const normTrades = rawTrades.map((t, idx) => {
    const sym = t.symbol || 'UNKNOWN';
    const netPnl = num(t.pnl ?? t.net_pnl, 0);
    const fee = num(t.fee ?? t.fees, Math.abs(netPnl) * 0.06);
    const rawPnl = t.raw_pnl !== undefined || t.gross_pnl !== undefined
      ? num(t.raw_pnl ?? t.gross_pnl, netPnl + fee)
      : netPnl + fee;
    const res = String(t.result || (netPnl >= 0 ? 'WIN' : 'LOSS')).toUpperCase();
    const sideRaw = String(t.side || 'BUY').toUpperCase();
    return {
      id: idx,
      symbol: sym,
      coin: coinFromSymbol(sym),
      side: sideRaw === 'SELL' || sideRaw === 'SHORT' ? 'SHORT' : 'LONG',
      entry: num(t.entry ?? t.entry_price, 0),
      exit: num(t.exit ?? t.exit_price, 0),
      result: res === 'WIN' ? 'WIN' : 'LOSS',
      reason: String(t.reason || (res === 'WIN' ? 'TAKE_PROFIT' : 'STOP_LOSS')),
      rawPnl,
      fee,
      netPnl,
      timestamp: t.timestamp ?? t.closed_at ?? ''
    };
  });

  // Sort trades chronologically by timestamp if available so curve & ledger ordering are deterministic
  const chronoTrades = [...normTrades].sort((a, b) => {
    if (!a.timestamp || !b.timestamp) return a.id - b.id;
    return String(a.timestamp).localeCompare(String(b.timestamp));
  });

  // Compute Profit Factor from available trades (or backend field)
  let grossWin = 0;
  let grossLoss = 0;
  for (const t of chronoTrades) {
    if (t.netPnl >= 0) grossWin += t.netPnl;
    else grossLoss += Math.abs(t.netPnl);
  }
  const computedPf = grossLoss > 0 ? grossWin / grossLoss : (grossWin > 0 ? 2.0 : 1.15);
  const profitFactor = num(d.profit_factor, computedPf);

  // Normalize Equity Curve
  const rawCurve = d.equity_curve ?? d.curve ?? [];
  let equityCurve = [];
  if (Array.isArray(rawCurve) && rawCurve.length >= 2) {
    equityCurve = rawCurve.map((pt, idx) => {
      if (typeof pt === 'number') {
        return { label: `T#${idx + 1}`, equity: pt, ts: '' };
      }
      return {
        label: pt.label || (pt.trade_no !== undefined ? `T#${pt.trade_no}${pt.symbol && pt.symbol !== 'SEED' ? ' ' + coinFromSymbol(pt.symbol) : ''}` : `Pt ${idx + 1}`),
        equity: num(pt.equity ?? pt.value ?? pt.capital ?? pt.y, initialCapital),
        ts: pt.timestamp ?? pt.time ?? ''
      };
    });
  } else if (chronoTrades.length > 0) {
    // Reconstruct curve backwards from current capital so end matches exact wallet capital
    const totalDelta = chronoTrades.reduce((s, t) => s + t.netPnl, 0);
    let running = capital - totalDelta;
    equityCurve.push({ label: 'Base', equity: Number(running.toFixed(4)), ts: '' });
    chronoTrades.forEach((t, i) => {
      running += t.netPnl;
      equityCurve.push({
        label: `${t.coin} #${i + 1}`,
        equity: Number(running.toFixed(4)),
        ts: t.timestamp
      });
    });
  } else {
    equityCurve = [
      { label: 'Initial', equity: initialCapital, ts: '' },
      { label: 'Wallet', equity: capital, ts: '' }
    ];
  }

  // Append live mark-to-market equity point if open uPnL exists
  const lastPt = equityCurve[equityCurve.length - 1];
  if (!lastPt || Math.abs(lastPt.equity - totalEquity) > 0.0005) {
    equityCurve.push({ label: 'LIVE Equity', equity: Number(totalEquity.toFixed(4)), ts: new Date().toISOString() });
  }

  return {
    capital,
    initialCapital,
    unrealizedPnl,
    totalEquity,
    realizedPnl,
    roiPct,
    wins,
    losses,
    winRate,
    totalFees,
    profitFactor,
    liveMode,
    equityCurve,
    trades: [...chronoTrades].reverse() // Newest-first for Ledger
  };
}

function normalizeRadar(raw) {
  if (!raw) return state.radar;
  const unwrapped = raw.radar ?? raw.coins ?? raw.items ?? raw.data ?? raw;
  const byCoin = new Map();

  if (Array.isArray(unwrapped)) {
    for (const item of unwrapped) {
      if (!item) continue;
      const c = coinFromSymbol(item.coin || item.symbol);
      byCoin.set(c, item);
    }
  } else if (unwrapped && typeof unwrapped === 'object') {
    for (const [k, item] of Object.entries(unwrapped)) {
      const c = coinFromSymbol(item?.coin || item?.symbol || k);
      byCoin.set(c, typeof item === 'object' ? item : { price: item });
    }
  }

  const openByCoin = new Map();
  for (const p of state.positions) {
    openByCoin.set(p.coin, p.sideLabel);
  }

  return ALL_13_COINS.map((coin) => {
    const src = byCoin.get(coin) || {};
    const prev = state.radar.find((r) => r.coin === coin) || {};
    const tier = String(src.tier || (ALPHA_SET.has(coin) ? 'ALPHA' : 'MAJOR')).toUpperCase().includes('ALPHA')
      ? 'ALPHA'
      : 'MAJOR';
    const defaultThresh = tier === 'ALPHA'
      ? num(state.config.vol_spike_multiplier, 2.3)
      : num(state.config.major_vol_spike_multiplier, 2.15);

    return {
      coin,
      symbol: fullPerpSymbol(src.symbol || `${coin}/USDT:USDT`),
      tier,
      price: num(src.price ?? src.live_price ?? src.current_price, prev.price || 0),
      volSpike: num(src.vol_mult ?? src.vol_spike ?? src.volume_spike ?? src.spike ?? src.vol_ratio, prev.volSpike ?? 0.9),
      volThreshold: num(src.vol_threshold ?? src.threshold ?? src.required_vol, defaultThresh),
      boxPct: num(src.box_pos_pct ?? src.pos_in_box ?? src.box_pct ?? src.box_position ?? src.box_pos ?? src.box, prev.boxPct ?? 50),
      hasOpenPos: openByCoin.has(coin) || Boolean(src.has_active_position),
      openSide: openByCoin.get(coin) || (src.active_side ? (String(src.active_side).toUpperCase() === 'SELL' || String(src.active_side).toUpperCase() === 'SHORT' ? 'SHORT' : 'LONG') : null)
    };
  });
}

function normalizeHealth(raw) {
  if (!raw) return state.health;
  const d = raw.health ?? raw.data ?? raw;

  const engineAlive = Boolean(
    d.engine_alive ?? d.services?.engine?.alive ?? d.bot_alive ?? d.engine_running ?? true
  );
  const guardianAlive = Boolean(
    d.guardian_alive ?? d.services?.guardian?.alive ?? d.guardian_running ?? true
  );
  const apiAlive = true;

  const sysObj = (d.system && typeof d.system === 'object') ? d.system : {};
  const pick = (...keys) => {
    for (const k of keys) {
      if (d[k] !== undefined && d[k] !== null) return d[k];
      if (sysObj[k] !== undefined && sysObj[k] !== null) return sysObj[k];
    }
    return undefined;
  };
  const cpuPct = clamp(num(pick('cpu_percent', 'cpu_pct', 'cpu'), state.health.cpuPct), 0, 100);
  const memPct = clamp(num(pick('memory_percent', 'mem_pct', 'memory_pct', 'ram_pct'), state.health.memPct), 0, 100);

  const batObj = (sysObj.battery && typeof sysObj.battery === 'object') ? sysObj.battery : {};
  const batteryPct = clamp(
    num(pick('battery_percent', 'battery_pct') ?? batObj.percent, 100),
    0,
    100
  );
  const powerPlugged = Boolean(pick('power_plugged') ?? batObj.power_plugged ?? batObj.plugged ?? true);

  let uptimeText = 'ONLINE';
  const upSec = num(d.uptime_seconds ?? d.engine_uptime_seconds ?? d.uptime, 0);
  if (typeof d.uptime_human === 'string' && d.uptime_human) {
    uptimeText = d.uptime_human;
  } else if (typeof d.uptime === 'string' && d.uptime) {
    uptimeText = d.uptime;
  } else if (upSec > 0) {
    const h = Math.floor(upSec / 3600);
    const m = Math.floor((upSec % 3600) / 60);
    uptimeText = h > 0 ? `UP ${h}h ${m}m` : `UP ${m}m`;
  }

  return {
    engineAlive,
    guardianAlive,
    apiAlive,
    cpuPct,
    memPct,
    batteryPct,
    powerPlugged,
    uptimeText
  };
}

function normalizeConfig(raw) {
  if (!raw) return state.config;
  const cfg = raw.config ?? raw.data ?? raw;
  return {
    ...state.config,
    ...cfg,
    risk_per_trade_pct: num(cfg.risk_per_trade_pct, state.config.risk_per_trade_pct),
    major_tier_risk_pct: num(cfg.major_tier_risk_pct, state.config.major_tier_risk_pct),
    aplus_major_risk_pct: num(cfg.aplus_major_risk_pct, state.config.aplus_major_risk_pct),
    vol_spike_multiplier: num(cfg.vol_spike_multiplier, state.config.vol_spike_multiplier),
    major_vol_spike_multiplier: num(cfg.major_vol_spike_multiplier, state.config.major_vol_spike_multiplier),
    max_open_positions: num(cfg.max_open_positions, state.config.max_open_positions),
    leverage: num(cfg.leverage, state.config.leverage),
    max_daily_loss_pct: num(cfg.max_daily_loss_pct, state.config.max_daily_loss_pct),
    live_mode: Boolean(cfg.live_mode ?? state.config.live_mode)
  };
}

// ── Network Layer (Auth Headers, WebSocket /ws/live & 2.5s Fetch Polling) ──
function buildHeaders(isJsonBody = false) {
  const headers = { Accept: 'application/json' };
  if (isJsonBody) headers['Content-Type'] = 'application/json';
  if (state.appPin) {
    headers['X-App-Pin'] = state.appPin;
    headers['Authorization'] = `Bearer ${state.appPin}`;
  }
  return headers;
}

async function apiFetch(path, options = {}) {
  const base = sanitizeApiBase(state.apiBase);
  const url = `${base}${path}`;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), options.timeoutMs || 5500);
  try {
    const res = await fetch(url, {
      method: options.method || 'GET',
      headers: buildHeaders(Boolean(options.body)),
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: controller.signal
    });
    clearTimeout(timeoutId);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data.detail || data.error || `HTTP ${res.status}`;
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }
    return data;
  } catch (err) {
    clearTimeout(timeoutId);
    throw err;
  }
}

let wsInstance = null;
let wsReconnectTimer = null;
let pollIntervalId = null;
let healthIntervalId = null;

function setConnectionStatus(mode) {
  state.connMode = mode;
  const pill = document.getElementById('connPill');
  const txt = document.getElementById('connText');
  if (!pill || !txt) return;
  pill.className = 'conn-pill';
  if (mode === 'ws') {
    pill.classList.add('ws-live');
    txt.textContent = 'WS LIVE';
  } else if (mode === 'poll') {
    pill.classList.add('poll-live');
    txt.textContent = 'POLL 2.5s';
  } else if (mode === 'offline') {
    pill.classList.add('offline');
    txt.textContent = 'OFFLINE';
  } else {
    txt.textContent = 'SYNCING';
  }
}

function connectWebSocket() {
  if (wsReconnectTimer) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  if (wsInstance) {
    try {
      wsInstance.onclose = null;
      wsInstance.onerror = null;
      wsInstance.close();
    } catch { /* ignore */ }
    wsInstance = null;
  }

  const base = sanitizeApiBase(state.apiBase);
  if (!base.startsWith('http://') && !base.startsWith('https://')) return;
  const wsBase = base.replace(/^http:\/\//i, 'ws://').replace(/^https:\/\//i, 'wss://');
  const pinQuery = state.appPin ? `?pin=${encodeURIComponent(state.appPin)}` : '';
  const wsUrl = `${wsBase}/ws/live${pinQuery}`;

  try {
    const ws = new WebSocket(wsUrl);
    wsInstance = ws;

    ws.onopen = () => {
      state.lastWsMsgAt = Date.now();
      setConnectionStatus('ws');
    };

    ws.onmessage = (evt) => {
      try {
        const payload = JSON.parse(evt.data);
        state.lastWsMsgAt = Date.now();
        setConnectionStatus('ws');

        if (payload.positions !== undefined) {
          state.positions = normalizePositions(payload.positions);
        }
        if (payload.overview !== undefined) {
          state.overview = normalizeOverview(payload.overview);
        }
        if (payload.radar !== undefined) {
          state.radar = normalizeRadar(payload.radar);
        } else {
          state.radar = normalizeRadar({ radar: state.radar });
        }
        if (payload.health !== undefined) {
          state.health = normalizeHealth(payload.health);
        }
        if (payload.config !== undefined && !state.configDirty) {
          state.config = normalizeConfig(payload.config);
        }
        persistSnapshot();
        renderAll();
      } catch { /* ignore malformed frame */ }
    };

    ws.onerror = () => {
      // Handled smoothly by onclose & 2.5s fetch polling fallback
    };

    ws.onclose = () => {
      wsInstance = null;
      if (state.connMode === 'ws') {
        setConnectionStatus('poll');
      }
      wsReconnectTimer = setTimeout(connectWebSocket, 4500);
    };
  } catch {
    wsReconnectTimer = setTimeout(connectWebSocket, 5000);
  }
}

async function pollCoreEndpoints(force = false) {
  // Skip redundant HTTP poll when WebSocket pushed a live frame within the last 3.6s
  const wsFresh = wsInstance && wsInstance.readyState === WebSocket.OPEN && (Date.now() - state.lastWsMsgAt < 3600);
  if (wsFresh && !force) return;

  const t0 = performance.now();
  try {
    const [posRes, ovRes, radRes] = await Promise.all([
      apiFetch('/api/v1/positions'),
      apiFetch('/api/v1/overview'),
      apiFetch('/api/v1/radar')
    ]);
    const latencyMs = Math.round(performance.now() - t0);

    state.positions = normalizePositions(posRes);
    state.overview = normalizeOverview(ovRes);
    state.radar = normalizeRadar(radRes);

    if (!wsFresh) setConnectionStatus('poll');
    const pingEl = document.getElementById('pingLatencyBadge');
    if (pingEl) pingEl.textContent = `${latencyMs}ms • OK`;

    persistSnapshot();
    renderAll();
  } catch {
    state.health.apiAlive = false;
    setConnectionStatus('offline');
    const pingEl = document.getElementById('pingLatencyBadge');
    if (pingEl) pingEl.textContent = 'OFFLINE CACHE';
    renderHeaderAndHealth();
  }
}

async function pollHealthAndConfig(syncConfig = false) {
  try {
    const healthRes = await apiFetch('/api/v1/health');
    state.health = normalizeHealth(healthRes);
    renderHeaderAndHealth();
  } catch { /* keep cached telemetry */ }

  if (syncConfig && !state.configDirty) {
    try {
      const cfgRes = await apiFetch('/api/v1/config');
      state.config = normalizeConfig(cfgRes);
      syncConfigSlidersFromState();
      renderHeaderAndHealth();
    } catch { /* keep cached config */ }
  }
}

function startRealtimeEngine() {
  if (pollIntervalId) clearInterval(pollIntervalId);
  if (healthIntervalId) clearInterval(healthIntervalId);

  pollCoreEndpoints(true);
  pollHealthAndConfig(true);
  connectWebSocket();

  // Automatic 2.5s HTTP polling fallback whenever WebSocket is inactive
  pollIntervalId = setInterval(() => pollCoreEndpoints(false), 2500);
  healthIntervalId = setInterval(() => pollHealthAndConfig(false), 8000);
}

// ── UI Rendering Functions ─────────────────────────────────────────────────
function showToast(message, kind = 'ok') {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity 0.2s ease';
    setTimeout(() => el.remove(), 220);
  }, 3000);
}

function renderAll() {
  renderHeaderAndHealth();
  renderPulseScreen();
  renderPositionsScreen();
  renderRadarScreen();
  renderLedgerScreen();
  renderLaunchLockStatus();
}

function renderHeaderAndHealth() {
  const isLive = Boolean(state.overview.liveMode || state.config.live_mode);
  const modePill = document.getElementById('modePill');
  if (modePill) {
    modePill.className = `mode-pill ${isLive ? 'live' : 'sim'}`;
    modePill.textContent = isLive ? 'LIVE ARMED' : 'SIM SHIELD';
  }

  // Nav badge for open positions count
  const navBadge = document.getElementById('navPosBadge');
  if (navBadge) {
    const count = state.positions.length;
    navBadge.textContent = String(count);
    navBadge.classList.toggle('hidden', count === 0);
  }

  // Health dots & gauges
  const dotEngine = document.getElementById('dotEngine');
  const dotGuardian = document.getElementById('dotGuardian');
  const dotApi = document.getElementById('dotApi');
  if (dotEngine) dotEngine.className = `status-dot ${state.health.engineAlive ? 'ok' : 'down'}`;
  if (dotGuardian) dotGuardian.className = `status-dot ${state.health.guardianAlive ? 'ok' : 'warn'}`;
  if (dotApi) dotApi.className = `status-dot ${state.connMode !== 'offline' ? 'ok' : 'warn'}`;

  const upEl = document.getElementById('healthUptime');
  if (upEl) upEl.textContent = state.health.uptimeText || 'ONLINE';

  const setBar = (valId, barId, pct, suffix = '%') => {
    const vEl = document.getElementById(valId);
    const bEl = document.getElementById(barId);
    if (vEl) vEl.textContent = `${Math.round(pct)}${suffix}`;
    if (bEl) bEl.style.width = `${clamp(pct, 4, 100)}%`;
  };
  setBar('valCpu', 'barCpu', state.health.cpuPct);
  setBar('valRam', 'barRam', state.health.memPct);
  setBar('valBat', 'barBat', state.health.batteryPct, state.health.powerPlugged ? '% ⚡' : '%');
}

function renderPulseScreen() {
  const ov = state.overview;

  const eqEl = document.getElementById('heroEquityVal');
  if (eqEl) {
    const nextEq = Number(ov.totalEquity.toFixed(2));
    if (state.lastEquityRendered !== null && nextEq !== state.lastEquityRendered) {
      const cls = nextEq > state.lastEquityRendered ? 'flash-up' : 'flash-down';
      eqEl.classList.remove('flash-up', 'flash-down');
      eqEl.classList.add(cls);
      setTimeout(() => eqEl.classList.remove('flash-up', 'flash-down'), 550);
    }
    state.lastEquityRendered = nextEq;
    eqEl.textContent = fmtUsd(ov.totalEquity, 2);
  }

  const roiBadge = document.getElementById('heroRoiBadge');
  if (roiBadge) {
    const pos = ov.roiPct >= 0;
    roiBadge.className = `roi-badge ${pos ? 'pos' : 'neg'}`;
    roiBadge.textContent = `${pos ? '+' : ''}${ov.roiPct.toFixed(2)}%`;
  }

  const walletEl = document.getElementById('heroWalletVal');
  if (walletEl) walletEl.textContent = fmtUsd(ov.capital, 2);

  const upnlEl = document.getElementById('heroUpnlVal');
  if (upnlEl) {
    upnlEl.textContent = fmtUsd(ov.unrealizedPnl, 2, true);
    upnlEl.className = `sub-stat-val ${ov.unrealizedPnl >= 0 ? 'text-pos' : 'text-neg'}`;
  }

  const realEl = document.getElementById('heroRealizedVal');
  if (realEl) {
    realEl.textContent = fmtUsd(ov.realizedPnl, 2, true);
    realEl.className = `sub-stat-val ${ov.realizedPnl >= 0 ? 'text-pos' : 'text-neg'}`;
  }

  // Bento KPIs
  const wrEl = document.getElementById('kpiWinRate');
  if (wrEl) wrEl.textContent = `${ov.winRate.toFixed(1)}%`;

  const wlEl = document.getElementById('kpiWinLossCount');
  if (wlEl) wlEl.textContent = `${ov.wins}W / ${ov.losses}L`;

  const totTEl = document.getElementById('kpiTradesTotal');
  if (totTEl) totTEl.textContent = `${ov.wins + ov.losses}T`;

  const wrBar = document.getElementById('kpiWinBar');
  if (wrBar) wrBar.style.width = `${clamp(ov.winRate, 5, 95)}%`;

  const pfEl = document.getElementById('kpiProfitFactor');
  if (pfEl) {
    pfEl.textContent = `${ov.profitFactor.toFixed(2)}x`;
    pfEl.className = `bento-value ${ov.profitFactor >= 1.0 ? 'text-pos' : 'text-amber'}`;
  }
  const pfBar = document.getElementById('kpiPfBar');
  if (pfBar) pfBar.style.width = `${clamp((ov.profitFactor / 2.0) * 100, 15, 98)}%`;

  const feesEl = document.getElementById('kpiTotalFees');
  if (feesEl) feesEl.textContent = `${fmtUsd(ov.totalFees, 2)} Paid`;

  const slotsEl = document.getElementById('kpiSlots');
  const maxSlots = state.config.max_open_positions || 3;
  if (slotsEl) slotsEl.textContent = `${state.positions.length} / ${maxSlots}`;

  const levEl = document.getElementById('kpiLeverage');
  if (levEl) levEl.textContent = `${state.config.leverage || 5}x Futures`;

  const ddEl = document.getElementById('kpiDdCap');
  if (ddEl) ddEl.textContent = `${num(state.config.max_daily_loss_pct, 5).toFixed(1)}% DD Cap`;

  // Active Free-Roll Runner Spotlight on Home
  const spotEl = document.getElementById('pulseRunnerSpotlight');
  if (spotEl) {
    if (state.positions.length > 0) {
      const lead = state.positions[0];
      const tierTag = lead.tier2Banked
        ? 'TIER-2 75% BANKED'
        : (lead.tier1Banked ? 'TIER-1 50% BANKED' : 'POST-ONLY ARMED');
      spotEl.innerHTML = `
        <div class="active-runner-spotlight" data-goto-tab="positions">
          <div>
            <div class="mono" style="font-size:11.5px;font-weight:700;color:var(--text-primary)">
              ⚡ ${escapeHtml(lead.coin)} ${escapeHtml(lead.sideLabel)} • <span class="text-pos">${tierTag}</span>
            </div>
            <div class="mono" style="font-size:10px;color:var(--text-secondary);margin-top:2px">
              Entry ${fmtPrice(lead.entryPrice)} → Mark ${fmtPrice(lead.currentPrice)}
              ${lead.bankedPnl > 0 ? ` • Banked +$${lead.bankedPnl.toFixed(3)}` : ''}
            </div>
          </div>
          <div style="text-align:right">
            <div class="mono ${lead.unrealizedPnl >= 0 ? 'text-pos' : 'text-neg'}" style="font-size:13px;font-weight:800">
              ${fmtUsd(lead.unrealizedPnl, 3, true)}
            </div>
            <div class="mono text-cyan" style="font-size:9.5px">Manage →</div>
          </div>
        </div>
      `;
    } else {
      spotEl.innerHTML = `
        <div class="active-runner-spotlight" data-goto-tab="radar" style="background:rgba(0,240,255,0.05);border-color:rgba(0,240,255,0.2)">
          <div class="mono" style="font-size:11px;color:var(--text-secondary)">
            Scanning 13 institutional perps for 2.15x+ OrderFlow breakout...
          </div>
          <span class="mono text-cyan" style="font-size:10px;font-weight:700">Radar →</span>
        </div>
      `;
    }
  }

  if (state.activeTab === 'pulse') {
    drawEquityChart();
  }
}

// ── High-DPI Interactive Equity Curve Canvas ───────────────────────────────
function getVisibleCurvePoints() {
  const full = state.overview.equityCurve || [];
  if (state.chartRange === 'all') return full;
  const limit = Number(state.chartRange) || 50;
  return full.slice(-limit);
}

function drawEquityChart() {
  const canvas = document.getElementById('equityCanvas');
  if (!canvas) return;
  const rect = canvas.parentElement?.getBoundingClientRect();
  if (!rect || rect.width < 20 || rect.height < 20) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const w = Math.floor(rect.width);
  const h = Math.floor(rect.height);
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const pts = getVisibleCurvePoints();
  if (pts.length < 2) {
    ctx.restore();
    return;
  }

  const padL = 12;
  const padR = 14;
  const padT = 16;
  const padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const vals = pts.map((p) => p.equity);
  const baseCap = state.overview.initialCapital || 100;
  let minV = Math.min(...vals, baseCap);
  let maxV = Math.max(...vals, baseCap);
  const span = Math.max(maxV - minV, 0.4);
  minV -= span * 0.12;
  maxV += span * 0.14;

  const xAt = (i) => padL + (i / (pts.length - 1)) * plotW;
  const yAt = (v) => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

  // Subtle horizontal grid lines
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {
    const gy = padT + (g / 3) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(w - padR, gy);
    ctx.stroke();
  }

  // $100.00 Baseline dashed line
  const baseY = yAt(baseCap);
  if (baseY >= padT && baseY <= h - padB) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
    ctx.beginPath();
    ctx.moveTo(padL, baseY);
    ctx.lineTo(w - padR, baseY);
    ctx.stroke();
    ctx.restore();
  }

  // Area fill under curve
  const areaGrad = ctx.createLinearGradient(0, padT, 0, h - padB);
  areaGrad.addColorStop(0, 'rgba(0, 255, 163, 0.26)');
  areaGrad.addColorStop(0.55, 'rgba(0, 240, 255, 0.09)');
  areaGrad.addColorStop(1, 'rgba(0, 240, 255, 0.0)');

  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = xAt(i);
    const y = yAt(p.equity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(xAt(pts.length - 1), h - padB);
  ctx.lineTo(xAt(0), h - padB);
  ctx.closePath();
  ctx.fillStyle = areaGrad;
  ctx.fill();

  // Glowing stroke
  const strokeGrad = ctx.createLinearGradient(padL, 0, w - padR, 0);
  strokeGrad.addColorStop(0, '#00F0FF');
  strokeGrad.addColorStop(0.65, '#00E1D9');
  strokeGrad.addColorStop(1, '#00FFA3');

  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = xAt(i);
    const y = yAt(p.equity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = strokeGrad;
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.shadowColor = 'rgba(0, 255, 163, 0.45)';
  ctx.shadowBlur = 10;
  ctx.stroke();
  ctx.shadowBlur = 0;

  // Active point (either user scrub finger or live tip)
  const activeIdx = state.scrubIndex !== null
    ? clamp(state.scrubIndex, 0, pts.length - 1)
    : pts.length - 1;
  const activePt = pts[activeIdx];
  const ax = xAt(activeIdx);
  const ay = yAt(activePt.equity);

  if (state.scrubIndex !== null) {
    ctx.strokeStyle = 'rgba(0, 240, 255, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ax, padT - 4);
    ctx.lineTo(ax, h - padB);
    ctx.stroke();
  }

  ctx.beginPath();
  ctx.arc(ax, ay, 7, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(0, 255, 163, 0.25)';
  ctx.fill();

  ctx.beginPath();
  ctx.arc(ax, ay, 3.8, 0, Math.PI * 2);
  ctx.fillStyle = '#00FFA3';
  ctx.fill();

  // Min / Max Y axis micro labels
  ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  ctx.fillText(`$${vals[vals.length - 1].toFixed(2)}`, padL + 2, padT - 3);
  ctx.fillText(`Min $${ Math.min(...vals).toFixed(2) }`, padL + 2, h - 5);

  const scrubLabel = document.getElementById('scrubLabel');
  const scrubDelta = document.getElementById('scrubDelta');
  if (scrubLabel && scrubDelta) {
    if (state.scrubIndex !== null) {
      const diff = activePt.equity - baseCap;
      scrubLabel.textContent = `${activePt.label} • ${fmtUsd(activePt.equity, 2)}`;
      scrubDelta.textContent = `${fmtUsd(diff, 2, true)} (${((diff / baseCap) * 100).toFixed(2)}%)`;
      scrubDelta.className = diff >= 0 ? 'text-pos' : 'text-neg';
    } else {
      const peak = Math.max(...vals);
      scrubLabel.textContent = `Showing ${pts.length} pts • Peak ${fmtUsd(peak, 2)}`;
      scrubDelta.textContent = `Base ${fmtUsd(baseCap, 2)}`;
      scrubDelta.className = 'text-cyan';
    }
  }

  ctx.restore();
}

function bindChartInteractions() {
  const canvas = document.getElementById('equityCanvas');
  if (!canvas) return;

  const updateScrub = (clientX) => {
    const pts = getVisibleCurvePoints();
    if (pts.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    const relX = clamp((clientX - rect.left - 12) / Math.max(rect.width - 26, 1), 0, 1);
    state.scrubIndex = Math.round(relX * (pts.length - 1));
    drawEquityChart();
  };

  canvas.addEventListener('pointerdown', (e) => updateScrub(e.clientX));
  canvas.addEventListener('pointermove', (e) => {
    if (e.buttons > 0 || e.pointerType === 'touch') updateScrub(e.clientX);
  });
  canvas.addEventListener('pointerup', () => {
    state.scrubIndex = null;
    drawEquityChart();
  });
  canvas.addEventListener('pointercancel', () => {
    state.scrubIndex = null;
    drawEquityChart();
  });
  canvas.addEventListener('pointerleave', () => {
    state.scrubIndex = null;
    drawEquityChart();
  });

  window.addEventListener('resize', () => {
    if (state.activeTab === 'pulse') drawEquityChart();
  });
}

// ── Tab 2: Live Positions Renderer ─────────────────────────────────────────
function renderPositionsScreen() {
  const container = document.getElementById('positionsContainer');
  const subEl = document.getElementById('positionsSubSummary');
  const btnCloseAll = document.getElementById('btnEmergencyCloseAll');
  if (!container) return;

  const count = state.positions.length;
  const maxSlots = state.config.max_open_positions || 3;
  const aggUpnl = state.positions.reduce((s, p) => s + p.unrealizedPnl, 0);

  if (subEl) {
    subEl.textContent = `${count}/${maxSlots} Active • Net uPnL ${fmtUsd(aggUpnl, 3, true)}`;
  }
  if (btnCloseAll) {
    btnCloseAll.disabled = count === 0;
  }

  if (count === 0) {
    container.innerHTML = `
      <div class="glass-card empty-state">
        <div class="empty-orb">
          <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"></circle>
            <polyline points="12 6 12 12 16 14"></polyline>
          </svg>
        </div>
        <div style="font-family:var(--font-display);font-size:17px;font-weight:700;margin-bottom:4px">
          Zero Open Exposure
        </div>
        <div class="mono" style="font-size:11.5px;color:var(--text-secondary);margin-bottom:16px">
          V18 OrderFlow engine is flat &amp; scanning 13 coins for Post-Only entries.
        </div>
        <button type="button" class="btn-glass" data-goto-tab="radar">
          OPEN 13-COIN RADAR →
        </button>
      </div>
    `;
    return;
  }

  container.innerHTML = state.positions
    .map((pos) => {
      const isWin = pos.unrealizedPnl >= 0;
      const feeBadgeClass = pos.isMaker ? 'maker' : 'taker';
      const feeBadgeText = pos.isMaker ? 'MAKER 0.02%' : 'TAKER 0.04%';
      const sideBadgeClass = pos.side === 'BUY' ? 'long' : 'short';
      const dur = fmtDurationSince(pos.openedAt);

      return `
        <article class="position-card ${isWin ? '' : 'is-loss'}">
          <div class="pos-top-row">
            <div class="coin-title-group">
              <div class="coin-avatar ${pos.tier === 'ALPHA' ? 'alpha' : ''}">${escapeHtml(pos.coin.slice(0, 4))}</div>
              <div>
                <div class="pos-symbol">
                  <span>${escapeHtml(pos.coin)}</span>
                  <span class="mono" style="font-size:11px;color:var(--text-muted)">PERP</span>
                </div>
                <div class="pos-badges-sub">
                  <span class="tag-pill ${sideBadgeClass}">${pos.sideLabel} ${pos.leverage}x</span>
                  <span class="tag-pill ${feeBadgeClass}">${feeBadgeText}</span>
                  <span class="tag-pill ${pos.tier === 'ALPHA' ? 'alpha' : 'major'}">${dur}</span>
                </div>
              </div>
            </div>

            <div class="pos-pnl-block">
              <div class="pos-upnl ${isWin ? 'text-pos' : 'text-neg'}">${fmtUsd(pos.unrealizedPnl, 3, true)}</div>
              <div class="pos-roe ${pos.roePct >= 0 ? 'text-pos' : 'text-neg'}">
                ${pos.roePct >= 0 ? '+' : ''}${pos.roePct.toFixed(2)}% ROE
              </div>
            </div>
          </div>

          <!-- 50 / 25 / 25 Structural Free-Roll Progress Pills -->
          <div class="tier-progress-strip">
            <div class="tier-step ${pos.tier1Banked ? 'banked' : ''}">
              <span>${pos.tier1Banked ? '✓ TIER-1' : '○ TIER-1'}</span>
              <span>50% BANKED</span>
            </div>
            <div class="tier-step ${pos.tier2Banked ? 'banked' : ''}">
              <span>${pos.tier2Banked ? '✓ TIER-2' : '○ TIER-2'}</span>
              <span>75% BANKED</span>
            </div>
            <div class="tier-step ${pos.trailingActive ? 'banked' : (pos.tier1Banked ? 'armed' : '')}">
              <span>${pos.trailingActive ? '★ TRAIL' : '25% MOON'}</span>
              <span>${pos.tier1Banked ? 'FREE-ROLL' : '+25% CAP'}</span>
            </div>
          </div>

          ${
            pos.bankedPnl > 0 || pos.breakevenLocked
              ? `<div class="mono" style="font-size:10.5px;color:var(--neon-emerald);margin-bottom:10px;display:flex;justify-content:space-between">
                   <span>🛡 Risk-Free Structural Runner</span>
                   <span>Banked Cash: +$${pos.bankedPnl.toFixed(4)}</span>
                 </div>`
              : ''
          }

          <div class="pos-price-grid">
            <div>
              <div class="p-cell-lbl">Entry</div>
              <div class="p-cell-val">${fmtPrice(pos.entryPrice)}</div>
            </div>
            <div>
              <div class="p-cell-lbl">Mark</div>
              <div class="p-cell-val text-cyan">${fmtPrice(pos.currentPrice)}</div>
            </div>
            <div>
              <div class="p-cell-lbl">Target TP</div>
              <div class="p-cell-val text-pos">${fmtPrice(pos.tp)}</div>
            </div>
            <div>
              <div class="p-cell-lbl">Stop SL</div>
              <div class="p-cell-val text-neg">${fmtPrice(pos.sl)}</div>
            </div>
          </div>

          <div class="pos-actions-row">
            <button type="button" class="btn-glass" data-action="edit-tpsl" data-symbol="${escapeHtml(pos.symbol)}">
              ⚙ EDIT TP / SL
            </button>
            <button type="button" class="btn-danger" data-action="close-pos" data-symbol="${escapeHtml(pos.symbol)}">
              ✕ 1-TAP CLOSE
            </button>
          </div>
        </article>
      `;
    })
    .join('');
}

// ── Tab 3: 13-Coin OrderFlow Radar Renderer ────────────────────────────────
function renderRadarScreen() {
  const container = document.getElementById('radarContainer');
  const subEl = document.getElementById('radarSubSummary');
  if (!container) return;

  const hotCount = state.radar.filter((r) => r.volSpike >= r.volThreshold).length;
  if (subEl) {
    subEl.textContent = `10 Majors + 3 Alphas • ${hotCount} Hot Vol Signals`;
  }

  let list = state.radar.filter((item) => {
    if (state.radarFilter === 'MAJOR') return item.tier === 'MAJOR';
    if (state.radarFilter === 'ALPHA') return item.tier === 'ALPHA';
    return true;
  });

  list = [...list].sort((a, b) => {
    if (state.radarSort === 'BOX') {
      // Sort by closest to 0% or 100% 30m box breakout boundary
      const distA = Math.abs(a.boxPct - 50);
      const distB = Math.abs(b.boxPct - 50);
      return distB - distA;
    }
    return b.volSpike - a.volSpike;
  });

  container.innerHTML = list
    .map((c) => {
      const isHot = c.volSpike >= c.volThreshold;
      const volRatioPct = clamp((c.volSpike / Math.max(c.volThreshold * 1.35, 3.0)) * 100, 6, 100);
      const clampedBox = clamp(c.boxPct, 2, 98);
      const boxZoneColor = c.boxPct >= 85 ? 'text-pos' : (c.boxPct <= 15 ? 'text-neg' : '');

      return `
        <div class="radar-card ${isHot ? 'hot-spike' : ''}">
          <div class="radar-top">
            <div class="radar-coin-left">
              <div class="coin-avatar ${c.tier === 'ALPHA' ? 'alpha' : ''}" style="width:34px;height:34px;font-size:11.5px">
                ${escapeHtml(c.coin.slice(0, 4))}
              </div>
              <div>
                <div style="display:flex;align-items:center;gap:6px">
                  <span class="radar-sym">${escapeHtml(c.coin)}</span>
                  <span class="tag-pill ${c.tier === 'ALPHA' ? 'alpha' : 'major'}">${c.tier}</span>
                  ${
                    c.hasOpenPos
                      ? `<span class="tag-pill ${c.openSide === 'LONG' ? 'long' : 'short'}">OPEN ${c.openSide}</span>`
                      : ''
                  }
                </div>
                <div class="radar-price">${c.price > 0 ? `$${fmtPrice(c.price)}` : 'LIVE FEED'}</div>
              </div>
            </div>

            <button type="button" class="btn-quick-trade" data-action="open-manual" data-coin="${escapeHtml(c.coin)}">
              ⚡ TRADE
            </button>
          </div>

          <div class="radar-meters">
            <div class="meter-box">
              <div class="meter-head">
                <span>VOL SPIKE</span>
                <span class="${isHot ? 'text-pos' : 'text-cyan'}" style="font-weight:700">
                  ${c.volSpike.toFixed(2)}x / ${c.volThreshold.toFixed(2)}x
                </span>
              </div>
              <div class="meter-track">
                <div class="meter-fill-vol ${isHot ? 'hot' : ''}" style="width:${volRatioPct.toFixed(1)}%"></div>
              </div>
            </div>

            <div class="meter-box">
              <div class="meter-head">
                <span>30M BOX POS</span>
                <span class="${boxZoneColor}" style="font-weight:700">${Math.round(c.boxPct)}%</span>
              </div>
              <div class="box-track">
                <div class="box-marker" style="left:${clampedBox.toFixed(1)}%"></div>
              </div>
            </div>
          </div>
        </div>
      `;
    })
    .join('');
}

// ── Tab 4: Closed Trade Ledger Renderer ────────────────────────────────────
function formatReasonBadge(reason) {
  const r = String(reason || 'CLOSE').toUpperCase();
  let cls = '';
  if (r.includes('BANK') || r.includes('TAKE_PROFIT') || r.includes('BREAKEVEN') || r.includes('RUNNER')) {
    cls = 'banked';
  } else if (r.includes('STOP_LOSS') || r.includes('LOSS')) {
    cls = 'stop';
  }
  const shortLabel = r
    .replace('RUNNER_6H_CLOSE', '6H_RUNNER')
    .replace('BREAKEVEN_LOCK', 'BE_LOCK');
  return `<span class="reason-badge ${cls}">${escapeHtml(shortLabel)}</span>`;
}

function renderLedgerScreen() {
  const container = document.getElementById('ledgerContainer');
  if (!container) return;

  const filtered = state.overview.trades.filter((t) => {
    if (state.ledgerFilter === 'WIN') return t.result === 'WIN';
    if (state.ledgerFilter === 'LOSS') return t.result === 'LOSS';
    return true;
  });

  const sumNet = filtered.reduce((s, t) => s + t.netPnl, 0);
  const sumFees = filtered.reduce((s, t) => s + t.fee, 0);

  const netEl = document.getElementById('ledgerSumNet');
  if (netEl) {
    netEl.textContent = fmtUsd(sumNet, 2, true);
    netEl.className = `sub-stat-val ${sumNet >= 0 ? 'text-pos' : 'text-neg'}`;
  }
  const feeEl = document.getElementById('ledgerSumFees');
  if (feeEl) feeEl.textContent = fmtUsd(sumFees, 2);

  const cntEl = document.getElementById('ledgerSumCount');
  if (cntEl) cntEl.textContent = `${filtered.length} Trades`;

  if (filtered.length === 0) {
    container.innerHTML = `
      <div class="glass-card empty-state">
        <div class="mono" style="color:var(--text-secondary)">No closed trades match filter "${state.ledgerFilter}".</div>
      </div>
    `;
    return;
  }

  container.innerHTML = filtered
    .slice(0, 60)
    .map((t) => {
      const isWin = t.netPnl >= 0;
      const sideCls = t.side === 'LONG' ? 'long' : 'short';
      return `
        <div class="ledger-card">
          <div class="ledger-top">
            <div class="ledger-sym-wrap">
              <strong style="font-family:var(--font-display);font-size:15px">${escapeHtml(t.coin)}</strong>
              <span class="tag-pill ${sideCls}">${t.side}</span>
              ${formatReasonBadge(t.reason)}
            </div>
            <div class="mono ${isWin ? 'text-pos' : 'text-neg'}" style="font-size:14px;font-weight:800">
              ${fmtUsd(t.netPnl, 4, true)}
            </div>
          </div>

          <div class="ledger-mid">
            <span>${fmtPrice(t.entry)} → ${fmtPrice(t.exit)}</span>
            <span style="font-size:10px;color:var(--text-muted)">${escapeHtml(fmtShortTime(t.timestamp))}</span>
          </div>

          <div class="ledger-pnl-breakdown">
            <span>Gross: <strong style="color:var(--text-secondary)">${fmtUsd(t.rawPnl, 4, true)}</strong></span>
            <span>Fee: <strong class="text-amber">-${fmtUsd(Math.abs(t.fee), 4)}</strong></span>
            <span>Net: <strong class="${isWin ? 'text-pos' : 'text-neg'}">${fmtUsd(t.netPnl, 4, true)}</strong></span>
          </div>
        </div>
      `;
    })
    .join('');
}

// ── Tab 5: Launch & Settings Sync ──────────────────────────────────────────
function syncConfigSlidersFromState() {
  const cfg = state.config;
  const pairs = [
    ['sliderMajorRisk', 'lblMajorRisk', cfg.major_tier_risk_pct, '%', 1],
    ['sliderAplusRisk', 'lblAplusRisk', cfg.aplus_major_risk_pct, '%', 1],
    ['sliderAlphaRisk', 'lblAlphaRisk', cfg.risk_per_trade_pct, '%', 1],
    ['sliderMajorVol', 'lblMajorVol', cfg.major_vol_spike_multiplier, 'x', 2],
    ['sliderAlphaVol', 'lblAlphaVol', cfg.vol_spike_multiplier, 'x', 2]
  ];
  for (const [sId, lId, val, unit, dec] of pairs) {
    const sEl = document.getElementById(sId);
    const lEl = document.getElementById(lId);
    if (sEl) sEl.value = String(val);
    if (lEl) lEl.textContent = `${num(val).toFixed(dec)}${unit}`;
  }
}

function renderLaunchLockStatus() {
  const checkedCount = Object.values(state.checklist).filter(Boolean).length;
  const tagEl = document.getElementById('checklistProgressTag');
  if (tagEl) {
    tagEl.textContent = `${checkedCount} / 5 VERIFIED`;
    tagEl.className = `tag-pill ${checkedCount === 5 ? 'long' : 'taker'}`;
  }

  const isLive = Boolean(state.config.live_mode || state.overview.liveMode);
  const titleEl = document.getElementById('liveLockStatusTitle');
  const subEl = document.getElementById('liveLockStatusSub');
  const btnEl = document.getElementById('btnLiveModeGuard');
  if (titleEl && subEl && btnEl) {
    if (isLive) {
      titleEl.textContent = 'LIVE EXECUTION ARMED';
      titleEl.style.color = '#FF6B8B';
      subEl.textContent = 'live_mode: true • Real Binance Futures orders active';
      btnEl.textContent = 'RETURN TO SIM';
    } else {
      titleEl.textContent = 'SIMULATION SHIELD LOCKED';
      titleEl.style.color = 'var(--neon-emerald)';
      subEl.textContent = 'live_mode: false • Protected against accidental live orders';
      btnEl.textContent = checkedCount === 5 ? '🛡 UNLOCK GUARD' : '🔒 LOCKED';
    }
  }
}

// ── Bottom Sheet Modal Controller (Edit TP/SL, Close Confirm, Manual Order)
function openModal(htmlContent) {
  const backdrop = document.getElementById('modalBackdrop');
  const sheet = document.getElementById('modalSheetContent');
  if (!backdrop || !sheet) return;
  sheet.innerHTML = `<div class="sheet-handle"></div>${htmlContent}`;
  backdrop.classList.add('open');
  backdrop.setAttribute('aria-hidden', 'false');
}

function closeModal() {
  const backdrop = document.getElementById('modalBackdrop');
  if (!backdrop) return;
  backdrop.classList.remove('open');
  backdrop.setAttribute('aria-hidden', 'true');
}

async function dispatchTradeCommand(payload, successMsg) {
  try {
    await apiFetch('/api/v1/trade/command', {
      method: 'POST',
      body: payload
    });
    showToast(successMsg, 'ok');
    closeModal();
    setTimeout(() => pollCoreEndpoints(true), 350);
  } catch (err) {
    showToast(`Command rejected: ${err.message}`, 'err');
  }
}

function openEditTpSlModal(symbol) {
  const pos = state.positions.find((p) => p.symbol === symbol);
  if (!pos) return;
  const isBuy = pos.side === 'BUY';
  const sgn = isBuy ? 1 : -1;

  openModal(`
    <h2 class="sheet-title">Edit TP / SL — ${escapeHtml(pos.coin)} ${pos.sideLabel}</h2>
    <div class="sheet-subtitle">
      Entry ${fmtPrice(pos.entryPrice)} • Live Mark ${fmtPrice(pos.currentPrice)}
    </div>

    <div class="preset-chips" id="tpslQuickPresets">
      <button type="button" class="preset-chip" data-preset-sl="${(pos.entryPrice * (1 + sgn * 0.0006)).toPrecision(6)}">
        SL → Lock BE+Fee
      </button>
      <button type="button" class="preset-chip" data-preset-tp="${(pos.entryPrice * (1 + sgn * 0.015)).toPrecision(6)}">
        TP +1.5%
      </button>
      <button type="button" class="preset-chip" data-preset-tp="${(pos.entryPrice * (1 + sgn * 0.05)).toPrecision(6)}">
        TP +5.0%
      </button>
      <button type="button" class="preset-chip" data-preset-tp="${(pos.entryPrice * (1 + sgn * 0.25)).toPrecision(6)}">
        TP +25% Moon
      </button>
    </div>

    <div class="form-group">
      <label class="form-label" for="modalInputTp"><span>Take Profit Price (USDT)</span><span class="text-pos">TARGET</span></label>
      <input id="modalInputTp" type="number" step="any" class="glass-input" value="${pos.tp}" />
    </div>

    <div class="form-group">
      <label class="form-label" for="modalInputSl"><span>Stop Loss Price (USDT)</span><span class="text-neg">GUARD</span></label>
      <input id="modalInputSl" type="number" step="any" class="glass-input" value="${pos.sl}" />
    </div>

    <div class="pos-actions-row" style="margin-top:16px">
      <button type="button" class="btn-glass" id="btnCancelModal">CANCEL</button>
      <button type="button" class="btn-primary" id="btnConfirmTpSl">ATOMIC UPDATE</button>
    </div>
  `);

  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
  document.getElementById('tpslQuickPresets')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    if (btn.dataset.presetSl) document.getElementById('modalInputSl').value = btn.dataset.presetSl;
    if (btn.dataset.presetTp) document.getElementById('modalInputTp').value = btn.dataset.presetTp;
  });
  document.getElementById('btnConfirmTpSl')?.addEventListener('click', () => {
    const tp = num(document.getElementById('modalInputTp')?.value, 0);
    const sl = num(document.getElementById('modalInputSl')?.value, 0);
    if (tp <= 0 || sl <= 0) {
      showToast('Enter valid positive TP and SL prices', 'err');
      return;
    }
    dispatchTradeCommand(
      { action: 'UPDATE_TPSL', symbol: pos.symbol, side: pos.side, tp, sl },
      `Queued UPDATE_TPSL for ${pos.coin}`
    );
  });
}

function openCloseConfirmModal(symbol) {
  const pos = state.positions.find((p) => p.symbol === symbol);
  if (!pos) return;

  openModal(`
    <h2 class="sheet-title">Close ${escapeHtml(pos.coin)} ${pos.sideLabel}?</h2>
    <div class="sheet-subtitle">
      Queues atomic CLOSE_POSITION command at live market price.
    </div>

    <div class="pos-price-grid" style="grid-template-columns:repeat(3,1fr);margin-bottom:16px">
      <div>
        <div class="p-cell-lbl">Mark Price</div>
        <div class="p-cell-val">${fmtPrice(pos.currentPrice)}</div>
      </div>
      <div>
        <div class="p-cell-lbl">Est. uPnL</div>
        <div class="p-cell-val ${pos.unrealizedPnl >= 0 ? 'text-pos' : 'text-neg'}">${fmtUsd(pos.unrealizedPnl, 3, true)}</div>
      </div>
      <div>
        <div class="p-cell-lbl">Banked</div>
        <div class="p-cell-val text-pos">+$${pos.bankedPnl.toFixed(3)}</div>
      </div>
    </div>

    <div class="pos-actions-row">
      <button type="button" class="btn-glass" id="btnCancelModal">KEEP OPEN</button>
      <button type="button" class="btn-danger" id="btnConfirmClosePos">✕ CONFIRM CLOSE</button>
    </div>
  `);

  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
  document.getElementById('btnConfirmClosePos')?.addEventListener('click', () => {
    dispatchTradeCommand(
      { action: 'CLOSE_POSITION', symbol: pos.symbol, side: pos.side },
      `Queued CLOSE_POSITION for ${pos.coin}`
    );
  });
}

function openEmergencyCloseAllModal() {
  if (state.positions.length === 0) return;
  const listStr = state.positions.map((p) => `${p.coin} (${p.sideLabel})`).join(', ');

  openModal(`
    <h2 class="sheet-title" style="color:#FF6B8B">Emergency Close All (${state.positions.length})</h2>
    <div class="sheet-subtitle">
      Terminates all open positions immediately: ${escapeHtml(listStr)}
    </div>

    <div class="pos-actions-row" style="margin-top:14px">
      <button type="button" class="btn-glass" id="btnCancelModal">ABORT</button>
      <button type="button" class="btn-danger" id="btnConfirmCloseAll">🚨 CLOSE ALL NOW</button>
    </div>
  `);

  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
  document.getElementById('btnConfirmCloseAll')?.addEventListener('click', async () => {
    try {
      await apiFetch('/api/v1/trade/command', {
        method: 'POST',
        body: { action: 'CLOSE_ALL', symbol: 'ALL' }
      });
      showToast('Emergency CLOSE_ALL dispatched', 'ok');
      closeModal();
      setTimeout(() => pollCoreEndpoints(true), 350);
    } catch {
      // Fallback: queue individual CLOSE_POSITION for each open symbol
      for (const p of state.positions) {
        await dispatchTradeCommand(
          { action: 'CLOSE_POSITION', symbol: p.symbol, side: p.side },
          `Closing ${p.coin}`
        );
      }
    }
  });
}

function openManualTradeModal(coin) {
  const item = state.radar.find((r) => r.coin === coin) || {
    coin,
    symbol: fullPerpSymbol(coin),
    price: 0,
    volSpike: 1.0,
    boxPct: 50
  };
  let selectedSide = item.boxPct < 30 ? 'SELL' : 'BUY';
  const refPrice = item.price > 0 ? item.price : 1.0;

  const calcPresetTpSl = (side, entry) => {
    const sgn = side === 'BUY' ? 1 : -1;
    return {
      tp: Number((entry * (1 + sgn * 0.0085)).toPrecision(6)),
      sl: Number((entry * (1 - sgn * 0.0042)).toPrecision(6))
    };
  };
  const initTpSl = calcPresetTpSl(selectedSide, refPrice);

  openModal(`
    <h2 class="sheet-title">Manual Order Ticket — ${escapeHtml(item.coin)}</h2>
    <div class="sheet-subtitle">
      ${escapeHtml(item.symbol)} • Vol ${item.volSpike.toFixed(2)}x • 30m Box ${Math.round(item.boxPct)}%
    </div>

    <div class="side-selector" id="manualSideSelector">
      <button type="button" class="side-opt ${selectedSide === 'BUY' ? 'active-long' : ''}" data-side="BUY">
        ▲ LONG (BUY)
      </button>
      <button type="button" class="side-opt ${selectedSide === 'SELL' ? 'active-short' : ''}" data-side="SELL">
        ▼ SHORT (SELL)
      </button>
    </div>

    <div class="form-group">
      <label class="form-label" for="manualPrice"><span>Reference Entry Price (USDT)</span><span>POST-ONLY</span></label>
      <input id="manualPrice" type="number" step="any" class="glass-input" value="${refPrice}" />
    </div>

    <div class="pos-actions-row" style="margin-bottom:14px">
      <div>
        <label class="form-label" for="manualTp"><span class="text-pos">TP (+0.85%)</span></label>
        <input id="manualTp" type="number" step="any" class="glass-input" value="${initTpSl.tp}" />
      </div>
      <div>
        <label class="form-label" for="manualSl"><span class="text-neg">SL (-0.42%)</span></label>
        <input id="manualSl" type="number" step="any" class="glass-input" value="${initTpSl.sl}" />
      </div>
    </div>

    <div class="pos-actions-row">
      <button type="button" class="btn-glass" id="btnCancelModal">CANCEL</button>
      <button type="button" class="btn-primary" id="btnSubmitManual">⚡ DISPATCH ORDER</button>
    </div>
  `);

  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);

  const sideWrap = document.getElementById('manualSideSelector');
  sideWrap?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-side]');
    if (!btn) return;
    selectedSide = btn.dataset.side;
    sideWrap.querySelectorAll('.side-opt').forEach((b) => {
      b.className = 'side-opt';
      if (b.dataset.side === selectedSide) {
        b.classList.add(selectedSide === 'BUY' ? 'active-long' : 'active-short');
      }
    });
    const curEntry = num(document.getElementById('manualPrice')?.value, refPrice);
    const next = calcPresetTpSl(selectedSide, curEntry);
    document.getElementById('manualTp').value = next.tp;
    document.getElementById('manualSl').value = next.sl;
  });

  document.getElementById('btnSubmitManual')?.addEventListener('click', () => {
    const price = num(document.getElementById('manualPrice')?.value, 0);
    const tp = num(document.getElementById('manualTp')?.value, 0);
    const sl = num(document.getElementById('manualSl')?.value, 0);
    if (price <= 0) {
      showToast('Valid reference entry price required', 'err');
      return;
    }
    dispatchTradeCommand(
      {
        action: 'OPEN_MANUAL',
        symbol: item.symbol,
        side: selectedSide,
        price,
        tp,
        sl
      },
      `Dispatched ${item.coin} ${selectedSide} ticket`
    );
  });
}

// ── Navigation & Event Wiring ──────────────────────────────────────────────
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('.screen-view').forEach((sec) => {
    sec.classList.toggle('active', sec.id === `screen-${tabName}`);
  });
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });

  if (tabName === 'pulse') {
    requestAnimationFrame(drawEquityChart);
  } else if (tabName === 'launch') {
    pollHealthAndConfig(true);
  }
}

function bindEvents() {
  // Bottom Tab Bar navigation
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Delegated clicks for spotlights, position buttons, radar trade buttons
  document.body.addEventListener('click', (e) => {
    const gotoEl = e.target.closest('[data-goto-tab]');
    if (gotoEl) {
      switchTab(gotoEl.dataset.gotoTab);
      return;
    }

    const actBtn = e.target.closest('[data-action]');
    if (!actBtn) return;
    const action = actBtn.dataset.action;
    if (action === 'edit-tpsl') openEditTpSlModal(actBtn.dataset.symbol);
    else if (action === 'close-pos') openCloseConfirmModal(actBtn.dataset.symbol);
    else if (action === 'open-manual') openManualTradeModal(actBtn.dataset.coin);
  });

  // Backdrop tap closes modal
  const backdrop = document.getElementById('modalBackdrop');
  backdrop?.addEventListener('click', (e) => {
    if (e.target === backdrop) closeModal();
  });

  // Manual sync button
  document.getElementById('btnManualSync')?.addEventListener('click', () => {
    pollCoreEndpoints(true);
    pollHealthAndConfig(true);
    showToast('Telemetry synced from V18 node', 'ok');
  });

  // Chart range selector
  document.getElementById('chartRangeGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-range]');
    if (!btn) return;
    state.chartRange = btn.dataset.range;
    state.scrubIndex = null;
    document.querySelectorAll('#chartRangeGroup .seg-btn').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    drawEquityChart();
  });

  // Emergency Close All button
  document.getElementById('btnEmergencyCloseAll')?.addEventListener('click', openEmergencyCloseAllModal);

  // Radar tier filter & sort
  document.getElementById('radarFilterGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-tier]');
    if (!btn) return;
    state.radarFilter = btn.dataset.tier;
    document.querySelectorAll('#radarFilterGroup .filter-pill').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    renderRadarScreen();
  });

  document.getElementById('btnRadarSort')?.addEventListener('click', (e) => {
    state.radarSort = state.radarSort === 'SPIKE' ? 'BOX' : 'SPIKE';
    e.currentTarget.textContent = state.radarSort === 'SPIKE' ? 'SORT: SPIKE ↓' : 'SORT: BOX ⚡';
    renderRadarScreen();
  });

  // Ledger filter pills
  document.getElementById('ledgerFilterGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-filter]');
    if (!btn) return;
    state.ledgerFilter = btn.dataset.filter;
    document.querySelectorAll('#ledgerFilterGroup .filter-pill').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    renderLedgerScreen();
  });

  // Launch screen: Endpoint presets & Save
  const inputBase = document.getElementById('inputApiBase');
  const inputPin = document.getElementById('inputAppPin');
  if (inputBase) inputBase.value = state.apiBase;
  if (inputPin) inputPin.value = state.appPin;

  document.querySelectorAll('.preset-chip[data-preset]').forEach((chip) => {
    chip.addEventListener('click', () => {
      const p = chip.dataset.preset;
      if (!inputBase) return;
      if (p === 'auto') inputBase.value = detectAutoApiBase();
      else if (p === 'local') inputBase.value = 'http://127.0.0.1:8580';
      else if (p === 'cloud') inputBase.value = 'https://v18-node.your-vps.com';
    });
  });

  document.getElementById('btnSaveEndpoint')?.addEventListener('click', async () => {
    const cleanUrl = sanitizeApiBase(inputBase?.value || '') || detectAutoApiBase();
    const pinVal = (inputPin?.value || '').trim();
    state.apiBase = cleanUrl;
    state.appPin = pinVal;
    if (inputBase) inputBase.value = cleanUrl;

    try {
      localStorage.setItem(STORAGE_KEYS.API_BASE, cleanUrl);
      localStorage.setItem(STORAGE_KEYS.APP_PIN, pinVal);
    } catch { /* ignore */ }

    showToast(`Connecting to ${cleanUrl}...`, 'ok');
    startRealtimeEngine();
  });

  // Launch screen: Risk Sliders live labels + PATCH /api/v1/config
  const sliderBindings = [
    ['sliderMajorRisk', 'lblMajorRisk', '%', 1],
    ['sliderAplusRisk', 'lblAplusRisk', '%', 1],
    ['sliderAlphaRisk', 'lblAlphaRisk', '%', 1],
    ['sliderMajorVol', 'lblMajorVol', 'x', 2],
    ['sliderAlphaVol', 'lblAlphaVol', 'x', 2]
  ];
  for (const [sId, lId, unit, dec] of sliderBindings) {
    document.getElementById(sId)?.addEventListener('input', (e) => {
      state.configDirty = true;
      const lEl = document.getElementById(lId);
      if (lEl) lEl.textContent = `${num(e.target.value).toFixed(dec)}${unit}`;
    });
  }

  document.getElementById('btnSaveRiskConfig')?.addEventListener('click', async () => {
    const patchBody = {
      major_tier_risk_pct: num(document.getElementById('sliderMajorRisk')?.value, 8.0),
      aplus_major_risk_pct: num(document.getElementById('sliderAplusRisk')?.value, 12.0),
      risk_per_trade_pct: num(document.getElementById('sliderAlphaRisk')?.value, 4.5),
      major_vol_spike_multiplier: num(document.getElementById('sliderMajorVol')?.value, 2.15),
      vol_spike_multiplier: num(document.getElementById('sliderAlphaVol')?.value, 2.3)
    };
    try {
      const updated = await apiFetch('/api/v1/config', {
        method: 'PATCH',
        body: patchBody
      });
      state.configDirty = false;
      state.config = normalizeConfig(updated);
      syncConfigSlidersFromState();
      showToast('V18 Risk & Conviction parameters updated', 'ok');
    } catch (err) {
      showToast(`Config update failed: ${err.message}`, 'err');
    }
  });

  // Go-Live Checklist persistence
  document.querySelectorAll('.golive-check').forEach((cb) => {
    const key = cb.dataset.check;
    cb.checked = Boolean(state.checklist[key]);
    cb.addEventListener('change', () => {
      state.checklist[key] = cb.checked;
      saveChecklist();
      renderLaunchLockStatus();
    });
  });

  // Live Mode Safety Guard Modal (never enables live_mode silently!)
  document.getElementById('btnLiveModeGuard')?.addEventListener('click', () => {
    const isLive = Boolean(state.config.live_mode || state.overview.liveMode);
    if (isLive) {
      openModal(`
        <h2 class="sheet-title">Re-Engage Simulation Shield?</h2>
        <div class="sheet-subtitle">Switches live_mode back to false immediately.</div>
        <div class="pos-actions-row">
          <button type="button" class="btn-glass" id="btnCancelModal">CANCEL</button>
          <button type="button" class="btn-primary" id="btnConfirmSimLock">ACTIVATE SIM SHIELD</button>
        </div>
      `);
      document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
      document.getElementById('btnConfirmSimLock')?.addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/v1/config', { method: 'PATCH', body: { live_mode: false } });
          state.config = normalizeConfig(res);
          closeModal();
          renderAll();
          showToast('Simulation Shield re-engaged (live_mode: false)', 'ok');
        } catch (err) {
          showToast(err.message, 'err');
        }
      });
      return;
    }

    const checkedCount = Object.values(state.checklist).filter(Boolean).length;
    if (checkedCount < 5) {
      showToast(`Complete all 5 Go-Live safety checks first (${checkedCount}/5)`, 'err');
      return;
    }

    openModal(`
      <h2 class="sheet-title" style="color:#FF6B8B">Institutional Go-Live Safety Gate</h2>
      <div class="sheet-subtitle">
        SIMULATION SHIELD keeps local testing 100% risk-free. Only arm LIVE mode once deployed on your whitelisted Tokyo/Frankfurt Cloud VPS.
      </div>
      <div class="form-group">
        <label class="form-label" for="confirmLivePhrase">
          <span>Type "ARM LIVE VPS" to unlock</span>
        </label>
        <input id="confirmLivePhrase" type="text" class="glass-input" placeholder="ARM LIVE VPS" autocomplete="off" />
      </div>
      <div class="pos-actions-row">
        <button type="button" class="btn-glass" id="btnCancelModal">KEEP SIM SAFE</button>
        <button type="button" class="btn-danger" id="btnConfirmArmLive">ARM LIVE</button>
      </div>
    `);
    document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
    document.getElementById('btnConfirmArmLive')?.addEventListener('click', async () => {
      const phrase = (document.getElementById('confirmLivePhrase')?.value || '').trim();
      if (phrase !== 'ARM LIVE VPS') {
        showToast('Confirmation phrase mismatch — SIM Shield kept locked', 'err');
        return;
      }
      try {
        const res = await apiFetch('/api/v1/config', {
          method: 'PATCH',
          body: { live_mode: true, confirm_live_ip_whitelisted: true }
        });
        state.config = normalizeConfig(res);
        closeModal();
        renderAll();
        showToast('LIVE mode armed on remote node', 'ok');
      } catch (err) {
        showToast(`Guard blocked: ${err.message}`, 'err');
      }
    });
  });
}

// ── PWA Service Worker Registration (Safe on HTTP/HTTPS, Skips Capacitor file/custom scheme)
function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  const proto = window.location.protocol;
  if (proto !== 'http:' && proto !== 'https:') return;
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  });
}

// ── Boot Sequence ──────────────────────────────────────────────────────────
function initApp() {
  hydrateCachedSnapshot();
  syncConfigSlidersFromState();
  bindEvents();
  bindChartInteractions();
  renderAll();
  const hashTab = (window.location.hash || '').replace('#', '').toLowerCase();
  if (['pulse', 'positions', 'radar', 'ledger', 'launch'].includes(hashTab)) switchTab(hashTab);
  window.addEventListener('hashchange', () => {
    const t = (window.location.hash || '').replace('#', '').toLowerCase();
    if (['pulse', 'positions', 'radar', 'ledger', 'launch'].includes(t)) switchTab(t);
  });
  startRealtimeEngine();
  registerServiceWorker();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initApp);
} else {
  initApp();
}
