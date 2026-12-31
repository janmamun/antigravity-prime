/* ═══════════════════════════════════════════════════════════════════════════
   x.ANTIGRAVITY PRIME V18 — 2026/2027 BINANCE-GRADE MISSION CONTROL ENGINE
   Zero-Build Pure ES6 • LITE/PRO UX • Dual Spline/Bar Retina Canvas • WS + Poll
   ═══════════════════════════════════════════════════════════════════════════ */

const MAJOR_COINS = ['BTC', 'ETH', 'SOL', 'AVAX', 'LINK', 'SUI', 'NEAR', 'ADA', 'ARB', 'DOT', 'DOGE', 'BNB', 'OP'];
const ALPHA_COINS = ['WCT', 'INIT', 'KAIA'];
const ALL_13_COINS = [...MAJOR_COINS, ...ALPHA_COINS];
const ALPHA_SET = new Set(ALPHA_COINS);
const QUARANTINED_SET = new Set(['ARB', 'SUI', 'ADA']);

const STORAGE_KEYS = {
  API_BASE: 'v18_api_base',
  APP_PIN: 'v18_app_pin',
  SNAPSHOT: 'v18_cached_snapshot_v2',
  CHECKLIST: 'v18_golive_checklist_v1',
  UX_MODE: 'v18_ux_mode',
  MASK_BAL: 'v18_mask_balances'
};

const EXPLAINERS = {
  winrate: {
    title: 'Win Rate & Asymmetric Edge',
    body: 'Win Rate measures the percentage of closed trades finishing profitable after exchange fees. Because V18 uses a 50/25/25 Free-Roll runner with uncapped +25% wave targets and tight -0.42% structural stops, even a ~48–55% win rate produces positive compound growth.'
  },
  pf: {
    title: 'Profit Factor (Gross Win ÷ Loss)',
    body: 'Profit Factor compares total dollars won against total dollars lost after fees. Any value above 1.00x means the system is net profitable; 1.15x–1.50x+ indicates strong institutional quantitative edge.'
  },
  maker: {
    title: 'Post-Only Maker 0.02% Fee Edge',
    body: 'Market (Taker) orders pay 0.04%–0.05% per leg on Binance Futures, eating ~60%+ of scalping edge. V18 places resting Post-Only Maker limit orders at 0.02% (0.018% with BNB discount), cutting fee drag in half.'
  },
  dd: {
    title: '5.0% Daily Circuit Breaker & Slots',
    body: 'V18 limits concurrent exposure to at most 3 isolated-risk positions at 5x leverage and automatically halts new entries for the day if equity ever dips 5.0% from the session baseline.'
  },
  freeroll: {
    title: 'How 50 / 25 / 25 Free-Roll Works',
    body: '1) At +0.48% gain, V18 banks 50% of the position in cash—enough to pay for the entire -0.42% stop on the remaining half (making the trade mathematically risk-free!).\n2) At +1.05%, it banks another 25% (75% cash locked).\n3) The final 25% "Moonbag" rides uncapped multi-hour trend waves up to +25%.'
  }
};

// ── Utility Helpers ────────────────────────────────────────────────────────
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
  if (signed) return `${n >= 0 ? '+' : '-'}$${absStr}`;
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

function sanitizeApiBase(urlStr) {
  if (!urlStr) return '';
  let clean = String(urlStr).trim().replace(/\/+$/, '');
  clean = clean.replace(/\/app(\/index\.html)?$/i, '');
  return clean;
}

function detectAutoApiBase() {
  const { protocol, origin, port, pathname } = window.location;
  if (protocol === 'http:' || protocol === 'https:') {
    if (port === '8580' || pathname.startsWith('/app')) return origin;
  }
  return 'http://108.61.223.136:8580';
}

function getEffectiveApiBase() {
  const saved = sanitizeApiBase(localStorage.getItem(STORAGE_KEYS.API_BASE) || '');
  return saved || detectAutoApiBase();
}

// ── Central Reactive State ─────────────────────────────────────────────────
const state = {
  activeTab: 'pulse',
  uxMode: localStorage.getItem(STORAGE_KEYS.UX_MODE) === 'lite' ? 'lite' : 'pro',
  maskBalances: localStorage.getItem(STORAGE_KEYS.MASK_BAL) === '1',
  currencyUnit: 'USDT', // 'USDT' | 'BTC'
  previewDemoPos: false,

  apiBase: getEffectiveApiBase(),
  appPin: localStorage.getItem(STORAGE_KEYS.APP_PIN) || '',
  connMode: 'syncing',
  lastWsMsgAt: 0,
  lastEquityRendered: null,

  chartType: 'curve', // 'curve' | 'bars'
  chartRange: '50', // '25' | '50' | '150' | 'all'
  scrubIndex: null,

  radarFilter: 'ALL', // 'ALL' | 'HOT' | 'MAJOR' | 'ALPHA'
  radarSort: 'SPIKE', // 'SPIKE' | 'BOX' | 'PNL'
  radarSearch: '',

  ledgerFilter: 'ALL', // 'ALL' | 'WIN' | 'LOSS' | 'BANKED'

  checklist: loadChecklist(),
  configDirty: false,

  btcPrice: 46700,
  latestLoop: 0,
  recentLogs: [],

  overview: {
    capital: 101.96,
    initialCapital: 100.0,
    unrealizedPnl: 0.0,
    totalEquity: 101.96,
    realizedPnl: 1.96,
    roiPct: 1.96,
    sessionPeakEquity: 102.06,
    dailyDrawdownPct: 0.0,
    wins: 222,
    losses: 230,
    winRate: 49.1,
    recent50WinRate: 58.0,
    totalFees: 6.51,
    grossBeforeFees: 8.47,
    profitFactor: 1.08,
    liveMode: false,
    equityCurve: [
      { label: 'Start', equity: 100.0 },
      { label: 'T#150', equity: 100.85 },
      { label: 'T#300', equity: 101.55 },
      { label: 'LIVE', equity: 101.96 }
    ],
    trades: []
  },

  positions: [],

  radar: ALL_13_COINS.map((coin) => ({
    coin,
    symbol: `${coin}/USDT:USDT`,
    tier: ALPHA_SET.has(coin) ? 'ALPHA' : 'MAJOR',
    quarantined: QUARANTINED_SET.has(coin),
    price: 0,
    volSpike: 1.0,
    volThreshold: ALPHA_SET.has(coin) ? 2.3 : 2.15,
    boxPct: 50,
    boxZone: 'EQUILIBRIUM',
    signalState: 'SCANNING',
    coinTrades: 0,
    coinWinRate: 50.0,
    coinNetPnl: 0.0,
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
    uptimeText: 'ONLINE'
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
  } catch { /* ignore */ }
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
    if (cached.btcPrice) state.btcPrice = cached.btcPrice;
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
        config: state.config,
        btcPrice: state.btcPrice
      })
    );
  } catch { /* ignore */ }
}

// ── Schema Normalizers (100% Matched to v18_mobile_api.py) ─────────────────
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
      const currentPrice = num(p.mark_price ?? p.current_price ?? p.live_price ?? p.price, entryPrice);
      const qty = num(p.qty ?? p.contracts ?? p.amount, 0);
      const origQty = num(p.orig_qty ?? p.initial_qty, qty);
      const leverage = num(p.leverage, state.config.leverage || 5);
      const notional = num(p.notional ?? p.size_usd, qty * entryPrice);
      const margin = num(p.margin, Math.max(notional / Math.max(leverage, 1), 0.01));

      const sgn = isBuy ? 1 : -1;
      const calcUpnl = entryPrice > 0 ? qty * entryPrice * (sgn * (currentPrice - entryPrice) / entryPrice) : 0;
      const unrealizedPnl = num(p.unrealized_pnl ?? p.upnl, calcUpnl);
      const calcRoe = entryPrice > 0
        ? sgn * ((currentPrice - entryPrice) / entryPrice) * leverage * 100
        : (unrealizedPnl / margin) * 100;
      const roePct = num(p.roe_pct ?? p.roe, calcRoe);

      const tier1Banked = Boolean(p.tier1_banked ?? p.partial_50_banked ?? p.tier_1_banked);
      const tier2Banked = Boolean(p.tier2_banked ?? p.partial_70_banked ?? p.partial_75_banked);
      const trailingActive = Boolean(p.trailing_active ?? p.moonbag_active);
      const isMaker = p.entry_is_maker !== undefined
        ? Boolean(p.entry_is_maker)
        : !String(p.entry_badge || '').toUpperCase().includes('TAKER');

      const tp = num(p.tp ?? p.take_profit, 0);
      const sl = num(p.sl ?? p.stop_loss, 0);
      let progPct = num(p.progress_to_tp_pct, -1);
      if (progPct < 0 && tp > 0 && sl > 0) {
        const span = Math.max(Math.abs(tp - sl), 1e-9);
        progPct = isBuy
          ? clamp(((currentPrice - sl) / span) * 100, 2, 98)
          : clamp(((sl - currentPrice) / span) * 100, 2, 98);
      }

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
        margin,
        leverage,
        tp,
        sl,
        progressToTpPct: clamp(progPct < 0 ? 50 : progPct, 2, 98),
        unrealizedPnl,
        roePct,
        isMaker,
        tier1Banked,
        tier2Banked,
        trailingActive,
        breakevenLocked: Boolean(p.breakeven_locked ?? tier1Banked),
        bankedPnl: num(p.partial_banked_pnl ?? p.banked_pnl, 0),
        openedAt: p.opened_at ?? p.time ?? null,
        isDemo: false
      };
    });
}

function normalizeOverview(raw) {
  if (!raw) return state.overview;
  const d = raw.overview ?? raw.data ?? raw;

  const capital = num(d.wallet_capital ?? d.capital ?? d.wallet ?? d.balance, state.overview.capital);
  const initialCapital = num(d.initial_capital ?? d.starting_capital, 100);
  const posUpnlSum = state.positions.reduce((acc, p) => acc + num(p.unrealizedPnl, 0), 0);
  const unrealizedPnl = num(d.unrealized_pnl ?? d.live_unrealized_pnl ?? d.upnl, posUpnlSum);
  const totalEquity = num(d.total_equity ?? d.live_equity ?? d.equity, capital + unrealizedPnl);
  const realizedPnl = num(d.realized_pnl ?? d.total_pnl ?? d.net_total_pnl, capital - initialCapital);
  const roiPct = num(
    d.roi_pct ?? d.return_pct,
    ((totalEquity - initialCapital) / Math.max(initialCapital, 1)) * 100
  );
  const sessionPeakEquity = num(d.session_peak_equity, Math.max(totalEquity, 102.06));
  const dailyDrawdownPct = num(d.daily_drawdown_pct, 0);

  const wins = num(d.wins ?? d.total_wins, state.overview.wins);
  const losses = num(d.losses ?? d.total_losses, state.overview.losses);
  const winRate = num(d.win_rate, wins + losses > 0 ? (wins / (wins + losses)) * 100 : 0);
  const recent50WinRate = num(d.recent_50_win_rate, winRate);
  const totalFees = num(d.total_fees_paid ?? d.fees_paid, state.overview.totalFees);
  const grossBeforeFees = num(
    d.fee_efficiency?.gross_pnl_before_fees,
    realizedPnl + totalFees
  );
  const liveMode = Boolean(d.live_mode ?? (String(d.mode || '').toUpperCase() === 'LIVE'));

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
    const reason = String(t.reason || (res === 'WIN' ? 'TAKE_PROFIT' : 'STOP_LOSS'));
    return {
      id: idx,
      symbol: sym,
      coin: coinFromSymbol(t.coin || sym),
      side: sideRaw === 'SELL' || sideRaw === 'SHORT' ? 'SHORT' : 'LONG',
      entry: num(t.entry ?? t.entry_price, 0),
      exit: num(t.exit ?? t.exit_price, 0),
      result: res === 'WIN' ? 'WIN' : 'LOSS',
      reason,
      strategy: String(t.strategy || ''),
      bankBadge: t.bank_badge || (reason.includes('BANK') ? reason.split('+').pop() : null),
      rawPnl,
      fee,
      netPnl,
      timestamp: t.timestamp ?? ''
    };
  });

  const chronoTrades = [...normTrades].sort((a, b) => {
    if (!a.timestamp || !b.timestamp) return a.id - b.id;
    return String(a.timestamp).localeCompare(String(b.timestamp));
  });

  let grossWin = 0;
  let grossLoss = 0;
  for (const t of chronoTrades) {
    if (t.netPnl >= 0) grossWin += t.netPnl;
    else grossLoss += Math.abs(t.netPnl);
  }
  const computedPf = grossLoss > 0 ? grossWin / grossLoss : 1.15;
  const profitFactor = num(d.profit_factor, computedPf);

  const rawCurve = d.equity_curve ?? [];
  let equityCurve = [];
  if (Array.isArray(rawCurve) && rawCurve.length >= 2) {
    equityCurve = rawCurve.map((pt, idx) => {
      if (typeof pt === 'number') return { label: `T#${idx + 1}`, equity: pt, pnl: 0, ts: '' };
      const cSym = pt.symbol && pt.symbol !== 'SEED' && pt.symbol !== 'PRIOR_WINDOW'
        ? ` ${coinFromSymbol(pt.symbol)}`
        : '';
      return {
        label: pt.label || (pt.trade_no !== undefined ? `T#${pt.trade_no}${cSym}` : `Pt ${idx + 1}`),
        equity: num(pt.equity ?? pt.value ?? pt.y, initialCapital),
        pnl: num(pt.pnl, 0),
        ts: pt.timestamp ?? ''
      };
    });
  } else if (chronoTrades.length > 0) {
    const totalDelta = chronoTrades.reduce((s, t) => s + t.netPnl, 0);
    let running = capital - totalDelta;
    equityCurve.push({ label: 'Base', equity: Number(running.toFixed(4)), pnl: 0, ts: '' });
    chronoTrades.forEach((t, i) => {
      running += t.netPnl;
      equityCurve.push({
        label: `${t.coin} #${i + 1}`,
        equity: Number(running.toFixed(4)),
        pnl: t.netPnl,
        ts: t.timestamp
      });
    });
  } else {
    equityCurve = [
      { label: 'Initial', equity: initialCapital, pnl: 0, ts: '' },
      { label: 'Current', equity: totalEquity, pnl: totalEquity - initialCapital, ts: '' }
    ];
  }

  const lastPt = equityCurve[equityCurve.length - 1];
  if (!lastPt || Math.abs(lastPt.equity - totalEquity) > 0.0005) {
    equityCurve.push({ label: 'LIVE', equity: Number(totalEquity.toFixed(4)), pnl: unrealizedPnl, ts: '' });
  }

  return {
    capital,
    initialCapital,
    unrealizedPnl,
    totalEquity,
    realizedPnl,
    roiPct,
    sessionPeakEquity,
    dailyDrawdownPct,
    wins,
    losses,
    winRate,
    recent50WinRate,
    totalFees,
    grossBeforeFees,
    profitFactor,
    liveMode,
    equityCurve,
    trades: [...chronoTrades].reverse()
  };
}

function normalizeRadar(raw) {
  if (!raw) return state.radar;
  if (raw.btc_price) state.btcPrice = num(raw.btc_price, state.btcPrice);
  if (raw.latest_loop) state.latestLoop = num(raw.latest_loop, state.latestLoop);
  if (Array.isArray(raw.recent_logs) && raw.recent_logs.length) {
    state.recentLogs = raw.recent_logs;
  }

  const unwrapped = raw.coins ?? raw.radar ?? raw.items ?? raw.data ?? raw;
  const byCoin = new Map();
  if (Array.isArray(unwrapped)) {
    for (const item of unwrapped) {
      if (!item) continue;
      byCoin.set(coinFromSymbol(item.coin || item.symbol), item);
    }
  } else if (unwrapped && typeof unwrapped === 'object') {
    for (const [k, item] of Object.entries(unwrapped)) {
      byCoin.set(coinFromSymbol(item?.coin || item?.symbol || k), typeof item === 'object' ? item : { price: item });
    }
  }

  const openByCoin = new Map();
  for (const p of state.positions) openByCoin.set(p.coin, p.sideLabel);

  const list = ALL_13_COINS.map((coin) => {
    const src = byCoin.get(coin) || {};
    const prev = state.radar.find((r) => r.coin === coin) || {};
    const tier = String(src.tier || (ALPHA_SET.has(coin) ? 'ALPHA' : 'MAJOR')).toUpperCase().includes('ALPHA')
      ? 'ALPHA'
      : 'MAJOR';
    const defaultThresh = tier === 'ALPHA'
      ? num(state.config.vol_spike_multiplier, 2.3)
      : num(state.config.major_vol_spike_multiplier, 2.15);

    const price = num(src.price ?? src.live_price ?? src.current_price, prev.price || 0);
    if (coin === 'BTC' && price > 1000) state.btcPrice = price;

    return {
      coin,
      symbol: fullPerpSymbol(src.symbol || `${coin}/USDT:USDT`),
      tier,
      quarantined: QUARANTINED_SET.has(coin) && !state.config.allow_quarantined_coins,
      price,
      volSpike: num(src.vol_mult ?? src.vol_spike ?? src.volume_spike ?? src.spike, prev.volSpike ?? 0.9),
      volThreshold: num(src.vol_threshold ?? src.threshold, defaultThresh),
      boxPct: num(src.box_pos_pct ?? src.pos_in_box ?? src.box_pct ?? src.box, prev.boxPct ?? 50),
      boxZone: String(src.box_zone || 'MID_RANGE'),
      signalState: String(src.signal_state || 'SCANNING'),
      coinTrades: num(src.coin_trades, prev.coinTrades || 0),
      coinWinRate: num(src.coin_win_rate, prev.coinWinRate || 50),
      coinNetPnl: num(src.coin_net_pnl, prev.coinNetPnl || 0),
      hasOpenPos: openByCoin.has(coin) || Boolean(src.has_active_position),
      openSide: openByCoin.get(coin) || (src.active_side
        ? (String(src.active_side).toUpperCase().includes('SELL') ? 'SHORT' : 'LONG')
        : null)
    };
  });

  return list;
}

function normalizeHealth(raw) {
  if (!raw) return state.health;
  const d = raw.health ?? raw.data ?? raw;
  const sysObj = (d.system && typeof d.system === 'object') ? d.system : {};
  const pick = (...keys) => {
    for (const k of keys) {
      if (d[k] !== undefined && d[k] !== null) return d[k];
      if (sysObj[k] !== undefined && sysObj[k] !== null) return sysObj[k];
    }
    return undefined;
  };

  const engineAlive = Boolean(d.engine_alive ?? d.services?.engine?.alive ?? true);
  const guardianAlive = Boolean(d.guardian_alive ?? d.services?.guardian?.alive ?? true);
  const cpuPct = clamp(num(pick('cpu_percent', 'cpu_pct', 'cpu'), state.health.cpuPct), 0, 100);
  const memPct = clamp(num(pick('memory_percent', 'mem_pct', 'memory_pct'), state.health.memPct), 0, 100);
  const batObj = (sysObj.battery && typeof sysObj.battery === 'object') ? sysObj.battery : {};
  const batteryPct = clamp(num(pick('battery_percent', 'battery_pct') ?? batObj.percent, 100), 0, 100);
  const powerPlugged = Boolean(pick('power_plugged') ?? batObj.power_plugged ?? true);

  let uptimeText = 'ONLINE';
  const upSec = num(d.uptime_sec ?? d.uptime_seconds ?? d.uptime, 0);
  if (upSec > 0) {
    const h = Math.floor(upSec / 3600);
    const m = Math.floor((upSec % 3600) / 60);
    uptimeText = h > 0 ? `UP ${h}h ${m}m` : `UP ${m}m`;
  }

  return {
    engineAlive,
    guardianAlive,
    apiAlive: true,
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

// ── Network Layer (WebSocket /ws/live + 2.5s Fetch Polling Fallback) ───────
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
    txt.textContent = 'LIVE';
  } else if (mode === 'poll') {
    pill.classList.add('poll-live');
    txt.textContent = '2.5s';
  } else if (mode === 'offline') {
    pill.classList.add('offline');
    txt.textContent = 'CACHE';
  } else {
    txt.textContent = 'SYNC';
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

  try {
    const ws = new WebSocket(`${wsBase}/ws/live${pinQuery}`);
    wsInstance = ws;

    ws.onopen = () => {
      state.lastWsMsgAt = Date.now();
      setConnectionStatus('ws');
    };

    ws.onmessage = (evt) => {
      try {
        const payload = JSON.parse(evt.data);
        if (payload.type === 'pong') return;
        state.lastWsMsgAt = Date.now();
        setConnectionStatus('ws');

        if (payload.positions !== undefined) state.positions = normalizePositions(payload.positions);
        if (payload.overview !== undefined) state.overview = normalizeOverview(payload.overview);
        if (payload.radar !== undefined) state.radar = normalizeRadar(payload.radar);
        if (payload.health !== undefined) state.health = normalizeHealth(payload.health);
        if (payload.config !== undefined && !state.configDirty) {
          state.config = normalizeConfig(payload.config);
        }
        persistSnapshot();
        renderAll();
      } catch { /* ignore frame error */ }
    };

    ws.onclose = () => {
      wsInstance = null;
      if (state.connMode === 'ws') setConnectionStatus('poll');
      wsReconnectTimer = setTimeout(connectWebSocket, 4500);
    };
  } catch {
    wsReconnectTimer = setTimeout(connectWebSocket, 5000);
  }
}

async function pollCoreEndpoints(force = false) {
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
    if (pingEl) pingEl.textContent = `${latencyMs}ms • CONNECTED`;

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
  } catch { /* keep cached */ }

  if (syncConfig && !state.configDirty) {
    try {
      const cfgRes = await apiFetch('/api/v1/config');
      state.config = normalizeConfig(cfgRes);
      syncConfigSlidersFromState();
      renderHeaderAndHealth();
    } catch { /* keep cached */ }
  }
}

function startRealtimeEngine() {
  if (pollIntervalId) clearInterval(pollIntervalId);
  if (healthIntervalId) clearInterval(healthIntervalId);
  pollCoreEndpoints(true);
  pollHealthAndConfig(true);
  connectWebSocket();
  pollIntervalId = setInterval(() => pollCoreEndpoints(false), 2500);
  healthIntervalId = setInterval(() => pollHealthAndConfig(false), 8000);
}

// ── UI Rendering Engine ────────────────────────────────────────────────────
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
  }, 2900);
}

function applyUxModeClass() {
  document.body.classList.toggle('lite-mode', state.uxMode === 'lite');
  document.querySelectorAll('#btnUxModeToggle .ux-mode-opt').forEach((el) => {
    el.classList.toggle('active', el.dataset.ux === state.uxMode);
  });
}

function renderAll() {
  applyUxModeClass();
  renderHeaderAndHealth();
  renderTickerRibbon();
  renderPulseScreen();
  renderPositionsScreen();
  renderRadarScreen();
  renderLedgerScreen();
  renderTerminalStream();
  renderLaunchLockStatus();
}

function renderHeaderAndHealth() {
  const isLive = Boolean(state.overview.liveMode || state.config.live_mode);
  const modePill = document.getElementById('modePill');
  if (modePill) {
    modePill.className = `mode-pill ${isLive ? 'live' : 'sim'}`;
    modePill.textContent = isLive ? 'LIVE' : 'SIM';
  }

  const loopSub = document.getElementById('headerLoopSub');
  if (loopSub) {
    loopSub.textContent = state.latestLoop > 0
      ? `V18.7 // LOOP #${state.latestLoop}`
      : 'PRIME V18 // QUANT';
  }

  const navBadge = document.getElementById('navPosBadge');
  if (navBadge) {
    const count = state.positions.length;
    navBadge.textContent = String(count);
    navBadge.classList.toggle('hidden', count === 0);
  }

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

function renderTickerRibbon() {
  const ribbon = document.getElementById('liveTickerRibbon');
  if (!ribbon) return;

  // Prioritize BTC, ETH, SOL, then top volume-spike coins
  const pinned = ['BTC', 'ETH', 'SOL'];
  const pinnedItems = pinned.map((c) => state.radar.find((r) => r.coin === c)).filter(Boolean);
  const hotRest = state.radar
    .filter((r) => !pinned.includes(r.coin))
    .sort((a, b) => b.volSpike - a.volSpike)
    .slice(0, 6);

  const combined = [...pinnedItems, ...hotRest];
  ribbon.innerHTML = combined
    .map((item) => {
      const isHot = item.volSpike >= item.volThreshold;
      return `
        <div class="ticker-chip ${isHot ? 'hot' : ''}" data-action="inspect-coin" data-coin="${escapeHtml(item.coin)}">
          <span class="ticker-sym">${escapeHtml(item.coin)}</span>
          <span class="ticker-price">${item.price > 0 ? `$${fmtPrice(item.price)}` : '--'}</span>
          <span class="ticker-mult ${isHot ? 'hot' : 'calm'}">${item.volSpike.toFixed(1)}x</span>
        </div>
      `;
    })
    .join('');
}

function formatMaskedOrValue(usdAmount, decimals = 2, signed = false) {
  if (state.maskBalances) return '••••••';
  if (state.currencyUnit === 'BTC' && state.btcPrice > 0) {
    const btc = usdAmount / state.btcPrice;
    const prefix = signed ? (btc >= 0 ? '+' : '-') : (btc < 0 ? '-' : '');
    return `${prefix}₿${Math.abs(btc).toFixed(5)}`;
  }
  return fmtUsd(usdAmount, decimals, signed);
}

function renderPulseScreen() {
  const ov = state.overview;

  const unitBtn = document.getElementById('btnCurrencyUnit');
  if (unitBtn) unitBtn.textContent = `${state.currencyUnit} ▾`;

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

    if (state.maskBalances) {
      eqEl.innerHTML = `$••••<span class="cents">.••</span>`;
    } else if (state.currencyUnit === 'BTC' && state.btcPrice > 0) {
      const btcVal = (ov.totalEquity / state.btcPrice).toFixed(5);
      eqEl.innerHTML = `₿${btcVal.slice(0, 4)}<span class="cents">${btcVal.slice(4)}</span>`;
    } else {
      const parts = Math.abs(ov.totalEquity).toFixed(2).split('.');
      const sign = ov.totalEquity < 0 ? '-' : '';
      eqEl.innerHTML = `${sign}$${Number(parts[0]).toLocaleString('en-US')}<span class="cents">.${parts[1]}</span>`;
    }
  }

  const roiBadge = document.getElementById('heroRoiBadge');
  if (roiBadge) {
    const pos = ov.roiPct >= 0;
    roiBadge.className = `roi-badge ${pos ? 'pos' : 'neg'}`;
    roiBadge.textContent = state.maskBalances ? '•••%' : `${pos ? '+' : ''}${ov.roiPct.toFixed(2)}%`;
  }

  const coachText = document.getElementById('liteCoachText');
  if (coachText) {
    const modeWord = ov.liveMode ? 'Live Trading Armed' : 'Simulation Shield Active';
    const pnlPhrase = ov.realizedPnl >= 0
      ? `up <strong>${formatMaskedOrValue(ov.realizedPnl, 2, true)}</strong>`
      : `at <strong>${formatMaskedOrValue(ov.realizedPnl, 2, true)}</strong>`;
    const posPhrase = state.positions.length > 0
      ? `managing <strong>${state.positions.length} active trade</strong>`
      : 'patiently scanning 13 markets for high-volume breakouts';
    coachText.innerHTML = `<strong>${modeWord}:</strong> Your portfolio is ${pnlPhrase} and ${posPhrase}.`;
  }

  const walletEl = document.getElementById('heroWalletVal');
  if (walletEl) walletEl.textContent = formatMaskedOrValue(ov.capital, 2);

  const upnlEl = document.getElementById('heroUpnlVal');
  if (upnlEl) {
    upnlEl.textContent = formatMaskedOrValue(ov.unrealizedPnl, 2, true);
    upnlEl.className = `sub-stat-val ${ov.unrealizedPnl >= 0 ? 'text-pos' : 'text-neg'}`;
  }

  const realEl = document.getElementById('heroRealizedVal');
  if (realEl) {
    realEl.textContent = formatMaskedOrValue(ov.realizedPnl, 2, true);
    realEl.className = `sub-stat-val ${ov.realizedPnl >= 0 ? 'text-pos' : 'text-neg'}`;
  }

  // Bento KPIs
  const wrEl = document.getElementById('kpiWinRate');
  if (wrEl) wrEl.textContent = `${ov.winRate.toFixed(1)}%`;

  const wlEl = document.getElementById('kpiWinLossCount');
  if (wlEl) wlEl.textContent = `${ov.wins}W / ${ov.losses}L`;

  const recWrEl = document.getElementById('kpiRecentWr');
  if (recWrEl) {
    recWrEl.textContent = `L50: ${ov.recent50WinRate.toFixed(0)}%`;
    recWrEl.className = ov.recent50WinRate >= 50 ? 'text-pos' : 'text-gold';
  }

  const wrBar = document.getElementById('kpiWinBar');
  if (wrBar) wrBar.style.width = `${clamp(ov.winRate, 5, 95)}%`;

  const pfEl = document.getElementById('kpiProfitFactor');
  if (pfEl) {
    pfEl.textContent = `${ov.profitFactor.toFixed(2)}x`;
    pfEl.className = `bento-value ${ov.profitFactor >= 1.0 ? 'text-pos' : 'text-gold'}`;
  }
  const pfBar = document.getElementById('kpiPfBar');
  if (pfBar) pfBar.style.width = `${clamp((ov.profitFactor / 1.8) * 100, 15, 98)}%`;

  const totTEl = document.getElementById('kpiTradesTotal');
  if (totTEl) totTEl.textContent = `${ov.wins + ov.losses} Trades`;

  const feesEl = document.getElementById('kpiTotalFees');
  if (feesEl) feesEl.textContent = state.maskBalances ? '••••' : `${fmtUsd(ov.totalFees, 2)} Paid`;

  const slotsEl = document.getElementById('kpiSlots');
  const maxSlots = state.config.max_open_positions || 3;
  if (slotsEl) slotsEl.textContent = `${state.positions.length} / ${maxSlots}`;

  const levEl = document.getElementById('kpiLeverage');
  if (levEl) levEl.textContent = `${state.config.leverage || 5}x Perp`;

  const ddEl = document.getElementById('kpiDdCap');
  if (ddEl) {
    ddEl.textContent = `DD ${ov.dailyDrawdownPct.toFixed(1)}%/${num(state.config.max_daily_loss_pct, 5).toFixed(0)}%`;
  }

  // Gross -> Fee -> Net Waterfall
  const peakTag = document.getElementById('peakEquityTag');
  if (peakTag) peakTag.textContent = `PEAK ${state.maskBalances ? '••••' : fmtUsd(ov.sessionPeakEquity, 2)}`;
  const wfG = document.getElementById('wfGrossVal');
  const wfF = document.getElementById('wfFeesVal');
  const wfN = document.getElementById('wfNetVal');
  if (wfG) wfG.textContent = formatMaskedOrValue(ov.grossBeforeFees, 2, true);
  if (wfF) wfF.textContent = state.maskBalances ? '••••' : `-${fmtUsd(ov.totalFees, 2)}`;
  if (wfN) {
    wfN.textContent = formatMaskedOrValue(ov.realizedPnl, 2, true);
    wfN.className = `sub-stat-val ${ov.realizedPnl >= 0 ? 'text-pos' : 'text-neg'}`;
  }

  // Free-Roll Spotlight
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
            <div class="mono" style="font-size:11.5px;font-weight:700">
              ⚡ ${escapeHtml(lead.coin)} ${escapeHtml(lead.sideLabel)} • <span class="text-pos">${tierTag}</span>
            </div>
            <div class="mono" style="font-size:10px;color:var(--text-secondary);margin-top:2px">
              Entry ${fmtPrice(lead.entryPrice)} → Mark ${fmtPrice(lead.currentPrice)}
            </div>
          </div>
          <div style="text-align:right">
            <div class="mono ${lead.unrealizedPnl >= 0 ? 'text-pos' : 'text-neg'}" style="font-size:13px;font-weight:800">
              ${formatMaskedOrValue(lead.unrealizedPnl, 3, true)}
            </div>
            <div class="mono text-gold" style="font-size:9.5px">Manage →</div>
          </div>
        </div>
      `;
    } else {
      const topCoin = [...state.radar].sort((a, b) => (b.volSpike / b.volThreshold) - (a.volSpike / a.volThreshold))[0];
      const topHint = topCoin
        ? `Closest signal: <strong class="text-gold">${escapeHtml(topCoin.coin)}</strong> (${topCoin.volSpike.toFixed(2)}x / ${topCoin.volThreshold.toFixed(2)}x)`
        : 'Scanning 13 markets for 2.15x+ OrderFlow breakout';
      spotEl.innerHTML = `
        <div class="active-runner-spotlight" data-goto-tab="radar" style="background:rgba(240,185,11,0.06);border-color:rgba(240,185,11,0.24)">
          <div style="font-size:11.5px;color:var(--text-secondary)">
            📡 ${topHint}
          </div>
          <span class="mono text-gold" style="font-size:10px;font-weight:700;white-space:nowrap">Markets →</span>
        </div>
      `;
    }
  }

  if (state.activeTab === 'pulse') drawPortfolioChart();
}

// ── Dual-Mode Retina Canvas Chart (Smooth Spline Equity + PnL Waterfall Bars)
function getVisibleChartSeries() {
  if (state.chartType === 'bars') {
    const chrono = [...state.overview.trades].reverse();
    const limit = state.chartRange === 'all' ? chrono.length : (Number(state.chartRange) || 50);
    return chrono.slice(-limit);
  }
  const full = state.overview.equityCurve || [];
  if (state.chartRange === 'all') return full;
  const limit = Number(state.chartRange) || 50;
  return full.slice(-limit);
}

function drawPortfolioChart() {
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

  if (state.chartType === 'bars') {
    drawPnlBarsMode(ctx, w, h);
  } else {
    drawSplineCurveMode(ctx, w, h);
  }
  ctx.restore();
}

function drawSplineCurveMode(ctx, w, h) {
  const pts = getVisibleChartSeries();
  if (pts.length < 2) return;

  const padL = 12;
  const padR = 14;
  const padT = 18;
  const padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const vals = pts.map((p) => p.equity);
  const baseCap = state.overview.initialCapital || 100;
  let minV = Math.min(...vals);
  let maxV = Math.max(...vals);
  if (state.chartRange === 'all') {
    minV = Math.min(minV, baseCap);
    maxV = Math.max(maxV, baseCap);
  }
  const span = Math.max(maxV - minV, 0.35);
  minV -= span * 0.14;
  maxV += span * 0.16;

  const xAt = (i) => padL + (i / (pts.length - 1)) * plotW;
  const yAt = (v) => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

  // Subtle horizontal grid
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {
    const gy = padT + (g / 3) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(w - padR, gy);
    ctx.stroke();
  }

  // $100.00 Baseline dashed line if in range
  const baseY = yAt(baseCap);
  if (baseY >= padT && baseY <= h - padB) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(240, 185, 11, 0.28)';
    ctx.beginPath();
    ctx.moveTo(padL, baseY);
    ctx.lineTo(w - padR, baseY);
    ctx.stroke();
    ctx.restore();
  }

  // Smooth midpoint quadratic spline helper
  const buildSmoothPath = () => {
    ctx.beginPath();
    ctx.moveTo(xAt(0), yAt(pts[0].equity));
    for (let i = 0; i < pts.length - 1; i++) {
      const xc = (xAt(i) + xAt(i + 1)) / 2;
      const yc = (yAt(pts[i].equity) + yAt(pts[i + 1].equity)) / 2;
      ctx.quadraticCurveTo(xAt(i), yAt(pts[i].equity), xc, yc);
    }
    const last = pts.length - 1;
    ctx.lineTo(xAt(last), yAt(pts[last].equity));
  };

  // Gradient area fill
  const isUpWindow = vals[vals.length - 1] >= vals[0];
  const areaGrad = ctx.createLinearGradient(0, padT, 0, h - padB);
  if (isUpWindow) {
    areaGrad.addColorStop(0, 'rgba(14, 203, 129, 0.28)');
    areaGrad.addColorStop(0.65, 'rgba(240, 185, 11, 0.06)');
    areaGrad.addColorStop(1, 'rgba(14, 203, 129, 0)');
  } else {
    areaGrad.addColorStop(0, 'rgba(240, 185, 11, 0.24)');
    areaGrad.addColorStop(0.65, 'rgba(0, 229, 255, 0.06)');
    areaGrad.addColorStop(1, 'rgba(0, 229, 255, 0)');
  }

  buildSmoothPath();
  ctx.lineTo(xAt(pts.length - 1), h - padB);
  ctx.lineTo(xAt(0), h - padB);
  ctx.closePath();
  ctx.fillStyle = areaGrad;
  ctx.fill();

  // Luminous Gold -> Jade stroke
  const strokeGrad = ctx.createLinearGradient(padL, 0, w - padR, 0);
  strokeGrad.addColorStop(0, '#F0B90B');
  strokeGrad.addColorStop(0.55, '#2EE59D');
  strokeGrad.addColorStop(1, '#0ECB81');

  buildSmoothPath();
  ctx.strokeStyle = strokeGrad;
  ctx.lineWidth = 2.4;
  ctx.lineCap = 'round';
  ctx.shadowColor = 'rgba(14, 203, 129, 0.35)';
  ctx.shadowBlur = 8;
  ctx.stroke();
  ctx.shadowBlur = 0;

  // Active scrub crosshair or live end beacon
  const activeIdx = state.scrubIndex !== null
    ? clamp(state.scrubIndex, 0, pts.length - 1)
    : pts.length - 1;
  const activePt = pts[activeIdx];
  const ax = xAt(activeIdx);
  const ay = yAt(activePt.equity);

  if (state.scrubIndex !== null) {
    ctx.strokeStyle = 'rgba(240, 185, 11, 0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ax, padT - 4);
    ctx.lineTo(ax, h - padB);
    ctx.stroke();
  }

  ctx.beginPath();
  ctx.arc(ax, ay, 6.5, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(46, 229, 157, 0.25)';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(ax, ay, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = '#2EE59D';
  ctx.fill();

  const peakVal = Math.max(...vals);
  const lowVal = Math.min(...vals);
  ctx.fillStyle = 'rgba(154, 165, 184, 0.72)';
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  if (!state.maskBalances) {
    ctx.fillText(`High $${peakVal.toFixed(2)}`, padL + 2, padT - 4);
    ctx.fillText(`Low $${lowVal.toFixed(2)}`, padL + 2, h - 5);
  }

  const scrubLabel = document.getElementById('scrubLabel');
  const scrubDelta = document.getElementById('scrubDelta');
  if (scrubLabel && scrubDelta) {
    if (state.scrubIndex !== null) {
      const diff = activePt.equity - baseCap;
      scrubLabel.textContent = `${activePt.label} • ${formatMaskedOrValue(activePt.equity, 2)}`;
      scrubDelta.textContent = state.maskBalances ? '•••' : `${fmtUsd(diff, 2, true)} (${((diff / baseCap) * 100).toFixed(2)}%)`;
      scrubDelta.className = diff >= 0 ? 'text-pos' : 'text-neg';
    } else {
      scrubLabel.textContent = `${pts.length} snapshots • Peak ${formatMaskedOrValue(peakVal, 2)}`;
      scrubDelta.textContent = `Start ${formatMaskedOrValue(baseCap, 2)}`;
      scrubDelta.className = 'text-gold';
    }
  }
}

function drawPnlBarsMode(ctx, w, h) {
  const trades = getVisibleChartSeries();
  if (!trades.length) return;

  const padL = 10;
  const padR = 10;
  const padT = 18;
  const padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const zeroY = padT + plotH * 0.52;

  const maxAbs = Math.max(...trades.map((t) => Math.abs(t.netPnl)), 0.05);

  // Zero reference line
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(w - padR, zeroY);
  ctx.stroke();

  const step = plotW / trades.length;
  const barW = clamp(step * 0.68, 2, 14);
  const activeIdx = state.scrubIndex !== null ? clamp(state.scrubIndex, 0, trades.length - 1) : null;

  trades.forEach((t, i) => {
    const cx = padL + i * step + step / 2;
    const normH = (Math.abs(t.netPnl) / maxAbs) * (plotH * 0.44);
    const bh = Math.max(normH, 2);
    const isWin = t.netPnl >= 0;
    const y = isWin ? zeroY - bh : zeroY;

    ctx.fillStyle = isWin
      ? (activeIdx === i ? '#2EE59D' : 'rgba(14, 203, 129, 0.85)')
      : (activeIdx === i ? '#FF647C' : 'rgba(246, 70, 93, 0.85)');

    ctx.beginPath();
    ctx.roundRect(cx - barW / 2, y, barW, bh, 2);
    ctx.fill();
  });

  const scrubLabel = document.getElementById('scrubLabel');
  const scrubDelta = document.getElementById('scrubDelta');
  if (scrubLabel && scrubDelta) {
    if (activeIdx !== null) {
      const tr = trades[activeIdx];
      scrubLabel.textContent = `${tr.coin} ${tr.side} • ${tr.bankBadge || tr.result}`;
      scrubDelta.textContent = formatMaskedOrValue(tr.netPnl, 4, true);
      scrubDelta.className = tr.netPnl >= 0 ? 'text-pos' : 'text-neg';
    } else {
      const winsInView = trades.filter((t) => t.netPnl >= 0).length;
      const netInView = trades.reduce((s, t) => s + t.netPnl, 0);
      scrubLabel.textContent = `Last ${trades.length} trades • ${winsInView}W / ${trades.length - winsInView}L`;
      scrubDelta.textContent = formatMaskedOrValue(netInView, 2, true);
      scrubDelta.className = netInView >= 0 ? 'text-pos' : 'text-neg';
    }
  }
}

function bindChartInteractions() {
  const canvas = document.getElementById('equityCanvas');
  if (!canvas) return;

  const updateScrub = (clientX) => {
    const series = getVisibleChartSeries();
    if (series.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    const relX = clamp((clientX - rect.left - 12) / Math.max(rect.width - 24, 1), 0, 1);
    state.scrubIndex = Math.round(relX * (series.length - 1));
    drawPortfolioChart();
  };

  canvas.addEventListener('pointerdown', (e) => updateScrub(e.clientX));
  canvas.addEventListener('pointermove', (e) => {
    if (e.buttons > 0 || e.pointerType === 'touch') updateScrub(e.clientX);
  });
  const clearScrub = () => {
    state.scrubIndex = null;
    drawPortfolioChart();
  };
  canvas.addEventListener('pointerup', clearScrub);
  canvas.addEventListener('pointercancel', clearScrub);
  canvas.addEventListener('pointerleave', clearScrub);

  window.addEventListener('resize', () => {
    if (state.activeTab === 'pulse') drawPortfolioChart();
  });
}

// ── Tab 2: Futures Positions Deck + Interactive Sample Preview ─────────────
function buildSampleDemoPosition() {
  const linkPrice = state.radar.find((r) => r.coin === 'LINK')?.price || 7.012;
  const entry = Number((linkPrice * 1.0062).toFixed(4));
  return {
    symbol: 'LINK/USDT:USDT',
    coin: 'LINK',
    tier: 'MAJOR',
    side: 'SELL',
    sideLabel: 'SHORT',
    entryPrice: entry,
    currentPrice: linkPrice,
    qty: 2.9,
    origQty: 5.8,
    notional: 20.4,
    margin: 4.08,
    leverage: 5,
    tp: Number((entry * 0.75).toFixed(4)),
    sl: Number((entry * 1.0042).toFixed(4)),
    progressToTpPct: 38,
    unrealizedPnl: 0.126,
    roePct: 3.09,
    isMaker: true,
    tier1Banked: true,
    tier2Banked: false,
    trailingActive: false,
    breakevenLocked: true,
    bankedPnl: 0.0897,
    openedAt: Date.now() - 28 * 60 * 1000,
    isDemo: true
  };
}

function renderPositionCardHtml(pos) {
  const isWin = pos.unrealizedPnl >= 0;
  const feeBadgeClass = pos.isMaker ? 'maker' : 'taker';
  const feeBadgeText = pos.isMaker ? 'MAKER 0.02%' : 'TAKER 0.04%';
  const sideBadgeClass = pos.side === 'BUY' ? 'long' : 'short';
  const dur = fmtDurationSince(pos.openedAt);

  return `
    <article class="position-card ${isWin ? '' : 'is-loss'}">
      ${
        pos.isDemo
          ? `<div style="margin-bottom:9px;padding:5px 9px;border-radius:8px;background:var(--gold-soft);border:1px solid var(--gold-border);display:flex;justify-content:space-between;align-items:center">
               <span class="mono text-gold" style="font-size:9.5px;font-weight:700">★ INTERACTIVE SAMPLE PREVIEW (NO REAL RISK)</span>
               <button type="button" class="preset-chip" id="btnHideDemoPos" style="padding:2px 7px">Hide</button>
             </div>`
          : ''
      }
      <div class="pos-top-row">
        <div class="coin-title-group">
          <div class="coin-avatar ${pos.tier === 'ALPHA' ? 'alpha' : ''}">${escapeHtml(pos.coin.slice(0, 4))}</div>
          <div>
            <div class="pos-symbol">
              <span>${escapeHtml(pos.coin)}USDT</span>
              <span class="mono" style="font-size:10.5px;color:var(--text-muted)">Perp</span>
            </div>
            <div class="pos-badges-sub">
              <span class="tag-pill ${sideBadgeClass}">${pos.sideLabel} ${pos.leverage}x</span>
              <span class="tag-pill ${feeBadgeClass}">${feeBadgeText}</span>
              <span class="tag-pill taker">${dur}</span>
            </div>
          </div>
        </div>

        <div class="pos-pnl-block">
          <div class="pos-upnl ${isWin ? 'text-pos' : 'text-neg'}">${formatMaskedOrValue(pos.unrealizedPnl, 3, true)}</div>
          <div class="pos-roe ${pos.roePct >= 0 ? 'text-pos' : 'text-neg'}">
            ${pos.roePct >= 0 ? '+' : ''}${pos.roePct.toFixed(2)}% ROE
          </div>
        </div>
      </div>

      <!-- Live SL -> Mark -> TP Range Track -->
      <div class="sl-tp-progress-wrap">
        <div class="sl-tp-labels">
          <span class="text-neg">SL ${fmtPrice(pos.sl)}</span>
          <span class="text-secondary">Margin $${pos.margin.toFixed(2)} • Size $${pos.notional.toFixed(1)}</span>
          <span class="text-pos">TP ${fmtPrice(pos.tp)}</span>
        </div>
        <div class="sl-tp-bar">
          <div class="sl-tp-pin" style="left:${pos.progressToTpPct.toFixed(1)}%"></div>
        </div>
      </div>

      <!-- 50 / 25 / 25 Free-Roll Milestone Pills -->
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
          <span>${pos.tier1Banked ? 'FREE-ROLL' : '+25% WAVE'}</span>
        </div>
      </div>

      ${
        pos.bankedPnl > 0 || pos.breakevenLocked
          ? `<div class="mono" style="font-size:10px;color:var(--jade-bright);margin-bottom:10px;display:flex;justify-content:space-between">
               <span>🛡 Risk-Free Structural Runner</span>
               <span>Cash Banked: +$${pos.bankedPnl.toFixed(4)}</span>
             </div>`
          : ''
      }

      <div class="pos-price-grid">
        <div>
          <div class="p-cell-lbl">Entry Price</div>
          <div class="p-cell-val">${fmtPrice(pos.entryPrice)}</div>
        </div>
        <div>
          <div class="p-cell-lbl">Mark Price</div>
          <div class="p-cell-val text-gold">${fmtPrice(pos.currentPrice)}</div>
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

      ${
        pos.isDemo
          ? `<button type="button" class="btn-glass" style="width:100%" data-action="inspect-coin" data-coin="${escapeHtml(pos.coin)}">
               OPEN ${escapeHtml(pos.coin)} LIVE ORDER TICKET →
             </button>`
          : `<div class="pos-actions-row">
               <button type="button" class="btn-glass" data-action="edit-tpsl" data-symbol="${escapeHtml(pos.symbol)}">
                 ⚙ TP / SL
               </button>
               <button type="button" class="btn-danger" data-action="close-pos" data-symbol="${escapeHtml(pos.symbol)}">
                 ✕ Close Position
               </button>
             </div>`
      }
    </article>
  `;
}

function renderPositionsScreen() {
  const container = document.getElementById('positionsContainer');
  const subEl = document.getElementById('positionsSubSummary');
  const btnCloseAll = document.getElementById('btnEmergencyCloseAll');
  if (!container) return;

  const count = state.positions.length;
  const maxSlots = state.config.max_open_positions || 3;
  const aggUpnl = state.positions.reduce((s, p) => s + p.unrealizedPnl, 0);

  if (subEl) {
    subEl.textContent = `${count}/${maxSlots} Active • Open uPnL ${formatMaskedOrValue(aggUpnl, 3, true)}`;
  }
  if (btnCloseAll) btnCloseAll.disabled = count === 0;

  if (count === 0) {
    const topWatch = [...state.radar]
      .filter((c) => !c.quarantined)
      .sort((a, b) => (b.volSpike / b.volThreshold) - (a.volSpike / a.volThreshold))
      .slice(0, 3);

    container.innerHTML = `
      ${state.previewDemoPos ? renderPositionCardHtml(buildSampleDemoPosition()) : ''}
      <div class="glass-card empty-state">
        <div class="empty-orb">
          <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2.2">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
          </svg>
        </div>
        <div style="font-family:var(--font-display);font-size:17px;font-weight:700;margin-bottom:4px">
          100% Cash Protected • No Open Risk
        </div>
        <div style="font-size:12px;color:var(--text-secondary);margin-bottom:14px">
          V18 only deploys capital when OrderFlow Volume Spike &amp; CVD velocity align simultaneously.
        </div>

        <div style="text-align:left;margin-bottom:14px">
          <div class="eyebrow" style="margin-bottom:7px;font-size:10px">CLOSEST BREAKOUT CANDIDATES RIGHT NOW</div>
          ${topWatch
            .map(
              (c) => `
              <div style="display:flex;align-items:center;justify-content:space-between;padding:8px 10px;margin-bottom:6px;border-radius:10px;background:var(--bg-inset);border:1px solid var(--border-subtle);cursor:pointer"
                   data-action="inspect-coin" data-coin="${escapeHtml(c.coin)}">
                <div>
                  <strong style="font-family:var(--font-display)">${escapeHtml(c.coin)}</strong>
                  <span class="mono" style="font-size:10.5px;color:var(--text-secondary);margin-left:6px">$${fmtPrice(c.price)}</span>
                </div>
                <div class="mono" style="font-size:10.5px">
                  <span class="text-gold">${c.volSpike.toFixed(2)}x</span> / ${c.volThreshold.toFixed(2)}x • Box ${Math.round(c.boxPct)}% →
                </div>
              </div>`
            )
            .join('')}
        </div>

        <div class="pos-actions-row">
          <button type="button" class="btn-glass" id="btnToggleDemoPos">
            ${state.previewDemoPos ? 'Hide Card Preview' : '👁 Preview Runner Card'}
          </button>
          <button type="button" class="btn-primary" data-goto-tab="radar">
            Explore Markets →
          </button>
        </div>
      </div>
    `;

    document.getElementById('btnToggleDemoPos')?.addEventListener('click', () => {
      state.previewDemoPos = !state.previewDemoPos;
      renderPositionsScreen();
    });
    document.getElementById('btnHideDemoPos')?.addEventListener('click', () => {
      state.previewDemoPos = false;
      renderPositionsScreen();
    });
    return;
  }

  container.innerHTML = state.positions.map(renderPositionCardHtml).join('');
}

// ── Tab 3: Binance Futures Markets & OrderFlow Radar ───────────────────────
function describeFriendlySignal(c) {
  if (c.quarantined) return { text: 'Chop Shield (Paused)', cls: 'quarantine' };
  if (c.volSpike >= c.volThreshold) return { text: '🔥 Breakout Volume!', cls: 'maker' };
  if (c.boxPct >= 85) return { text: 'Testing 30m High', cls: 'long' };
  if (c.boxPct <= 15) return { text: 'Testing 30m Low', cls: 'short' };
  return { text: 'Quiet Accumulation', cls: 'taker' };
}

function renderRadarScreen() {
  const container = document.getElementById('radarContainer');
  const subEl = document.getElementById('radarSubSummary');
  if (!container) return;

  const hotCount = state.radar.filter((r) => r.volSpike >= r.volThreshold).length;
  if (subEl) {
    subEl.textContent = `13 Perpetual Markets • ${hotCount} Hot Breakout ${hotCount === 1 ? 'Signal' : 'Signals'}`;
  }

  const q = state.radarSearch.trim().toUpperCase();
  let list = state.radar.filter((item) => {
    if (q && !item.coin.includes(q)) return false;
    if (state.radarFilter === 'HOT') return item.volSpike >= item.volThreshold || Math.abs(item.boxPct - 50) >= 35;
    if (state.radarFilter === 'MAJOR') return item.tier === 'MAJOR';
    if (state.radarFilter === 'ALPHA') return item.tier === 'ALPHA';
    return true;
  });

  list = [...list].sort((a, b) => {
    if (state.radarSort === 'BOX') return Math.abs(b.boxPct - 50) - Math.abs(a.boxPct - 50);
    if (state.radarSort === 'PNL') return b.coinNetPnl - a.coinNetPnl;
    return b.volSpike - a.volSpike;
  });

  if (list.length === 0) {
    container.innerHTML = `
      <div class="glass-card empty-state">
        <div style="color:var(--text-secondary)">No markets match current filter. Tap "All (13)" to reset.</div>
      </div>
    `;
    return;
  }

  container.innerHTML = list
    .map((c) => {
      const isHot = c.volSpike >= c.volThreshold;
      const volRatioPct = clamp((c.volSpike / Math.max(c.volThreshold * 1.3, 3.0)) * 100, 6, 100);
      const clampedBox = clamp(c.boxPct, 3, 97);
      const boxZoneColor = c.boxPct >= 85 ? 'text-pos' : (c.boxPct <= 15 ? 'text-neg' : '');
      const friendly = describeFriendlySignal(c);

      return `
        <div class="radar-card ${isHot ? 'hot-spike' : ''}" data-action="inspect-coin" data-coin="${escapeHtml(c.coin)}">
          <div class="radar-top">
            <div class="radar-coin-left">
              <div class="coin-avatar ${c.tier === 'ALPHA' ? 'alpha' : ''}">
                ${escapeHtml(c.coin.slice(0, 4))}
              </div>
              <div>
                <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap">
                  <span class="radar-sym">${escapeHtml(c.coin)}</span>
                  <span class="tag-pill ${c.tier === 'ALPHA' ? 'alpha' : 'major'}">${c.tier}</span>
                  ${c.quarantined ? `<span class="tag-pill quarantine pro-only">CHOP GUARD</span>` : ''}
                  ${
                    c.hasOpenPos
                      ? `<span class="tag-pill ${c.openSide === 'LONG' ? 'long' : 'short'}">${c.openSide}</span>`
                      : ''
                  }
                </div>
                <div class="radar-coin-perf pro-only">
                  ${c.coinTrades > 0 ? `WR ${c.coinWinRate.toFixed(0)}% (${c.coinTrades}T) • ${fmtUsd(c.coinNetPnl, 2, true)}` : 'Perpetual 5x • Maker 0.02%'}
                </div>
                <div class="lite-only" style="margin-top:3px">
                  <span class="tag-pill ${friendly.cls}">${friendly.text}</span>
                </div>
              </div>
            </div>

            <div class="radar-price-col">
              <div class="radar-price">${c.price > 0 ? `$${fmtPrice(c.price)}` : '--'}</div>
              <div class="mono ${isHot ? 'text-gold' : 'text-secondary'}" style="font-size:10px">
                Vol ${c.volSpike.toFixed(2)}x
              </div>
            </div>

            <button type="button" class="btn-quick-trade" data-action="inspect-coin" data-coin="${escapeHtml(c.coin)}">
              Trade
            </button>
          </div>

          <div class="radar-meters">
            <div class="meter-box">
              <div class="meter-head">
                <span>VOL SPIKE</span>
                <span class="${isHot ? 'text-gold' : ''}" style="font-weight:700">
                  ${c.volSpike.toFixed(2)}x / ${c.volThreshold.toFixed(2)}x
                </span>
              </div>
              <div class="meter-track">
                <div class="meter-fill-vol ${isHot ? 'hot' : ''}" style="width:${volRatioPct.toFixed(1)}%"></div>
              </div>
            </div>

            <div class="meter-box">
              <div class="meter-head">
                <span>30M RANGE</span>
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

// ── Tab 4: Trade History & Top Coin Leaderboard ────────────────────────────
function formatReasonBadge(reason) {
  const r = String(reason || 'CLOSE').toUpperCase();
  let cls = '';
  if (r.includes('BANK')) cls = 'banked';
  else if (r.includes('TAKE_PROFIT') || r.includes('BREAKEVEN') || r.includes('RUNNER')) cls = 'win';
  else if (r.includes('STOP_LOSS') || r.includes('LOSS')) cls = 'stop';

  const shortLabel = r
    .replace('RUNNER_6H_CLOSE', '6H_RUNNER')
    .replace('BREAKEVEN_LOCK', 'BE_LOCK')
    .replace('FREEROLL_RETEST', 'FREEROLL');
  return `<span class="reason-badge ${cls}">${escapeHtml(shortLabel)}</span>`;
}

function formatStrategyBadge(strategy) {
  const s = String(strategy || '').toUpperCase();
  if (!s || s === 'LEGACY' || s === 'NONE') return '';
  const map = {
    '1H_RS_MOMENTUM': { label: 'S6 MOM', bg: 'rgba(56,189,248,0.16)', border: 'rgba(56,189,248,0.45)', color: '#38bdf8' },
    '1H_LIQ_SWEEP':   { label: 'S7 SWEEP', bg: 'rgba(16,185,129,0.16)', border: 'rgba(16,185,129,0.45)', color: '#34d399' },
    '1H_SQUEEZE_BO':  { label: 'S2 SQZ', bg: 'rgba(245,158,11,0.16)', border: 'rgba(245,158,11,0.45)', color: '#fbbf24' },
    '15M_PULLBACK':   { label: '15M PB', bg: 'rgba(168,85,247,0.15)', border: 'rgba(168,85,247,0.4)', color: '#c084fc' },
    '1H_DONCHIAN_20': { label: '1H DON', bg: 'rgba(148,163,184,0.15)', border: 'rgba(148,163,184,0.35)', color: '#cbd5e1' },
    'MANUAL':         { label: 'MANUAL', bg: 'rgba(251,191,36,0.15)', border: 'rgba(251,191,36,0.35)', color: '#fcd34d' },
  };
  const cfg = map[s] || { label: s.replace(/_/g, ' ').slice(0, 10), bg: 'rgba(148,163,184,0.14)', border: 'rgba(148,163,184,0.3)', color: '#cbd5e1' };
  return `<span class="tag-pill" style="background:${cfg.bg};border:1px solid ${cfg.border};color:${cfg.color};font-size:9px;padding:1px 6px;letter-spacing:0.3px">${escapeHtml(cfg.label)}</span>`;
}

function renderLedgerScreen() {
  const container = document.getElementById('ledgerContainer');
  const boardEl = document.getElementById('coinLeaderboardStrip');
  if (!container) return;

  // Compute Top Performing Coins from available closed trades + radar stats
  if (boardEl) {
    const ranked = [...state.radar]
      .filter((r) => r.coinTrades > 0)
      .sort((a, b) => b.coinNetPnl - a.coinNetPnl)
      .slice(0, 6);
    if (ranked.length > 0) {
      boardEl.innerHTML = ranked
        .map(
          (c, i) => `
          <div class="leader-chip" data-action="inspect-coin" data-coin="${escapeHtml(c.coin)}" style="cursor:pointer">
            <span class="text-gold">#${i + 1} ${escapeHtml(c.coin)}</span>
            <span class="${c.coinNetPnl >= 0 ? 'text-pos' : 'text-neg'}" style="margin-left:5px;font-weight:700">
              ${formatMaskedOrValue(c.coinNetPnl, 2, true)}
            </span>
            <span style="color:var(--text-muted);margin-left:4px">(${c.coinWinRate.toFixed(0)}% WR)</span>
          </div>`
        )
        .join('');
    }
  }

  const filtered = state.overview.trades.filter((t) => {
    if (state.ledgerFilter === 'WIN') return t.result === 'WIN';
    if (state.ledgerFilter === 'LOSS') return t.result === 'LOSS';
    if (state.ledgerFilter === 'BANKED') return String(t.reason).toUpperCase().includes('BANK');
    return true;
  });

  const sumNet = filtered.reduce((s, t) => s + t.netPnl, 0);
  const sumFees = filtered.reduce((s, t) => s + t.fee, 0);

  const netEl = document.getElementById('ledgerSumNet');
  if (netEl) {
    netEl.textContent = formatMaskedOrValue(sumNet, 2, true);
    netEl.className = `sub-stat-val ${sumNet >= 0 ? 'text-pos' : 'text-neg'}`;
  }
  const feeEl = document.getElementById('ledgerSumFees');
  if (feeEl) feeEl.textContent = state.maskBalances ? '••••' : fmtUsd(sumFees, 2);

  const cntEl = document.getElementById('ledgerSumCount');
  if (cntEl) cntEl.textContent = `${filtered.length} Trades`;

  if (filtered.length === 0) {
    container.innerHTML = `
      <div class="glass-card empty-state">
        <div style="color:var(--text-secondary)">No executions match "${state.ledgerFilter}".</div>
      </div>
    `;
    return;
  }

  container.innerHTML = filtered
    .slice(0, 50)
    .map((t) => {
      const isWin = t.netPnl >= 0;
      const sideCls = t.side === 'LONG' ? 'long' : 'short';
      const movePct = t.entry > 0
        ? (((t.exit - t.entry) / t.entry) * (t.side === 'LONG' ? 100 : -100)).toFixed(2)
        : '0.00';

      return `
        <div class="ledger-card">
          <div class="ledger-top">
            <div class="ledger-sym-wrap">
              <strong style="font-family:var(--font-display);font-size:15px">${escapeHtml(t.coin)}</strong>
              <span class="tag-pill ${sideCls}">${t.side}</span>
              ${formatStrategyBadge(t.strategy)}
              ${formatReasonBadge(t.reason)}
            </div>
            <div class="mono ${isWin ? 'text-pos' : 'text-neg'}" style="font-size:14px;font-weight:800">
              ${formatMaskedOrValue(t.netPnl, 4, true)}
            </div>
          </div>

          <div class="ledger-mid">
            <span>${fmtPrice(t.entry)} → ${fmtPrice(t.exit)} <span style="color:var(--text-muted)">(${Number(movePct) >= 0 ? '+' : ''}${movePct}%)</span></span>
            <span style="font-size:10px;color:var(--text-muted)">${escapeHtml(fmtShortTime(t.timestamp))}</span>
          </div>

          <div class="ledger-pnl-breakdown">
            <span>Gross: <strong style="color:var(--text-secondary)">${formatMaskedOrValue(t.rawPnl, 4, true)}</strong></span>
            <span>Fee: <strong class="text-gold">-${state.maskBalances ? '•••' : fmtUsd(Math.abs(t.fee), 4)}</strong></span>
            <span>Net: <strong class="${isWin ? 'text-pos' : 'text-neg'}">${formatMaskedOrValue(t.netPnl, 4, true)}</strong></span>
          </div>
        </div>
      `;
    })
    .join('');
}

// ── Tab 5: Control Center, Terminal Stream & Safety Lock ───────────────────
function renderTerminalStream() {
  const box = document.getElementById('launchTerminalBox');
  const tag = document.getElementById('terminalLoopTag');
  if (tag && state.latestLoop > 0) tag.textContent = `LOOP #${state.latestLoop}`;
  if (!box || !state.recentLogs.length) return;
  box.innerHTML = state.recentLogs
    .slice(-12)
    .map((line) => `<div class="terminal-line">${escapeHtml(line)}</div>`)
    .join('');
}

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
    tagEl.className = `tag-pill ${checkedCount === 5 ? 'long' : 'maker'}`;
  }

  const isLive = Boolean(state.config.live_mode || state.overview.liveMode);
  const titleEl = document.getElementById('liveLockStatusTitle');
  const subEl = document.getElementById('liveLockStatusSub');
  const btnEl = document.getElementById('btnLiveModeGuard');
  if (titleEl && subEl && btnEl) {
    if (isLive) {
      titleEl.textContent = 'LIVE EXECUTION ARMED';
      titleEl.style.color = 'var(--coral-bright)';
      subEl.textContent = 'live_mode: true • Real Binance Futures orders active';
      btnEl.textContent = 'RETURN TO SIM';
    } else {
      titleEl.textContent = 'SIMULATION SHIELD LOCKED';
      titleEl.style.color = 'var(--jade-bright)';
      subEl.textContent = 'live_mode: false • Protected against accidental live orders';
      btnEl.textContent = checkedCount === 5 ? '🛡 UNLOCK GUARD' : '🔒 LOCKED';
    }
  }
}

// ── Bottom Sheet Modals (Explainers, Terminal, Coin Depth Inspector, TP/SL)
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

function openExplainerModal(key) {
  const info = EXPLAINERS[key];
  if (!info) return;
  openModal(`
    <h2 class="sheet-title">${escapeHtml(info.title)}</h2>
    <div style="font-size:13px;color:var(--text-secondary);line-height:1.58;white-space:pre-line;margin:10px 0 18px">${escapeHtml(info.body)}</div>
    <button type="button" class="btn-primary" id="btnCloseExplain" style="width:100%">Got It</button>
  `);
  document.getElementById('btnCloseExplain')?.addEventListener('click', closeModal);
}

function openLiveConsoleModal() {
  const lines = state.recentLogs.length
    ? state.recentLogs.slice(-18).map((l) => `<div class="terminal-line">${escapeHtml(l)}</div>`).join('')
    : '<div class="terminal-line">Waiting for V18 engine log heartbeat...</div>';
  openModal(`
    <h2 class="sheet-title">V18 Live Engine Console</h2>
    <div class="sheet-subtitle">Loop #${state.latestLoop || '--'} • Real-time OrderFlow scanner output</div>
    <div class="terminal-log-box" style="max-height:260px;margin-bottom:14px">${lines}</div>
    <button type="button" class="btn-glass" id="btnCancelModal" style="width:100%">Close Console</button>
  `);
  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
}

async function dispatchTradeCommand(payload, successMsg) {
  try {
    await apiFetch('/api/v1/trade/command', { method: 'POST', body: payload });
    showToast(successMsg, 'ok');
    closeModal();
    setTimeout(() => pollCoreEndpoints(true), 350);
  } catch (err) {
    showToast(`Command rejected: ${err.message}`, 'err');
  }
}

// Binance-Style Rich Coin Inspector + Order Ticket Sheet
function openCoinInspectorModal(coinName) {
  const coin = coinName || 'BTC';
  const item = state.radar.find((r) => r.coin === coin) || state.radar[0];
  let selectedSide = item.boxPct <= 30 ? 'SELL' : 'BUY';
  let tpPctChoice = 0.0085;
  const slPctChoice = 0.0042;
  const refPrice = item.price > 0 ? item.price : 1.0;

  const riskPct = item.tier === 'ALPHA'
    ? num(state.config.risk_per_trade_pct, 4.5)
    : num(state.config.major_tier_risk_pct, 8.0);
  const lev = num(state.config.leverage, 5);
  const estMargin = (state.overview.capital * (riskPct / 100));
  const estNotional = estMargin * lev;

  const calcTpSl = (side, entry, tpPct) => {
    const sgn = side === 'BUY' ? 1 : -1;
    return {
      tp: Number((entry * (1 + sgn * tpPct)).toPrecision(6)),
      sl: Number((entry * (1 - sgn * slPctChoice)).toPrecision(6))
    };
  };
  const init = calcTpSl(selectedSide, refPrice, tpPctChoice);
  const friendly = describeFriendlySignal(item);

  openModal(`
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px">
      <div style="display:flex;align-items:center;gap:9px">
        <div class="coin-avatar ${item.tier === 'ALPHA' ? 'alpha' : ''}">${escapeHtml(item.coin.slice(0, 4))}</div>
        <div>
          <h2 class="sheet-title" style="margin:0">${escapeHtml(item.coin)}USDT <span style="font-size:12px;color:var(--text-muted)">Perp ${lev}x</span></h2>
          <div class="mono" style="font-size:10.5px;color:var(--text-secondary)">
            Mark <strong class="text-gold">$${fmtPrice(refPrice)}</strong> • <span class="text-pos">Maker 0.02%</span>
          </div>
        </div>
      </div>
      <span class="tag-pill ${friendly.cls}">${friendly.text}</span>
    </div>

    <!-- Collapsible Live 15m TradingView Candlestick Chart -->
    <div id="coinChartWrap" style="margin:8px 0 10px;border:1px solid rgba(255,255,255,0.08);border-radius:14px;background:#080C12;overflow:hidden">
      <div style="display:flex;align-items:center;justify-content:space-between;padding:7px 10px;border-bottom:1px solid rgba(255,255,255,0.06)">
        <div class="mono" style="font-size:10.5px;color:var(--text-secondary);display:flex;align-items:center;gap:8px">
          <strong style="color:var(--text-primary)">15m Candles</strong>
          <span style="color:#F0B90B">● EMA21</span>
          <span style="color:#38BDF8">● EMA50</span>
        </div>
        <button type="button" id="btnToggleCoinChart" class="preset-chip" style="padding:2px 8px;font-size:10px;margin:0">Hide Chart</button>
      </div>
      <div id="coinCandleBox" style="width:100%;height:190px;position:relative">
        <div id="coinChartStatus" class="mono" style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:11px;color:var(--text-muted)">Loading live 15m candles...</div>
      </div>
    </div>

    <!-- Coin Analytics & OrderFlow Depth Strip -->
    <div class="pos-price-grid" style="grid-template-columns:repeat(3,1fr);margin:10px 0">
      <div>
        <div class="p-cell-lbl">Vol Spike</div>
        <div class="p-cell-val ${item.volSpike >= item.volThreshold ? 'text-gold' : ''}">${item.volSpike.toFixed(2)}x / ${item.volThreshold.toFixed(2)}x</div>
      </div>
      <div>
        <div class="p-cell-lbl">30m Range Pos</div>
        <div class="p-cell-val">${Math.round(item.boxPct)}%</div>
      </div>
      <div>
        <div class="p-cell-lbl">Hist. Coin WR</div>
        <div class="p-cell-val ${item.coinNetPnl >= 0 ? 'text-pos' : ''}">${item.coinTrades > 0 ? `${item.coinWinRate.toFixed(0)}% (${item.coinTrades}T)` : 'Ready'}</div>
      </div>
    </div>

    <div class="sheet-subtitle" style="margin-bottom:10px;color:var(--gold-bright)">
      ⚠ Manual trade: market entry (Taker fee), exits ONLY at the TP/SL below, no auto-banking or timeout. Tagged MANUAL and excluded from Phase 8 stats.
    </div>

    <div class="side-selector" id="manualSideSelector">
      <button type="button" class="side-opt ${selectedSide === 'BUY' ? 'active-long' : ''}" data-side="BUY">
        Buy / Long
      </button>
      <button type="button" class="side-opt ${selectedSide === 'SELL' ? 'active-short' : ''}" data-side="SELL">
        Sell / Short
      </button>
    </div>

    <div class="form-group">
      <label class="form-label" for="manualPrice">
        <span>Limit / Reference Entry (USDT)</span>
        <span class="mono" style="font-size:10px;color:var(--gold-bright)">Est. Size ~$${estNotional.toFixed(1)} (Margin $${estMargin.toFixed(2)})</span>
      </label>
      <input id="manualPrice" type="number" step="any" class="glass-input" value="${refPrice}" />
    </div>

    <div class="preset-chips" id="ticketTpPresets">
      <button type="button" class="preset-chip active" data-tppct="0.0085">Scalp +0.85% (2:1 R:R)</button>
      <button type="button" class="preset-chip" data-tppct="0.017">Wave +1.7% (4:1 R:R)</button>
      <button type="button" class="preset-chip" data-tppct="0.042">Runner +4.2% (10:1 R:R)</button>
    </div>

    <div class="pos-actions-row" style="margin-bottom:14px">
      <div>
        <label class="form-label" for="manualTp"><span class="text-pos">Take Profit</span></label>
        <input id="manualTp" type="number" step="any" class="glass-input" value="${init.tp}" />
      </div>
      <div>
        <label class="form-label" for="manualSl"><span class="text-neg">Stop Loss (-0.42%)</span></label>
        <input id="manualSl" type="number" step="any" class="glass-input" value="${init.sl}" />
      </div>
    </div>

    <div class="pos-actions-row">
      <button type="button" class="btn-glass" id="btnCancelModal">Cancel</button>
      <button type="button" class="btn-primary" id="btnSubmitManual">⚡ Place Order</button>
    </div>
  `);

  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);

  // Collapsible TradingView Lightweight Charts (15m Candles + EMA21/50 + Entry/TP/SL)
  const chartBox = document.getElementById('coinCandleBox');
  const toggleBtn = document.getElementById('btnToggleCoinChart');
  if (toggleBtn && chartBox) {
    toggleBtn.addEventListener('click', () => {
      const hidden = chartBox.style.display === 'none';
      chartBox.style.display = hidden ? 'block' : 'none';
      toggleBtn.textContent = hidden ? 'Hide Chart' : 'Show Chart';
    });
  }
  if (chartBox && window.LightweightCharts) {
    (async () => {
      try {
        const data = await apiFetch(`/api/v1/klines?symbol=${encodeURIComponent(item.coin)}&interval=15m&limit=80`);
        if (!document.getElementById('coinCandleBox')) return;
        const statusEl = document.getElementById('coinChartStatus');
        if (statusEl) statusEl.remove();
        const chart = window.LightweightCharts.createChart(chartBox, {
          width: chartBox.clientWidth || 330,
          height: 190,
          layout: { background: { color: '#080C12' }, textColor: '#8B95A5', fontSize: 10 },
          grid: { vertLines: { color: 'rgba(255,255,255,0.04)' }, horzLines: { color: 'rgba(255,255,255,0.04)' } },
          rightPriceScale: { borderColor: 'rgba(255,255,255,0.08)' },
          timeScale: { borderColor: 'rgba(255,255,255,0.08)', timeVisible: true, secondsVisible: false },
          crosshair: { mode: 1 },
        });
        const candles = chart.addCandlestickSeries({
          upColor: '#0ECB81', downColor: '#F6465D',
          borderUpColor: '#0ECB81', borderDownColor: '#F6465D',
          wickUpColor: '#0ECB81', wickDownColor: '#F6465D',
        });
        candles.setData(data.candles || []);
        const e21 = chart.addLineSeries({ color: '#F0B90B', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
        e21.setData(data.ema21 || []);
        const e50 = chart.addLineSeries({ color: '#38BDF8', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
        e50.setData(data.ema50 || []);
        if (data.position && data.position.entry > 0) {
          candles.createPriceLine({ price: data.position.entry, color: '#F0B90B', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'ENTRY' });
          if (data.position.tp > 0) candles.createPriceLine({ price: data.position.tp, color: '#0ECB81', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'TP' });
          if (data.position.sl > 0) candles.createPriceLine({ price: data.position.sl, color: '#F6465D', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'SL' });
        }
        chart.timeScale().fitContent();
      } catch (err) {
        const statusEl = document.getElementById('coinChartStatus');
        if (statusEl) statusEl.textContent = 'Chart unavailable (check connection)';
      }
    })();
  }

  const recomputeInputs = () => {
    const curEntry = num(document.getElementById('manualPrice')?.value, refPrice);
    const next = calcTpSl(selectedSide, curEntry, tpPctChoice);
    document.getElementById('manualTp').value = next.tp;
    document.getElementById('manualSl').value = next.sl;
  };

  document.getElementById('manualSideSelector')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-side]');
    if (!btn) return;
    selectedSide = btn.dataset.side;
    document.querySelectorAll('#manualSideSelector .side-opt').forEach((b) => {
      b.className = 'side-opt';
      if (b.dataset.side === selectedSide) {
        b.classList.add(selectedSide === 'BUY' ? 'active-long' : 'active-short');
      }
    });
    recomputeInputs();
  });

  document.getElementById('ticketTpPresets')?.addEventListener('click', (e) => {
    const chip = e.target.closest('button[data-tppct]');
    if (!chip) return;
    tpPctChoice = num(chip.dataset.tppct, 0.0085);
    document.querySelectorAll('#ticketTpPresets .preset-chip').forEach((c) => c.classList.toggle('active', c === chip));
    recomputeInputs();
  });

  document.getElementById('btnSubmitManual')?.addEventListener('click', () => {
    const price = num(document.getElementById('manualPrice')?.value, 0);
    const tp = num(document.getElementById('manualTp')?.value, 0);
    const sl = num(document.getElementById('manualSl')?.value, 0);
    if (price <= 0) {
      showToast('Enter a valid reference entry price', 'err');
      return;
    }
    dispatchTradeCommand(
      { action: 'OPEN_MANUAL', symbol: item.symbol, side: selectedSide, price, tp, sl },
      `Queued ${item.coin} ${selectedSide} order`
    );
  });
}

function openEditTpSlModal(symbol) {
  const pos = state.positions.find((p) => p.symbol === symbol);
  if (!pos) return;
  const sgn = pos.side === 'BUY' ? 1 : -1;

  openModal(`
    <h2 class="sheet-title">Adjust TP / SL — ${escapeHtml(pos.coin)} ${pos.sideLabel}</h2>
    <div class="sheet-subtitle">Entry ${fmtPrice(pos.entryPrice)} • Mark ${fmtPrice(pos.currentPrice)}</div>

    <div class="preset-chips" id="tpslQuickPresets">
      <button type="button" class="preset-chip" data-preset-sl="${(pos.entryPrice * (1 + sgn * 0.0006)).toPrecision(6)}">SL → Breakeven+</button>
      <button type="button" class="preset-chip" data-preset-tp="${(pos.entryPrice * (1 + sgn * 0.015)).toPrecision(6)}">TP +1.5%</button>
      <button type="button" class="preset-chip" data-preset-tp="${(pos.entryPrice * (1 + sgn * 0.05)).toPrecision(6)}">TP +5.0%</button>
      <button type="button" class="preset-chip" data-preset-tp="${(pos.entryPrice * (1 + sgn * 0.25)).toPrecision(6)}">TP +25% Moon</button>
    </div>

    <div class="form-group">
      <label class="form-label" for="modalInputTp"><span class="text-pos">Take Profit (USDT)</span></label>
      <input id="modalInputTp" type="number" step="any" class="glass-input" value="${pos.tp}" />
    </div>
    <div class="form-group">
      <label class="form-label" for="modalInputSl"><span class="text-neg">Stop Loss (USDT)</span></label>
      <input id="modalInputSl" type="number" step="any" class="glass-input" value="${pos.sl}" />
    </div>

    <div class="pos-actions-row" style="margin-top:14px">
      <button type="button" class="btn-glass" id="btnCancelModal">Cancel</button>
      <button type="button" class="btn-primary" id="btnConfirmTpSl">Save TP / SL</button>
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
      `Updated TP/SL for ${pos.coin}`
    );
  });
}

function openCloseConfirmModal(symbol) {
  const pos = state.positions.find((p) => p.symbol === symbol);
  if (!pos) return;
  openModal(`
    <h2 class="sheet-title">Close ${escapeHtml(pos.coin)} ${pos.sideLabel}?</h2>
    <div class="sheet-subtitle">Submits atomic market close at live mark price.</div>
    <div class="pos-price-grid" style="grid-template-columns:repeat(3,1fr);margin-bottom:15px">
      <div><div class="p-cell-lbl">Mark</div><div class="p-cell-val">${fmtPrice(pos.currentPrice)}</div></div>
      <div><div class="p-cell-lbl">Est. uPnL</div><div class="p-cell-val ${pos.unrealizedPnl >= 0 ? 'text-pos' : 'text-neg'}">${fmtUsd(pos.unrealizedPnl, 3, true)}</div></div>
      <div><div class="p-cell-lbl">Banked</div><div class="p-cell-val text-pos">+$${pos.bankedPnl.toFixed(3)}</div></div>
    </div>
    <div class="pos-actions-row">
      <button type="button" class="btn-glass" id="btnCancelModal">Keep Open</button>
      <button type="button" class="btn-danger" id="btnConfirmClosePos">✕ Confirm Close</button>
    </div>
  `);
  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
  document.getElementById('btnConfirmClosePos')?.addEventListener('click', () => {
    dispatchTradeCommand(
      { action: 'CLOSE_POSITION', symbol: pos.symbol, side: pos.side },
      `Closing ${pos.coin}`
    );
  });
}

function openEmergencyCloseAllModal() {
  if (state.positions.length === 0) return;
  const listStr = state.positions.map((p) => `${p.coin} (${p.sideLabel})`).join(', ');
  openModal(`
    <h2 class="sheet-title text-neg">Emergency Close All (${state.positions.length})</h2>
    <div class="sheet-subtitle">Immediately closes: ${escapeHtml(listStr)}</div>
    <div class="pos-actions-row" style="margin-top:14px">
      <button type="button" class="btn-glass" id="btnCancelModal">Cancel</button>
      <button type="button" class="btn-danger" id="btnConfirmCloseAll">🚨 Close All Now</button>
    </div>
  `);
  document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
  document.getElementById('btnConfirmCloseAll')?.addEventListener('click', async () => {
    try {
      await apiFetch('/api/v1/trade/command', { method: 'POST', body: { action: 'CLOSE_ALL', symbol: 'ALL' } });
      showToast('Emergency CLOSE_ALL dispatched', 'ok');
      closeModal();
      setTimeout(() => pollCoreEndpoints(true), 350);
    } catch {
      for (const p of state.positions) {
        await dispatchTradeCommand({ action: 'CLOSE_POSITION', symbol: p.symbol, side: p.side }, `Closing ${p.coin}`);
      }
    }
  });
}

// ── Navigation & Interactive Event Bindings ────────────────────────────────
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('.screen-view').forEach((sec) => {
    sec.classList.toggle('active', sec.id === `screen-${tabName}`);
  });
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  if (tabName === 'pulse') requestAnimationFrame(drawPortfolioChart);
  else if (tabName === 'launch') pollHealthAndConfig(true);
}

function bindEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // LITE / PRO mode toggle
  document.getElementById('btnUxModeToggle')?.addEventListener('click', (e) => {
    const opt = e.target.closest('[data-ux]');
    state.uxMode = opt ? opt.dataset.ux : (state.uxMode === 'pro' ? 'lite' : 'pro');
    try { localStorage.setItem(STORAGE_KEYS.UX_MODE, state.uxMode); } catch { /* ignore */ }
    renderAll();
    showToast(state.uxMode === 'lite' ? 'Switched to Simple Lite View' : 'Switched to Institutional Pro View', 'ok');
  });

  // Balance Privacy Eye & Currency Toggle
  document.getElementById('btnBalanceMask')?.addEventListener('click', () => {
    state.maskBalances = !state.maskBalances;
    try { localStorage.setItem(STORAGE_KEYS.MASK_BAL, state.maskBalances ? '1' : '0'); } catch { /* ignore */ }
    renderAll();
  });

  document.getElementById('btnCurrencyUnit')?.addEventListener('click', () => {
    state.currencyUnit = state.currencyUnit === 'USDT' ? 'BTC' : 'USDT';
    renderAll();
  });

  // Quick Actions on Home
  document.getElementById('qaQuickTrade')?.addEventListener('click', () => {
    const top = [...state.radar].sort((a, b) => b.volSpike - a.volSpike)[0];
    openCoinInspectorModal(top ? top.coin : 'BTC');
  });
  document.getElementById('qaLiveConsole')?.addEventListener('click', openLiveConsoleModal);

  // Global delegated actions
  document.body.addEventListener('click', (e) => {
    const explainBtn = e.target.closest('[data-explain]');
    if (explainBtn) {
      e.stopPropagation();
      openExplainerModal(explainBtn.dataset.explain);
      return;
    }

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
    else if (action === 'inspect-coin' || action === 'open-manual') openCoinInspectorModal(actBtn.dataset.coin);
  });

  const backdrop = document.getElementById('modalBackdrop');
  backdrop?.addEventListener('click', (e) => {
    if (e.target === backdrop) closeModal();
  });

  document.getElementById('btnManualSync')?.addEventListener('click', () => {
    pollCoreEndpoints(true);
    pollHealthAndConfig(true);
    showToast('Live telemetry refreshed', 'ok');
  });

  // Dual-Mode Chart Type & Range switches
  document.getElementById('chartTypeGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-ctype]');
    if (!btn) return;
    state.chartType = btn.dataset.ctype;
    state.scrubIndex = null;
    document.querySelectorAll('#chartTypeGroup .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    drawPortfolioChart();
  });

  document.getElementById('chartRangeGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-range]');
    if (!btn) return;
    state.chartRange = btn.dataset.range;
    state.scrubIndex = null;
    document.querySelectorAll('#chartRangeGroup .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    drawPortfolioChart();
  });

  document.getElementById('btnEmergencyCloseAll')?.addEventListener('click', openEmergencyCloseAllModal);

  // Markets / Radar search, filter & sort
  document.getElementById('inputRadarSearch')?.addEventListener('input', (e) => {
    state.radarSearch = e.target.value || '';
    renderRadarScreen();
  });

  document.getElementById('radarFilterGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-tier]');
    if (!btn) return;
    state.radarFilter = btn.dataset.tier;
    document.querySelectorAll('#radarFilterGroup .filter-pill').forEach((b) => b.classList.toggle('active', b === btn));
    renderRadarScreen();
  });

  document.getElementById('btnRadarSort')?.addEventListener('click', (e) => {
    const nextMap = { SPIKE: 'BOX', BOX: 'PNL', PNL: 'SPIKE' };
    const labelMap = { SPIKE: 'SPIKE ↓', BOX: '30M BOX', PNL: 'COIN PNL' };
    state.radarSort = nextMap[state.radarSort] || 'SPIKE';
    e.currentTarget.textContent = labelMap[state.radarSort];
    renderRadarScreen();
  });

  // Ledger filters
  document.getElementById('ledgerFilterGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-filter]');
    if (!btn) return;
    state.ledgerFilter = btn.dataset.filter;
    document.querySelectorAll('#ledgerFilterGroup .filter-pill').forEach((b) => b.classList.toggle('active', b === btn));
    renderLedgerScreen();
  });

  // 1-Tap Friendly Risk Profile Presets
  document.getElementById('riskPresetsGroup')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-rpreset]');
    if (!btn) return;
    document.querySelectorAll('#riskPresetsGroup .risk-preset-btn').forEach((b) => b.classList.toggle('active', b === btn));
    const p = btn.dataset.rpreset;
    const profiles = {
      conservative: { major: 5.0, aplus: 8.0, alpha: 3.0, majVol: 2.50, alpVol: 2.65 },
      balanced: { major: 8.0, aplus: 12.0, alpha: 4.5, majVol: 2.15, alpVol: 2.30 },
      aggressive: { major: 11.0, aplus: 16.0, alpha: 6.0, majVol: 2.00, alpVol: 2.15 }
    };
    const sel = profiles[p] || profiles.balanced;
    state.configDirty = true;
    state.config = {
      ...state.config,
      major_tier_risk_pct: sel.major,
      aplus_major_risk_pct: sel.aplus,
      risk_per_trade_pct: sel.alpha,
      major_vol_spike_multiplier: sel.majVol,
      vol_spike_multiplier: sel.alpVol
    };
    syncConfigSlidersFromState();
  });

  // Endpoint & Risk Config Save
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

  document.getElementById('btnSaveEndpoint')?.addEventListener('click', () => {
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
      const updated = await apiFetch('/api/v1/config', { method: 'PATCH', body: patchBody });
      state.configDirty = false;
      state.config = normalizeConfig(updated);
      syncConfigSlidersFromState();
      showToast('Risk & Conviction parameters saved', 'ok');
    } catch (err) {
      showToast(`Config update failed: ${err.message}`, 'err');
    }
  });

  document.querySelectorAll('.golive-check').forEach((cb) => {
    const key = cb.dataset.check;
    cb.checked = Boolean(state.checklist[key]);
    cb.addEventListener('change', () => {
      state.checklist[key] = cb.checked;
      saveChecklist();
      renderLaunchLockStatus();
    });
  });

  document.getElementById('btnLiveModeGuard')?.addEventListener('click', () => {
    const isLive = Boolean(state.config.live_mode || state.overview.liveMode);
    if (isLive) {
      openModal(`
        <h2 class="sheet-title">Re-Engage Simulation Shield?</h2>
        <div class="sheet-subtitle">Switches live_mode back to false immediately.</div>
        <div class="pos-actions-row">
          <button type="button" class="btn-glass" id="btnCancelModal">Cancel</button>
          <button type="button" class="btn-primary" id="btnConfirmSimLock">Activate Sim Shield</button>
        </div>
      `);
      document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
      document.getElementById('btnConfirmSimLock')?.addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/v1/config', { method: 'PATCH', body: { live_mode: false } });
          state.config = normalizeConfig(res);
          closeModal();
          renderAll();
          showToast('Simulation Shield re-engaged', 'ok');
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
      <h2 class="sheet-title text-neg">Institutional Go-Live Safety Gate</h2>
      <div class="sheet-subtitle">Only arm LIVE mode on your IP-whitelisted Cloud VPS.</div>
      <div class="form-group">
        <label class="form-label" for="confirmLivePhrase"><span>Type "ARM LIVE VPS" to unlock</span></label>
        <input id="confirmLivePhrase" type="text" class="glass-input" placeholder="ARM LIVE VPS" autocomplete="off" />
      </div>
      <div class="pos-actions-row">
        <button type="button" class="btn-glass" id="btnCancelModal">Keep Sim Safe</button>
        <button type="button" class="btn-danger" id="btnConfirmArmLive">Arm Live</button>
      </div>
    `);
    document.getElementById('btnCancelModal')?.addEventListener('click', closeModal);
    document.getElementById('btnConfirmArmLive')?.addEventListener('click', async () => {
      const phrase = (document.getElementById('confirmLivePhrase')?.value || '').trim();
      if (phrase !== 'ARM LIVE VPS') {
        showToast('Phrase mismatch — Simulation Shield kept locked', 'err');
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

function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  const proto = window.location.protocol;
  if (proto !== 'http:' && proto !== 'https:') return;
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  });
}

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
