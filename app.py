# -*- coding: utf-8 -*-
"""
BCR Baccarat Predictor API — 1 file duy nhất
Giao diện dashboard + API JSON
"""

import os
import time
import logging

import requests
from flask import Flask, request, jsonify, Response

from predictor import SmartBCRPredictor, backtest

# ═══════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════
API_URL      = os.environ.get("BCR_UPSTREAM", "https://bcrsexy.onrender.com/api/baccarat")
WINDOW_SIZE  = int(os.environ.get("BCR_WINDOW", "15"))
CACHE_TTL    = int(os.environ.get("BCR_CACHE_TTL", "5"))
HTTP_TIMEOUT = int(os.environ.get("BCR_HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.environ.get("BCR_HTTP_RETRIES", "2"))
LOG_LEVEL    = os.environ.get("LOG_LEVEL", "INFO").upper()

# ═══════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("bcr-api")

# ═══════════════════════════════════════════════════════
# APP
# ═══════════════════════════════════════════════════════
app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
_START_TIME = time.time()


@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/", methods=["OPTIONS"])
@app.route("/<path:_>", methods=["OPTIONS"])
def cors_preflight(_=None):
    return ("", 204)


@app.errorhandler(Exception)
def handle_error(e):
    code = getattr(e, "code", 500)
    if code is None or not isinstance(code, int):
        code = 500
    log.exception("Unhandled error: %s", e)
    return jsonify({"success": False, "error": str(e), "code": code}), code


# ═══════════════════════════════════════════════════════
# CACHE + FETCH
# ═══════════════════════════════════════════════════════
_cache = {"data": None, "ts": 0.0}


def _fetch_tables(force: bool = False):
    now = time.time()
    if not force and _cache["data"] is not None and (now - _cache["ts"]) < CACHE_TTL:
        return _cache["data"], "cache"

    last_err = None
    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            r = requests.get(
                API_URL,
                timeout=HTTP_TIMEOUT,
                headers={"User-Agent": "Mozilla/5.0 (BCR-Predictor/1.0)"},
            )
            r.raise_for_status()
            js = r.json()
            if not js.get("success"):
                last_err = "upstream success=false"
                break
            data = js.get("data", [])
            _cache["data"] = data
            _cache["ts"] = now
            return data, "fresh"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            log.warning("fetch attempt %d/%d failed: %s", attempt, HTTP_RETRIES, last_err)
            if attempt < HTTP_RETRIES:
                time.sleep(0.5 * attempt)

    if _cache["data"] is not None:
        log.warning("Using stale cache (last_err=%s)", last_err)
        return _cache["data"], "stale"
    return None, f"error: {last_err}"


def _seq(s):
    return [c for c in str(s).upper() if c in ("B", "P", "T")]


def _round(x, n=2):
    try:
        return round(float(x), n)
    except Exception:
        return x


def _predict_for_seq(seq, window_size=WINDOW_SIZE):
    warmup = min(10, len(seq) - 1) if len(seq) > 1 else 0
    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:warmup])
    for i in range(warmup, len(seq)):
        pred.predict()
        pred.add_result(seq[i])
    return pred.predict()


def _thongke_for_seq(seq):
    """Trả về (dung, sai, tong, max_streak_sai) sau warmup 10."""
    if len(seq) <= 10:
        return None
    pred = SmartBCRPredictor(window_size=WINDOW_SIZE)
    pred.load_history(seq[:10])
    correct = wrong = total = streak = max_streak = 0
    for i in range(10, len(seq)):
        out = pred.predict()
        actual = seq[i]
        if actual != "T":
            total += 1
            if out["rec"] == actual:
                correct += 1
                streak = 0
            else:
                wrong += 1
                streak += 1
                if streak > max_streak:
                    max_streak = streak
        pred.add_result(actual)
    if total == 0:
        return None
    return correct, wrong, total, max_streak


# ═══════════════════════════════════════════════════════
# GIAO DIỆN HTML
# ═══════════════════════════════════════════════════════
HOME_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BCR Predictor — Baccarat AI</title>
<style>
  :root {
    --bg1: #0a0e27;
    --bg2: #1a1f3a;
    --card: rgba(255,255,255,0.04);
    --border: rgba(255,255,255,0.08);
    --gold: #f9d423;
    --red: #ff4e50;
    --green: #10b981;
    --blue: #3b82f6;
    --purple: #a855f7;
    --text: #e8eef2;
    --muted: #8899a6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(ellipse at top, var(--bg2), var(--bg1));
    color: var(--text);
    min-height: 100vh;
    padding: 24px 16px;
  }
  .container { max-width: 1100px; margin: 0 auto; }

  /* ── Header ── */
  header { text-align: center; margin-bottom: 32px; }
  .logo {
    font-size: 3em; margin-bottom: 8px;
    animation: pulse 2s ease-in-out infinite;
    display: inline-block;
  }
  @keyframes pulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.08); }
  }
  h1 {
    font-size: 2em; font-weight: 800; margin-bottom: 6px;
    background: linear-gradient(90deg, #f9d423, #ff4e50);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .sub { color: var(--muted); font-size: 0.85em; }

  /* ── Stats bar ── */
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin-bottom: 28px;
  }
  .stat {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px; padding: 16px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: all 0.25s;
  }
  .stat:hover { border-color: var(--gold); transform: translateY(-2px); }
  .stat .lbl {
    font-size: 0.7em; color: var(--muted);
    text-transform: uppercase; letter-spacing: 1px;
  }
  .stat .val {
    font-size: 1.5em; font-weight: 700;
    color: var(--gold); margin-top: 6px;
    font-variant-numeric: tabular-nums;
  }

  /* ── Section title ── */
  .sec-title {
    font-size: 1.1em; font-weight: 700;
    margin: 32px 0 16px;
    display: flex; align-items: center; gap: 8px;
    color: var(--gold);
  }
  .sec-title::before {
    content: ""; width: 4px; height: 20px;
    background: linear-gradient(180deg, var(--gold), var(--red));
    border-radius: 2px;
  }

  /* ── Buttons grid ── */
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
    gap: 14px;
  }
  .btn {
    display: block; text-align: left; text-decoration: none;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px; padding: 18px;
    color: var(--text);
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    cursor: pointer;
    backdrop-filter: blur(10px);
    position: relative; overflow: hidden;
  }
  .btn::before {
    content: ""; position: absolute; top: 0; left: 0;
    width: 100%; height: 100%;
    background: linear-gradient(135deg, rgba(249,212,35,0.15), transparent);
    opacity: 0; transition: opacity 0.25s;
  }
  .btn:hover {
    border-color: var(--gold);
    transform: translateY(-4px);
    box-shadow: 0 12px 32px rgba(249,212,35,0.2);
  }
  .btn:hover::before { opacity: 1; }
  .btn .icon {
    font-size: 1.8em; display: block; margin-bottom: 8px;
    position: relative;
  }
  .btn .name {
    font-weight: 700; display: block; font-size: 1em;
    margin-bottom: 4px; position: relative;
  }
  .btn .desc {
    font-size: 0.8em; color: var(--muted);
    line-height: 1.4; margin-bottom: 10px;
    display: block; position: relative;
  }
  .btn .url {
    font-family: "SF Mono", Monaco, monospace;
    font-size: 0.7em; color: #6a8ca3;
    background: rgba(0,0,0,0.3);
    padding: 4px 8px; border-radius: 6px;
    display: inline-block; position: relative;
    word-break: break-all;
  }
  .btn.accent-gold   { border-left: 3px solid var(--gold); }
  .btn.accent-red    { border-left: 3px solid var(--red); }
  .btn.accent-green  { border-left: 3px solid var(--green); }
  .btn.accent-blue   { border-left: 3px solid var(--blue); }
  .btn.accent-purple { border-left: 3px solid var(--purple); }

  /* ── Quick panel ── */
  .quick {
    display: flex; gap: 10px; flex-wrap: wrap;
    margin-top: 14px;
  }
  .quick input {
    flex: 1; min-width: 180px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 16px;
    color: var(--text); font-size: 0.95em;
    outline: none; transition: border-color 0.2s;
  }
  .quick input:focus { border-color: var(--gold); }
  .quick input::placeholder { color: var(--muted); }
  .quick button {
    background: linear-gradient(135deg, var(--gold), var(--red));
    border: none; border-radius: 10px;
    padding: 12px 24px; font-weight: 700;
    color: #0a0e27; cursor: pointer;
    transition: transform 0.15s, box-shadow 0.15s;
    font-size: 0.95em;
  }
  .quick button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(249,212,35,0.4);
  }

  /* ── Result panel ── */
  .panel {
    margin-top: 20px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px; padding: 20px;
    display: none;
  }
  .panel.show { display: block; }
  .panel h3 { color: var(--gold); margin-bottom: 12px; font-size: 1em; }
  pre {
    background: rgba(0,0,0,0.4);
    border-radius: 10px; padding: 14px;
    overflow-x: auto; font-size: 0.8em;
    font-family: "SF Mono", Monaco, monospace;
    color: #a5d6a7; line-height: 1.5;
    max-height: 400px; overflow-y: auto;
  }

  /* ── Footer ── */
  footer {
    text-align: center; margin-top: 48px;
    padding-top: 24px;
    border-top: 1px solid var(--border);
    color: var(--muted); font-size: 0.8em;
    line-height: 1.8;
  }
  footer a { color: var(--gold); text-decoration: none; }
  footer a:hover { text-decoration: underline; }
  .warn {
    display: inline-block;
    background: rgba(255,78,80,0.15);
    border: 1px solid rgba(255,78,80,0.3);
    padding: 6px 12px; border-radius: 8px;
    color: #ff8a8c; margin-top: 12px; font-size: 0.75em;
  }

  @media (max-width: 600px) {
    h1 { font-size: 1.5em; }
    .logo { font-size: 2.2em; }
    .grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="logo">🎲</div>
    <h1>BCR PREDICTOR</h1>
    <p class="sub">Baccarat AI · Banker / Player Prediction</p>
  </header>

  <div class="stats">
    <div class="stat">
      <div class="lbl">⏱ Uptime</div>
      <div class="val" id="uptime">—</div>
    </div>
    <div class="stat">
      <div class="lbl">🎰 Bàn</div>
      <div class="val" id="tables">—</div>
    </div>
    <div class="stat">
      <div class="lbl">💾 Cache</div>
      <div class="val" id="cache">—</div>
    </div>
    <div class="stat">
      <div class="lbl">📡 Source</div>
      <div class="val" id="source" style="font-size:1em;">—</div>
    </div>
  </div>

  <div class="sec-title">📊 Dự đoán & Thống kê</div>
  <div class="grid">
    <a class="btn accent-gold" href="/api/dudoan" target="_blank">
      <span class="icon">🎯</span>
      <span class="name">Dự đoán tất cả bàn</span>
      <span class="desc">BANKER / PLAYER + confidence</span>
      <span class="url">GET /api/dudoan</span>
    </a>
    <a class="btn accent-green" href="/api/thongke" target="_blank">
      <span class="icon">📈</span>
      <span class="name">Thống kê đúng/sai</span>
      <span class="desc">Tất cả bàn, sắp theo accuracy</span>
      <span class="url">GET /api/thongke</span>
    </a>
    <a class="btn accent-blue" href="/tables" target="_blank">
      <span class="icon">🎰</span>
      <span class="name">Danh sách bàn</span>
      <span class="desc">ID + độ dài chuỗi kết quả</span>
      <span class="url">GET /tables</span>
    </a>
    <a class="btn accent-purple" href="/backtest?top=5" target="_blank">
      <span class="icon">🏆</span>
      <span class="name">Top 5 Accuracy</span>
      <span class="desc">Backtest 5 bàn tốt nhất</span>
      <span class="url">GET /backtest?top=5</span>
    </a>
  </div>

  <div class="sec-title">🔍 Tra cứu bàn cụ thể</div>
  <div class="quick">
    <input id="tableId" placeholder="Nhập ID bàn (vd: 6, C12, 14)..." />
    <button onclick="lookup('dudoan')">🎯 Dự đoán</button>
    <button onclick="lookup('thongke')">📋 Thống kê</button>
    <button onclick="lookup('predict')">💡 Chi tiết</button>
  </div>

  <div class="panel" id="panel">
    <h3 id="panelTitle">Kết quả</h3>
    <pre id="panelBody"></pre>
  </div>

  <div class="sec-title">⚙️ Hệ thống</div>
  <div class="grid">
    <a class="btn" href="/health" target="_blank">
      <span class="icon">💚</span>
      <span class="name">Health Check</span>
      <span class="desc">Trạng thái service</span>
      <span class="url">GET /health</span>
    </a>
    <a class="btn" href="/warmup" target="_blank">
      <span class="icon">☕</span>
      <span class="name">Warmup</span>
      <span class="desc">Ping giữ service tỉnh</span>
      <span class="url">GET /warmup</span>
    </a>
  </div>

  <footer>
    <p>Upstream: <a href="https://bcrsexy.onrender.com/api/baccarat" target="_blank">bcrsexy.onrender.com</a></p>
    <p class="warn">⚠️ Chỉ dùng tham khảo — không đảm bảo thắng. Không dùng để cá cược tiền thật.</p>
  </footer>
</div>

<script>
function fmtUptime(s) {
  s = Math.floor(s || 0);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  if (h > 0) return h + "h " + m + "m";
  if (m > 0) return m + "m " + ss + "s";
  return ss + "s";
}

async function refreshStats() {
  try {
    const [h, t] = await Promise.all([
      fetch("/health").then(r => r.json()).catch(() => ({})),
      fetch("/tables").then(r => r.json()).catch(() => ({}))
    ]);
    document.getElementById("uptime").textContent = fmtUptime(h.uptime);
    document.getElementById("tables").textContent = t.count || h.cached_tables || 0;
    document.getElementById("cache").textContent =
      (h.cache_age !== null && h.cache_age !== undefined) ? h.cache_age + "s" : "—";
    document.getElementById("source").textContent = t.source || "—";
  } catch (e) { console.warn(e); }
}

async function lookup(kind) {
  const id = document.getElementById("tableId").value.trim().toUpperCase();
  if (!id) { alert("Vui lòng nhập ID bàn"); return; }
  const urls = {
    dudoan:  "/api/dudoan?table=" + encodeURIComponent(id),
    thongke: "/api/thongke?table=" + encodeURIComponent(id),
    predict: "/predict?table=" + encodeURIComponent(id)
  };
  const titles = {
    dudoan:  "🎯 Dự đoán bàn " + id,
    thongke: "📋 Thống kê bàn " + id,
    predict: "💡 Chi tiết bàn " + id
  };
  const panel = document.getElementById("panel");
  const body = document.getElementById("panelBody");
  document.getElementById("panelTitle").textContent = titles[kind];
  body.textContent = "⏳ Đang tải...";
  panel.classList.add("show");

  try {
    const r = await fetch(urls[kind]);
    const j = await r.json();
    body.textContent = JSON.stringify(j, null, 2);
  } catch (e) {
    body.textContent = "❌ Lỗi: " + e.message;
  }
}

// Enter trong input → mặc định dự đoán
document.getElementById("tableId").addEventListener("keydown", (e) => {
  if (e.key === "Enter") lookup("dudoan");
});

refreshStats();
setInterval(refreshStats, 10000);
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return Response(HOME_HTML, mimetype="text/html; charset=utf-8")


# ═══════════════════════════════════════════════════════
# API ROUTES
# ═══════════════════════════════════════════════════════
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "uptime": int(time.time() - _START_TIME),
        "cached_tables": len(_cache["data"]) if _cache["data"] else 0,
        "cache_age": int(time.time() - _cache["ts"]) if _cache["ts"] else None,
    })


@app.route("/warmup", methods=["GET"])
def warmup():
    return jsonify({"status": "awake", "ts": int(time.time())})


@app.route("/tables", methods=["GET"])
def list_tables():
    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502
    return jsonify({
        "success": True,
        "source": src,
        "count": len(tables),
        "data": [
            {
                "table": t.get("table"),
                "length": len(_seq(t.get("result", ""))),
                "last_result": str(t.get("result", ""))[-5:],
            }
            for t in tables
        ],
    })


@app.route("/api/dudoan", methods=["GET"])
def api_dudoan():
    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    table_q = request.args.get("table")
    if table_q:
        tables = [t for t in tables if str(t.get("table")).upper() == table_q.upper()]
        if not tables:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404

    limit_q = request.args.get("limit")
    if limit_q:
        try:
            tables = tables[: max(1, int(limit_q))]
        except ValueError:
            pass

    out = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        if len(seq) < 1:
            du_doan = conf = prob_b = prob_p = None
        else:
            p = _predict_for_seq(seq)
            du_doan = "BANKER" if p["rec"] == "B" else "PLAYER"
            conf   = _round(p["conf"] * 100)
            prob_b = _round(p["probB"] * 100)
            prob_p = _round(p["probP"] * 100)

        out.append({
            "table":      t.get("table"),
            "result":     t.get("result", ""),
            "shoeId":     t.get("shoeId", ""),
            "round":      t.get("round", ""),
            "du_doan":    du_doan,
            "confidence": conf,
            "probB":      prob_b,
            "probP":      prob_p,
        })

    return jsonify({"success": True, "source": src, "count": len(out), "data": out})


@app.route("/api/thongke", methods=["GET"])
def api_thongke():
    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    table_q = request.args.get("table")
    if table_q:
        tables = [t for t in tables if str(t.get("table")).upper() == table_q.upper()]
        if not tables:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404

    limit_q = request.args.get("limit")
    if limit_q:
        try:
            tables = tables[: max(1, int(limit_q))]
        except ValueError:
            pass

    sort_by = request.args.get("sort", "acc").lower()

    stats = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        r = _thongke_for_seq(seq)
        if not r:
            continue
        correct, wrong, total, max_streak = r
        acc = correct / total * 100

        if acc >= 70:   emoji = "🔥"
        elif acc >= 60: emoji = "✅"
        elif acc >= 50: emoji = "🟡"
        elif acc >= 40: emoji = "⚠️"
        else:           emoji = "❌"

        stats.append({
            "table":           t.get("table"),
            "emoji":           emoji,
            "dung":            correct,
            "sai":             wrong,
            "tong":            total,
            "accuracy":        _round(acc),
            "max_streak_sai":  max_streak,
            "length":          len(seq),
        })

    if sort_by == "total":
        stats.sort(key=lambda x: x["tong"], reverse=True)
    else:
        stats.sort(key=lambda x: x["accuracy"], reverse=True)

    sum_dung = sum(s["dung"] for s in stats)
    sum_sai  = sum(s["sai"] for s in stats)
    sum_tong = sum(s["tong"] for s in stats)
    overall = (sum_dung / sum_tong * 100) if sum_tong else 0

    return jsonify({
        "success": True,
        "source": src,
        "sort": sort_by,
        "tong_hop": {
            "so_ban":    len(stats),
            "tong_dung": sum_dung,
            "tong_sai":  sum_sai,
            "tong_van":  sum_tong,
            "accuracy":  _round(overall),
        },
        "data": stats,
    })


@app.route("/predict", methods=["GET", "POST"])
def predict():
    window_size = WINDOW_SIZE
    table_name = None

    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        seq = _seq(body.get("result", ""))
        window_size = int(body.get("window_size", WINDOW_SIZE))
        if not seq:
            return jsonify({"success": False, "error": "Thiếu hoặc sai 'result'"}), 400
        source = "body"
    else:
        table_q = request.args.get("table")
        window_size = int(request.args.get("window_size", WINDOW_SIZE))
        tables, src = _fetch_tables()
        if tables is None:
            return jsonify({"success": False, "error": src}), 502
        source = src

        if table_q:
            match = next((t for t in tables if str(t.get("table")).upper() == table_q.upper()), None)
            if not match:
                return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404
            seq = _seq(match.get("result", ""))
            table_name = match.get("table")
        else:
            best, best_res = None, None
            for t in tables:
                res = backtest(t.get("result", ""), window_size=window_size)
                if res and (best_res is None or res["accuracy"] > best_res["accuracy"]):
                    best, best_res = t, res
            if not best:
                return jsonify({"success": False, "error": "Không có bàn đủ dữ liệu"}), 404
            seq = _seq(best.get("result", ""))
            table_name = best.get("table")

    if len(seq) < 1:
        return jsonify({"success": False, "error": "Chuỗi rỗng"}), 400

    out = _predict_for_seq(seq, window_size=window_size)
    return jsonify({
        "success": True,
        "table": table_name,
        "source": source,
        "history_length": len(seq),
        "last_5": seq[-5:],
        "prediction": out["rec"],
        "probB": _round(out["probB"] * 100),
        "probP": _round(out["probP"] * 100),
        "confidence": _round(out["conf"] * 100),
        "weights": {k: _round(v, 4) for k, v in out["weights"].items()},
        "sub_scores": out["scores"],
    })


@app.route("/backtest", methods=["GET", "POST"])
def backtest_route():
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        seq = _seq(body.get("result", ""))
        res = backtest(
            seq,
            window_size=int(body.get("window_size", WINDOW_SIZE)),
            warmup=int(body.get("warmup", 10)),
        )
        if not res:
            return jsonify({"success": False, "error": "Không đủ dữ liệu"}), 400
        return jsonify({"success": True, **res})

    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    table_q = request.args.get("table")
    top_q = request.args.get("top")

    if table_q:
        match = next((t for t in tables if str(t.get("table")).upper() == table_q.upper()), None)
        if not match:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404
        res = backtest(match.get("result", ""))
        if not res:
            return jsonify({"success": False, "error": "Bàn quá ngắn"}), 400
        return jsonify({"success": True, "source": src, "table": match.get("table"), **res})

    results = []
    for t in tables:
        res = backtest(t.get("result", ""))
        if res:
            results.append({"table": t.get("table"), **res})
    results.sort(key=lambda x: x["accuracy"], reverse=True)

    if top_q:
        try:
            results = results[: max(1, int(top_q))]
        except ValueError:
            pass

    return jsonify({"success": True, "source": src, "count": len(results), "results": results})


# ═══════════════════════════════════════════════════════
# ENTRYPOINT
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting BCR API on port %d (upstream=%s)", port, API_URL)
    app.run(host="0.0.0.0", port=port, debug=False)
