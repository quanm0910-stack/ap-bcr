# -*- coding: utf-8 -*-
"""
BCR Baccarat Predictor API — 1 file duy nhất
Giao diện dashboard + API JSON (Chống lỗi Google Dịch)
"""

import os
import time
import logging
import json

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
def add_cors_and_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    # Chống Google Dịch tự động bóp méo JSON
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-transform, no-cache"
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


def _json_response(data):
    """Hàm bọc ép trình duyệt và Google Dịch không được tự ý bóp méo key JSON"""
    return Response(
        json.dumps(data, ensure_ascii=False),
        mimetype="application/json",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-transform, no-cache",
        }
    )


# ═══════════════════════════════════════════════════════
# GIAO DIỆN HTML (DASHBOARD)
# ═══════════════════════════════════════════════════════
HOME_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="google" content="notranslate">
<meta name="theme-color" content="#090b12">
<title>BCR • Baccarat Intelligence</title>
<style>
:root{color-scheme:dark;--bg:#090b12;--panel:#111622;--panel2:#151d2b;--line:#263247;--gold:#f5c96a;--cyan:#56d6df;--green:#45d49a;--red:#ff6b78;--muted:#8996aa;--text:#edf2fa}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 50% -20%,#23304a 0%,#101522 38%,var(--bg) 75%);font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text);padding:22px 14px 36px}
button,input{font:inherit}
.wrap{width:min(1080px,100%);margin:auto}
.top{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-bottom:24px}
.brand{display:flex;align-items:center;gap:12px}
.mark{width:48px;height:48px;border-radius:15px;display:grid;place-items:center;background:linear-gradient(145deg,#f5d27b,#b47b2e);color:#17120a;font-size:25px;box-shadow:0 8px 28px #d9a94b33}
.brand h1{font-size:clamp(18px,4vw,25px);margin:0;letter-spacing:.08em;font-weight:900}
.brand p{margin:4px 0 0;color:var(--muted);font-size:12px}
.status{display:flex;align-items:center;gap:8px;border:1px solid #285744;background:#10251f;color:#80e2b7;padding:9px 12px;border-radius:30px;font-size:12px;white-space:nowrap}
.dot{width:7px;height:7px;background:var(--green);border-radius:50%;box-shadow:0 0 12px var(--green)}
.hero{border:1px solid #35435a;border-radius:22px;padding:clamp(20px,4vw,32px);background:linear-gradient(120deg,#172235ed,#111724ed);box-shadow:0 18px 60px #0005;position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;width:220px;height:220px;border-radius:50%;right:-75px;top:-110px;background:#e9bb5830;filter:blur(5px)}
.eyebrow{color:var(--gold);font-size:11px;font-weight:800;letter-spacing:.18em;text-transform:uppercase}
.hero h2{font-size:clamp(23px,5vw,34px);margin:10px 0 8px;line-height:1.15}
.hero p{color:var(--muted);margin:0;max-width:620px;line-height:1.6;font-size:14px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0 25px}
.stat,.card{background:linear-gradient(145deg,#151d2b,#101622);border:1px solid var(--line);border-radius:17px}
.stat{padding:16px;min-width:0}
.stat small{display:block;color:var(--muted);font-size:11px;letter-spacing:.08em;text-transform:uppercase}
.stat strong{display:block;margin-top:8px;font-size:clamp(19px,4vw,25px);color:var(--gold);font-variant-numeric:tabular-nums}
.section-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:26px 2px 13px}
.section-head h3{font-size:15px;margin:0;letter-spacing:.04em}
.section-head span{color:var(--muted);font-size:11px}
.actions{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
@media(max-width:900px){.actions{grid-template-columns:repeat(2,1fr)}}
.action{padding:17px;text-align:left;border:1px solid var(--line);border-radius:16px;background:#131b29;color:var(--text);cursor:pointer;transition:.2s;min-width:0}
.action:hover{border-color:var(--gold);transform:translateY(-2px);background:#192438}
.action .ico{font-size:24px;display:block;margin-bottom:12px}
.action b{display:block;font-size:14px;margin-bottom:5px}
.action small{color:var(--muted);font-size:11px;line-height:1.45}
.lookup{display:flex;gap:9px;margin-top:14px}
.lookup input{flex:1;min-width:0;background:#0b111c;border:1px solid var(--line);border-radius:12px;padding:13px 14px;color:var(--text);outline:none}
.lookup input:focus{border-color:var(--cyan)}
.primary{border:0;border-radius:12px;padding:0 18px;background:linear-gradient(120deg,var(--gold),#d99442);color:#17120a;font-weight:900;cursor:pointer}
.result{display:none;margin-top:16px;border:1px solid var(--line);border-radius:17px;background:#0e1420;padding:17px}
.result.show{display:block}
.result-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px}
.result-head b{color:var(--gold)}
.result pre{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;max-height:420px;overflow:auto;color:#b9d7d2;font:12px/1.6 ui-monospace,monospace}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{border:1px solid var(--line);padding:7px 10px;border-radius:9px;background:#111b2a;color:var(--muted);font-size:11px}
.close{border:1px solid var(--line);background:transparent;color:var(--muted);border-radius:9px;padding:6px 10px;cursor:pointer}
.note{margin-top:24px;text-align:center;color:#748197;font-size:11px;line-height:1.7}
@media(max-width:650px){body{padding:15px 12px 28px}.top{align-items:flex-start}.status{font-size:10px;padding:8px}.stats{gap:8px}.stat{padding:12px}.actions{grid-template-columns:1fr}.action{display:grid;grid-template-columns:38px 1fr;column-gap:10px;align-items:center;padding:13px}.action .ico{grid-row:span 2;margin:0}.action b{margin:0}.lookup{flex-wrap:wrap}.lookup input{flex-basis:100%}.primary{min-height:43px;flex:1}}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand"><div class="mark">♠</div><div><h1>BCR INTELLIGENCE</h1><p>Baccarat analysis dashboard</p></div></div>
    <div class="status"><i class="dot"></i><span id="healthText">Đang kết nối</span></div>
  </header>

  <section class="hero">
    <div class="eyebrow">SMART ANALYTICS • BACCARAT</div>
    <h2>Phân tích bàn chơi<br>trong một giao diện.</h2>
    <p>Theo dõi dữ liệu Banker / Player, xem dự đoán và kiểm tra thống kê các bàn ngay trên dashboard.</p>
  </section>

  <section class="stats">
    <div class="stat"><small>⏱ Thời gian hoạt động</small><strong id="uptime">—</strong></div>
    <div class="stat"><small>🎰 Tổng số bàn</small><strong id="tables">—</strong></div>
    <div class="stat"><small>💾 Bộ nhớ đệm</small><strong id="cache">—</strong></div>
  </section>

  <div class="section-head"><h3>📊 TRUNG TÂM PHÂN TÍCH</h3><span>Dữ liệu cập nhật tự động</span></div>
  <section class="actions">
    <button class="action" onclick="openEndpoint('/api/dudoan','Dự đoán tất cả bàn')"><span class="ico">🎯</span><b>Dự đoán tất cả bàn</b><small>Banker / Player và độ tin cậy</small></button>
    <button class="action" onclick="openEndpoint('/api/thongke','Thống kê đúng / sai')"><span class="ico">📈</span><b>Thống kê đúng / sai</b><small>Tỉ lệ chính xác và chuỗi sai</small></button>
    <button class="action" onclick="openEndpoint('/tables','Danh sách bàn')"><span class="ico">🎲</span><b>Danh sách bàn</b><small>Mã bàn và lịch sử kết quả</small></button>
    <button class="action" onclick="showJsonLinks()"><span class="ico">🔗</span><b>Link JSON API</b><small>Lấy link thuần JSON để dùng</small></button>
  </section>

  <div class="section-head"><h3>🔎 TRA CỨU BÀN</h3><span>Nhập mã bàn để xem riêng</span></div>
  <div class="lookup">
    <input id="tableId" placeholder="Nhập mã bàn, ví dụ: 6 hoặc C12" autocomplete="off">
    <button class="primary" onclick="lookup('dudoan')">Dự đoán</button>
    <button class="primary" onclick="lookup('thongke')">Thống kê</button>
  </div>

  <section class="result" id="result">
    <div class="result-head"><b id="resultTitle">Kết quả</b><button class="close" onclick="closeResult()">Đóng ✕</button></div>
    <div class="pills" id="resultPills">
      <span class="pill">BANKER / PLAYER</span>
      <span class="pill">BCR ANALYTICS</span>
    </div>
    <div id="resultLinkBox" style="display:none;margin:10px 0 12px;gap:8px;flex-wrap:wrap;align-items:center">
      <input id="resultLink" readonly style="flex:1;min-width:200px;background:#0b111c;border:1px solid var(--line);border-radius:9px;padding:9px 12px;color:var(--cyan);font:12px/1.4 ui-monospace,monospace">
      <button class="primary" style="padding:9px 14px;font-size:12px" onclick="copyResultLink()">Copy link</button>
      <a id="resultOpen" target="_blank" class="primary" style="padding:9px 14px;font-size:12px;text-decoration:none;display:inline-flex;align-items:center">Mở JSON</a>
    </div>
    <pre id="resultBody">Đang tải...</pre>
  </section>
  <footer class="note">BCR INTELLIGENCE · Chỉ mang tính chất tham khảo, không đảm bảo kết quả.</footer>
</div>
<script>
const $ = id => document.getElementById(id);

function fmtUptime(s) {
  s = Math.floor(s || 0);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? h + 'h ' + m + 'm' : m + 'm ' + (s % 60) + 's';
}

function setStatus(ok, text) {
  const el = $('healthText');
  const box = el.parentElement;
  const dot = document.querySelector('.dot');
  el.textContent = text;
  if (ok) {
    box.style.borderColor = '#285744';
    box.style.background = '#10251f';
    box.style.color = '#80e2b7';
    if (dot) {
      dot.style.background = 'var(--green)';
      dot.style.boxShadow = '0 0 12px var(--green)';
    }
  } else {
    box.style.borderColor = '#7a3b3b';
    box.style.background = '#2a1515';
    box.style.color = '#ff8a8a';
    if (dot) {
      dot.style.background = 'var(--red)';
      dot.style.boxShadow = '0 0 12px var(--red)';
    }
  }
}

async function getJSON(url) {
  const r = await fetch(url, { headers: { 'Accept': 'application/json' } });
  let j;
  try { j = await r.json(); } catch (_) {
    throw Error('Máy chủ trả về dữ liệu không hợp lệ');
  }
  if (!r.ok || j.success === false) {
    throw Error(j.error || 'Không thể tải dữ liệu');
  }
  return j;
}

async function refreshStats() {
  let health = null;
  try {
    health = await getJSON('/health');
    $('uptime').textContent = fmtUptime(health.uptime);
    $('cache').textContent = health.cache_age == null ? '—' : health.cache_age + 's';
  } catch (e) {
    $('uptime').textContent = '—';
    $('cache').textContent = '—';
    setStatus(false, 'Đang gián đoạn');
    return;
  }

  // Thử lấy tables
  try {
    const t = await getJSON('/tables');
    $('tables').textContent = t.count ?? health.cached_tables ?? 0;
    setStatus(true, 'Hệ thống hoạt động');
  } catch (e) {
    $('tables').textContent = health.cached_tables ?? '—';
    // Vẫn hiện hoạt động nếu health ok
    setStatus(true, 'Hệ thống hoạt động');
  }
}

function showResult(title, data, apiUrl) {
  $('resultTitle').textContent = title;
  $('resultBody').textContent = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
  const linkBox = $('resultLinkBox');
  if (apiUrl) {
    const fullUrl = location.origin + apiUrl;
    $('resultLink').value = fullUrl;
    $('resultOpen').href = fullUrl;
    linkBox.style.display = 'flex';
  } else {
    linkBox.style.display = 'none';
  }
  $('result').classList.add('show');
  $('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function closeResult() {
  $('result').classList.remove('show');
}

function copyResultLink() {
  const input = $('resultLink');
  input.select();
  input.setSelectionRange(0, 99999);
  navigator.clipboard.writeText(input.value).then(() => {
    const btn = event.target;
    const old = btn.textContent;
    btn.textContent = 'Đã copy!';
    setTimeout(() => btn.textContent = old, 1500);
  }).catch(() => {
    document.execCommand('copy');
  });
}

async function openEndpoint(url, title) {
  showResult(title, { status: 'loading' }, url);
  try {
    const data = await getJSON(url);
    showResult(title, data, url);
  } catch (e) {
    showResult(title, { success: false, error: e.message }, url);
  }
}

function showJsonLinks() {
  const links = {
    "Dự đoán tất cả bàn": "/api/dudoan",
    "Thống kê đúng/sai": "/api/thongke",
    "Danh sách bàn": "/tables",
    "Health": "/health",
    "Predict (tốt nhất)": "/predict",
    "Backtest": "/backtest"
  };
  let text = "=== LINK JSON API ===\n\n";
  for (const [name, path] of Object.entries(links)) {
    text += name + ":\n" + location.origin + path + "\n\n";
  }
  text += "Ví dụ tra cứu 1 bàn:\n";
  text += location.origin + "/api/dudoan?table=6\n";
  text += location.origin + "/api/thongke?table=6\n";
  showResult("Link JSON API", text, null);
  $('resultLinkBox').style.display = 'none';
}

async function lookup(kind) {
  const id = $('tableId').value.trim();
  if (!id) {
    $('tableId').focus();
    return;
  }
  const path = kind === 'dudoan' ? '/api/dudoan?table=' : '/api/thongke?table=';
  const fullPath = path + encodeURIComponent(id);
  await openEndpoint(fullPath, (kind === 'dudoan' ? 'Dự đoán bàn ' : 'Thống kê bàn ') + id);
}

$('tableId').addEventListener('keydown', e => {
  if (e.key === 'Enter') lookup('dudoan');
});

refreshStats();
setInterval(refreshStats, 15000);
</script>
</body>
</html>
"""



# ═══════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def index():
    return Response(HOME_HTML, mimetype="text/html; charset=utf-8")


@app.route("/health", methods=["GET"])
def health():
    upstream_ok = bool(API_URL)
    return jsonify({
        "status": "ok" if upstream_ok else "degraded",
        "uptime": int(time.time() - _START_TIME),
        "cached_tables": len(_cache["data"]) if _cache["data"] else 0,
        "cache_age": int(time.time() - _cache["ts"]) if _cache["ts"] else None,
        "upstream_configured": upstream_ok,
    })


@app.route("/warmup", methods=["GET"])
def warmup():
    return jsonify({"status": "awake", "ts": int(time.time())})


@app.route("/tables", methods=["GET"])
def list_tables():
    tables, src = _fetch_tables()
    if tables is None:
        msg = "Không kết nối được upstream" if "error:" in str(src) else src
        return jsonify({"success": False, "error": msg}), 502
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


# ─── /api/dudoan ────────────────────────────────────────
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
        try: tables = tables[: max(1, int(limit_q))]
        except ValueError: pass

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

    return _json_response({"success": True, "source": src, "count": len(out), "data": out})


# ─── /api/thongke ───────────────────────────────────────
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
        try: tables = tables[: max(1, int(limit_q))]
        except ValueError: pass

    sort_by = request.args.get("sort", "acc").lower()

    stats = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        r = _thongke_for_seq(seq)
        if not r: continue
        correct, wrong, total, max_streak = r
        acc = correct / total * 100

        stats.append({
            "bàn":       t.get("table"),
            "đúng":      f"{correct} ✅",
            "sai":       f"{wrong} ❌",
            "tổng":      total,
            "tỉ_lệ":     f"{_round(acc)}%",
            "chuỗi_sai": max_streak
        })

    if sort_by == "total":
        stats.sort(key=lambda x: x["tổng"], reverse=True)
    else:
        stats.sort(key=lambda x: float(x["tỉ_lệ"].replace('%', '')), reverse=True)

    result = {
        "success": True,
        "source": src,
        "data": stats,
    }
    return _json_response(result)


# ─── /predict ───────────────────────────────────────────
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
    return _json_response({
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
        res = backtest(seq, window_size=int(body.get("window_size", WINDOW_SIZE)), warmup=int(body.get("warmup", 10)))
        if not res:
            return jsonify({"success": False, "error": "Không đủ dữ liệu"}), 400
        return _json_response({"success": True, **res})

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
        return _json_response({"success": True, "source": src, "table": match.get("table"), **res})

    results = []
    for t in tables:
        res = backtest(t.get("result", ""))
        if res:
            results.append({"table": t.get("table"), **res})
    results.sort(key=lambda x: x["accuracy"], reverse=True)

    if top_q:
        try: results = results[: max(1, int(top_q))]
        except ValueError: pass

    return _json_response({"success": True, "source": src, "count": len(results), "results": results})


# ═══════════════════════════════════════════════════════
# ENTRYPOINT
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting BCR API on port %d (upstream=%s)", port, API_URL)
    app.run(host="0.0.0.0", port=port, debug=False)
