# -*- coding: utf-8 -*-
"""
BCR Baccarat Predictor API — Production-ready cho Render
Endpoints:
  GET  /                  → info
  GET  /health            → health check cho Render
  GET  /warmup            → ping giữ service tỉnh (UptimeRobot)
  GET  /tables            → liệt kê bàn
  GET  /api/dudoan        → danh sách bàn + du_doan (BANKER/PLAYER)
  GET  /predict?table=C12 → dự đoán bàn cụ thể
  GET  /predict           → tự chọn bàn tốt nhất
  POST /predict           → body {"result":"BBPP..."}
  GET  /backtest?top=5    → top N bàn accuracy cao
  GET  /backtest?table=C12
  POST /backtest          → body {"result":"...", "warmup":10}
"""

import os
import time
import logging

import requests
from flask import Flask, request, jsonify

from predictor import SmartBCRPredictor, backtest

# ═══════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════
API_URL       = os.environ.get("BCR_UPSTREAM", "https://bcrsexy.onrender.com/api/baccarat")
WINDOW_SIZE   = int(os.environ.get("BCR_WINDOW", "15"))
CACHE_TTL     = int(os.environ.get("BCR_CACHE_TTL", "5"))
HTTP_TIMEOUT  = int(os.environ.get("BCR_HTTP_TIMEOUT", "20"))
HTTP_RETRIES  = int(os.environ.get("BCR_HTTP_RETRIES", "2"))
LOG_LEVEL     = os.environ.get("LOG_LEVEL", "INFO").upper()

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


# ─── CORS đơn giản ───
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


# ─── Xử lý lỗi toàn cục → trả JSON ───
@app.errorhandler(Exception)
def handle_error(e):
    code = getattr(e, "code", 500)
    if code is None or not isinstance(code, int):
        code = 500
    log.exception("Unhandled error: %s", e)
    return jsonify({"success": False, "error": str(e), "code": code}), code


# ═══════════════════════════════════════════════════════
# CACHE + FETCH UPSTREAM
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


def _seq(result_str):
    return [c for c in str(result_str).upper() if c in ("B", "P", "T")]


def _round(x, n=2):
    try:
        return round(float(x), n)
    except Exception:
        return x


def _predict_for_seq(seq, window_size=WINDOW_SIZE):
    """Replay lịch sử như bản CLI, trả về dict dự đoán cho ván kế tiếp."""
    warmup = min(10, len(seq) - 1) if len(seq) > 1 else 0
    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:warmup])
    for i in range(warmup, len(seq)):
        pred.predict()
        pred.add_result(seq[i])
    return pred.predict()


# ═══════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "name": "BCR Baccarat Predictor API",
        "version": "1.1.0",
        "upstream": API_URL,
        "window_size": WINDOW_SIZE,
        "cache_ttl": CACHE_TTL,
        "endpoints": {
            "GET  /health":              "Health check",
            "GET  /warmup":              "Ping giữ service tỉnh",
            "GET  /tables":              "Liệt kê bàn",
            "GET  /api/dudoan":          "Danh sách bàn + du_doan (BANKER/PLAYER)",
            "GET  /predict?table=C12":   "Dự đoán bàn cụ thể",
            "GET  /predict":             "Tự chọn bàn tốt nhất + dự đoán",
            "POST /predict":             "Body: {\"result\":\"BBPP...\"}",
            "GET  /backtest?table=C12":  "Backtest 1 bàn",
            "GET  /backtest?top=3":      "Top N bàn accuracy cao",
            "POST /backtest":            "Body: {\"result\":\"...\",\"warmup\":10}",
        },
    })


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
        try:
            tables = tables[: max(1, int(limit_q))]
        except ValueError:
            pass

    out = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        if len(seq) < 1:
            du_doan = None
            conf = prob_b = prob_p = None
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

    return jsonify({
        "success": True,
        "source": src,
        "count": len(out),
        "data": out,
    })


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
            match = next(
                (t for t in tables if str(t.get("table")).upper() == table_q.upper()),
                None,
            )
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


# ─── /backtest ──────────────────────────────────────────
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
        match = next(
            (t for t in tables if str(t.get("table")).upper() == table_q.upper()),
            None,
        )
        if not match:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404
        res = backtest(match.get("result", ""))
        if not res:
            return jsonify({"success": False, "error": "Bàn quá ngắn"}), 400
        return jsonify({
            "success": True,
            "source": src,
            "table": match.get("table"),
            **res,
        })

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

    return jsonify({
        "success": True,
        "source": src,
        "count": len(results),
        "results": results,
    })


# ═══════════════════════════════════════════════════════
# ENTRYPOINT
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting BCR API on port %d (upstream=%s)", port, API_URL)
    app.run(host="0.0.0.0", port=port, debug=False)