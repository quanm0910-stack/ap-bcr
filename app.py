# -*- coding: utf-8 -*-
"""
BCR Baccarat Predictor API — Neo-Brutalism Grid UI + Picture-in-Picture (PiP)
+ Thuật toán bắt hòa (BCR) — trường JSON "lot"
"""

import os
import time
import logging
import json
from datetime import datetime
from threading import Lock

import requests
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from predictor import SmartBCRPredictor, backtest  # noqa: F401

TABLES_URL = os.environ.get(
    "BCR_TABLES_URL",
    "https://bcrsexy.onrender.com/api/baccarat"
).strip()

WINDOW_SIZE = max(1, int(os.environ.get("BCR_WINDOW", "15")))
CACHE_TTL = max(1, int(os.environ.get("BCR_CACHE_TTL", "5")))
HTTP_TIMEOUT = max(5, int(os.environ.get("BCR_HTTP_TIMEOUT", "15")))
HTTP_RETRIES = max(1, int(os.environ.get("BCR_HTTP_RETRIES", "3")))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("bcr-api")

app = Flask(__name__)
CORS(app)
app.config["JSON_AS_ASCII"] = False
_START_TIME = time.time()

_lock = Lock()
_cache = {"data": None, "ts": 0.0}
_pushed_tables = {}  # noqa: F841


def _get_table_query():
    """Hỗ trợ cả ?table=c07 lẫn ?=c07"""
    val = request.args.get("table")
    if val is None or str(val).strip() == "":
        val = request.args.get("")
    return (val or "").strip()


def _build_hall_headers():
    return {
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
        "User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36",
        "Referer": "http://222.255.182.114:8080/",
        "Origin": "http://222.255.182.114:8080",
    }


def _extract_table_list(payload):
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if isinstance(data, list):
        return data
    return []


def _normalize_table_item(item):
    if not isinstance(item, dict):
        return None

    tbl = item.get("table")
    if tbl is None or str(tbl).strip() == "":
        return None

    status_raw = str(item.get("status", "")).lower().strip()
    if status_raw in ("maintenance", "offline", "closed", "disabled", "inactive"):
        return None

    raw_res = str(item.get("result", "")).upper()
    res_str = "".join([c for c in raw_res if c in ("B", "P", "T")])

    if not res_str:
        return None

    return {
        "table": str(tbl).strip(),
        "result": res_str,
        "shoeId": str(item.get("shoeId", "")),
        "round": str(item.get("round", "")),
        "status": "active",
        "updated_at": datetime.now().isoformat(),
    }


def _fetch_remote_tables(force=False):  # noqa: ARG001
    last_err = None
    headers = _build_hall_headers()

    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            r = requests.get(TABLES_URL, headers=headers, timeout=HTTP_TIMEOUT, verify=False)
            r.raise_for_status()

            js = r.json()
            raw_list = _extract_table_list(js)

            normalized = []
            for item in raw_list:
                norm = _normalize_table_item(item)
                if norm:
                    normalized.append(norm)

            return normalized, None
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            log.warning(f"Lỗi fetch API (lần {attempt}/{HTTP_RETRIES}): {last_err}")
            if attempt < HTTP_RETRIES:
                time.sleep(1)

    return None, last_err


def _fetch_tables(force: bool = False):
    now = time.time()
    with _lock:
        cached_valid = (not force) and (_cache["data"] is not None) and ((now - _cache["ts"]) < CACHE_TTL)
        cached_data = list(_cache["data"]) if _cache["data"] is not None else None
        cached_ts = _cache["ts"]

    if cached_valid:
        return cached_data, "cache"

    normalized, err = _fetch_remote_tables(force=force)
    if normalized is not None:
        with _lock:
            _cache["data"] = normalized
            _cache["ts"] = now
        return normalized, "fresh"

    if cached_data is not None and cached_ts > 0:
        log.warning(f"Dùng cache cũ do lỗi API: {err}")
        return cached_data, "stale"

    return None, f"error: {err}"


def _seq(s):
    if isinstance(s, (list, tuple)):
        return [str(c).upper() for c in s if str(c).upper() in ("B", "P", "T")]
    return [c for c in str(s or "").upper() if c in ("B", "P", "T")]


def _round(x, n=2):
    try:
        return round(float(x), n)
    except Exception:
        return x


def _lot_payload(tie_warning):
    """Chuẩn hoá tie_warning thành payload JSON gọn cho client."""
    if not tie_warning:
        return None
    conf = int(tie_warning.get("confidence", 0))
    return {
        "code": tie_warning.get("code"),
        "confidence": conf,
        "reason": tie_warning.get("reason", ""),
        "signals": tie_warning.get("signals", []),
        "goi_y": f"Lót Hòa {conf}%",
    }


def _predict_for_seq(seq, window_size=WINDOW_SIZE):
    if not seq:
        return None
    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:1])
    for i in range(1, len(seq)):
        pred.predict()
        pred.add_result(seq[i])
    return pred.predict()


def _thongke_for_seq(seq, window_size=WINDOW_SIZE):
    if len(seq) < 2:
        return None
    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:1])
    correct = wrong = total = streak = max_streak = 0
    for i in range(1, len(seq)):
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
    return correct, wrong, total, max_streak


def _history_for_seq(seq, window_size=WINDOW_SIZE):
    if not seq:
        return {
            "total_hands": 0, "evaluated_hands": 0, "correct": 0, "wrong": 0,
            "accuracy": 0, "banker_hits": 0, "banker_total": 0,
            "max_win_streak": 0, "max_lose_streak": 0, "recent_14": [],
            "full_seq": [], "next_prediction": None, "hands": [],
            "lot": None,
        }

    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:1])

    hands = []
    correct_count = wrong_count = total_eval = 0
    win_streak = max_win_streak = lose_streak = max_lose_streak = 0
    banker_pred_count = banker_hit_count = 0

    for i in range(1, len(seq)):
        out = pred.predict()
        actual = seq[i]
        rec = out["rec"]

        if rec == "B":
            banker_pred_count += 1
            if actual == "B":
                banker_hit_count += 1

        if actual == "T":
            is_correct = None
        else:
            total_eval += 1
            is_correct = (rec == actual)
            if is_correct:
                correct_count += 1
                win_streak += 1
                lose_streak = 0
                if win_streak > max_win_streak:
                    max_win_streak = win_streak
            else:
                wrong_count += 1
                lose_streak += 1
                win_streak = 0
                if lose_streak > max_lose_streak:
                    max_lose_streak = lose_streak

        hands.append({
            "van": i + 1,
            "du_doan": "BANKER" if rec == "B" else "PLAYER",
            "du_doan_code": rec,
            "ket_qua": "BANKER" if actual == "B" else ("PLAYER" if actual == "P" else "TIE"),
            "ket_qua_code": actual,
            "dung": is_correct,
            "conf": _round(out["conf"] * 100),
            "probB": _round(out["probB"] * 100),
            "probP": _round(out["probP"] * 100),
            "lot": _lot_payload(out.get("tie")),
        })
        pred.add_result(actual)

    next_pred = pred.predict()
    hands.reverse()

    next_pred_obj = None
    if next_pred:
        next_pred_obj = {
            "du_doan": "BANKER" if next_pred["rec"] == "B" else "PLAYER",
            "code": next_pred["rec"],
            "conf": _round(next_pred["conf"] * 100),
            "probB": _round(next_pred["probB"] * 100),
            "probP": _round(next_pred["probP"] * 100),
            "lot": _lot_payload(next_pred.get("tie")),
        }

    return {
        "total_hands": len(seq), "evaluated_hands": total_eval,
        "correct": correct_count, "wrong": wrong_count,
        "accuracy": _round((correct_count / total_eval * 100) if total_eval else 0, 1),
        "banker_hits": banker_hit_count, "banker_total": banker_pred_count,
        "max_win_streak": max_win_streak, "max_lose_streak": max_lose_streak,
        "recent_14": seq[-14:], "full_seq": seq,
        "next_prediction": next_pred_obj,
        "hands": hands,
        "lot": _lot_payload(next_pred.get("tie")) if next_pred else None,
    }


def _json_response(data, status=200):
    return Response(
        json.dumps(data, ensure_ascii=False), status=status, mimetype="application/json",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-transform, no-cache"},
    )


# Giao diện HTML Neo-Brutalism + Picture-in-Picture (PiP)
HOME_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="google" content="notranslate">
<meta name="theme-color" content="#f4f1ea">
<title>Baccarat Sexy • Neo-Brutalism & PiP</title>
<style>
:root{
  --bg:#f4f1ea;
  --card:#ffffff;
  --ink:#0d0d0d;
  --muted:#4b5563;
  --yellow:#ffde59;
  --blue:#2563eb;
  --blue-hover:#1d4ed8;
  --green:#16a34a;
  --green-bright:#22c55e;
  --green-bg:#dcfce7;
  --red:#dc2626;
  --pink-player:#ff4d79;
  --red-bg:#fee2e2;
  --grid-line:#cbd5e1;
  --border:3px solid #0d0d0d;
  --border-sm:2px solid #0d0d0d;
  --shadow:5px 5px 0px #0d0d0d;
  --shadow-sm:3px 3px 0px #0d0d0d;
}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
body{
  margin:0;
  min-height:100vh;
  background-color:var(--bg);
  background-image:radial-gradient(#0d0d0d 1px, transparent 1px);
  background-size:20px 20px;
  font-family:'Space Grotesk', Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color:var(--ink);
  padding:16px 14px 48px;
}
button,input,select{font:inherit;color:inherit}

.wrap{width:min(1140px,100%);margin:auto}

/* HEADER BANNER */
.top-banner{
  background:var(--card);
  border:var(--border);
  box-shadow:var(--shadow);
  padding:14px 18px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:14px;
  flex-wrap:wrap;
  margin-bottom:16px;
}
.banner-left{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.btn-tool{
  background:var(--yellow);
  border:var(--border-sm);
  box-shadow:var(--shadow-sm);
  padding:8px 13px;
  font-weight:900;
  font-size:12.5px;
  cursor:pointer;
  display:inline-flex;
  align-items:center;
  gap:6px;
  text-transform:uppercase;
  transition:transform .1s, box-shadow .1s;
}
.btn-tool:active{transform:translate(2px,2px);box-shadow:1px 1px 0 #0d0d0d}
.btn-pip-main{
  background:#ff4d79;
  color:#fff;
  border:var(--border-sm);
  box-shadow:var(--shadow-sm);
  padding:8px 13px;
  font-weight:900;
  font-size:12.5px;
  cursor:pointer;
  display:inline-flex;
  align-items:center;
  gap:6px;
  text-transform:uppercase;
  transition:transform .1s, box-shadow .1s;
}
.btn-pip-main:active{transform:translate(2px,2px);box-shadow:1px 1px 0 #0d0d0d}

.brand-box{display:flex;align-items:center;gap:12px}
.brand-icon{
  width:46px;height:46px;
  background:#ff5757;
  border:var(--border-sm);
  box-shadow:var(--shadow-sm);
  display:grid;place-items:center;
  font-size:22px;font-weight:900;color:#fff;
}
.brand-title h1{
  margin:0;
  font-size:clamp(20px,3.5vw,26px);
  font-weight:900;
  letter-spacing:-0.02em;
  text-transform:uppercase;
}
.brand-title p{
  margin:3px 0 0;
  font-size:12.5px;
  font-weight:600;
  color:var(--muted);
}

.banner-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.sys-badge{
  background:var(--green-bg);
  border:var(--border-sm);
  padding:6px 11px;
  font-size:12px;
  font-weight:800;
  display:inline-flex;
  align-items:center;
  gap:6px;
}
.sys-dot{width:8px;height:8px;background:var(--green);border:1.5px solid #0d0d0d}

/* FILTER BAR */
.filter-bar{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:12px;
  flex-wrap:wrap;
  margin-bottom:10px;
}
.filter-pills{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.pill-btn{
  background:var(--card);
  border:var(--border-sm);
  box-shadow:var(--shadow-sm);
  padding:7px 14px;
  font-size:13px;
  font-weight:800;
  cursor:pointer;
  transition:transform .1s, box-shadow .1s;
}
.pill-btn.active{
  background:var(--ink);
  color:var(--yellow);
}
.pill-btn:active{transform:translate(2px,2px);box-shadow:1px 1px 0 #0d0d0d}

.search-box{
  display:flex;
  align-items:center;
  gap:8px;
  flex:1;
  max-width:300px;
  min-width:210px;
}
.search-box input{
  width:100%;
  background:var(--card);
  border:var(--border-sm);
  box-shadow:var(--shadow-sm);
  padding:8px 12px;
  font-size:13px;
  font-weight:700;
  outline:none;
}
.search-box input:focus{background:#fffbeb}

.count-bar{
  display:flex;
  align-items:center;
  justify-content:space-between;
  margin-bottom:12px;
  font-size:13px;
  font-weight:900;
  text-transform:uppercase;
}

/* CARDS GRID */
.cards-grid{
  display:grid;
  grid-template-columns:repeat(2, 1fr);
  gap:18px;
}
@media(max-width:820px){
  .cards-grid{grid-template-columns:1fr}
}

.t-card{
  background:var(--card);
  border:var(--border);
  box-shadow:var(--shadow);
  display:flex;
  flex-direction:column;
  overflow:hidden;
}

/* CARD HEADER */
.t-card-head{
  background:#f8fafc;
  border-bottom:var(--border);
  padding:10px 12px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
}
.t-name{
  font-size:15px;
  font-weight:900;
  display:flex;
  align-items:center;
  gap:7px;
  text-transform:uppercase;
}
.t-diamond{
  display:inline-block;
  width:10px;height:10px;
  background:var(--blue);
  border:1.5px solid #0d0d0d;
  transform:rotate(45deg);
}
.head-actions{display:flex;align-items:center;gap:6px}
.live-tag{
  background:var(--green-bg);
  border:var(--border-sm);
  padding:3px 8px;
  font-size:11px;
  font-weight:900;
  color:#065f46;
  display:inline-flex;
  align-items:center;
  gap:5px;
}
.live-tag i{
  width:7px;height:7px;
  background:var(--green);
  border-radius:50%;
  display:inline-block;
}
.btn-card-pip{
  background:var(--yellow);
  border:var(--border-sm);
  padding:3px 8px;
  font-size:11px;
  font-weight:900;
  cursor:pointer;
  text-transform:uppercase;
}
.btn-card-pip:hover{background:#fde047}

/* ROADMAP SECTION */
.road-area{
  padding:10px 12px 8px;
  background:#ffffff;
  border-bottom:var(--border);
}
.road-scroll{
  overflow-x:auto;
  border:var(--border-sm);
  background:#ffffff;
}
.road-scroll::-webkit-scrollbar{height:6px}
.road-scroll::-webkit-scrollbar-thumb{background:#0d0d0d}

.big-road{
  display:grid;
  grid-template-rows:repeat(6, 23px);
  grid-auto-flow:column;
  grid-auto-columns:23px;
  width:max-content;
  min-width:100%;
  background:#fff;
}
.br-cell{
  width:23px;height:23px;
  border-right:1px solid var(--grid-line);
  border-bottom:1px solid var(--grid-line);
  display:grid;
  place-items:center;
}
.br-cell:nth-child(6n){border-bottom:none}

.bead-ring{
  width:17px;height:17px;
  border-radius:50%;
  border:2px solid #0d0d0d;
  display:grid;
  place-items:center;
  font-size:9.5px;
  font-weight:900;
  line-height:1;
  background:#fff;
}
.bead-ring.P{border-color:var(--blue);color:var(--blue);background:#eff6ff}
.bead-ring.B{border-color:var(--red);color:var(--red);background:#fef2f2}
.bead-ring.T{border-color:var(--green);color:var(--green);background:#f0fdf4}
.bead-ring.latest{
  box-shadow:0 0 0 2px #0d0d0d;
  transform:scale(1.06);
}

.road-legend{
  display:flex;
  align-items:center;
  justify-content:space-between;
  flex-wrap:wrap;
  gap:8px;
  margin-top:8px;
  font-size:11.5px;
  font-weight:800;
}
.leg-items{display:flex;align-items:center;gap:12px}
.leg-item{display:inline-flex;align-items:center;gap:4px}
.leg-dot{
  width:15px;height:15px;border-radius:50%;
  border:2px solid;display:grid;place-items:center;
  font-size:8.5px;font-weight:900;
}
.leg-dot.P{border-color:var(--blue);color:var(--blue)}
.leg-dot.B{border-color:var(--red);color:var(--red)}
.leg-dot.T{border-color:var(--green);color:var(--green)}

.shoe-meta{
  color:var(--muted);
  font-size:11px;
  font-weight:800;
}

/* ACCURACY & WIN/LOSS BARS SECTION */
.stats-area{
  padding:12px 14px;
  background:#fffdf7;
  display:grid;
  grid-template-columns:108px 1fr;
  gap:14px;
  align-items:center;
}
.acc-big{
  border-right:var(--border-sm);
  padding-right:10px;
}
.acc-big strong{
  display:block;
  font-size:27px;
  font-weight:900;
  line-height:1.05;
  letter-spacing:-0.03em;
}
.acc-big small{
  display:block;
  margin-top:4px;
  font-size:11.5px;
  font-weight:800;
  color:var(--muted);
}

.bars-col{display:flex;flex-direction:column;gap:6px}
.bar-row{
  display:grid;
  grid-template-columns:44px 1fr 24px;
  align-items:center;
  gap:8px;
  font-size:11.5px;
  font-weight:800;
}
.bar-track{
  height:9px;
  background:#e5e7eb;
  border:1.5px solid #0d0d0d;
  overflow:hidden;
}
.bar-fill{height:100%}
.bar-fill.win{background:var(--green)}
.bar-fill.lose{background:var(--red)}
.bar-fill.tie{background:var(--yellow)}
.bar-num{text-align:right;font-weight:900}

.card-subfoot{
  display:flex;
  align-items:center;
  justify-content:space-between;
  margin-top:4px;
  padding-top:5px;
  border-top:1.5px dashed #cbd5e1;
  font-size:11px;
  font-weight:800;
  color:var(--muted);
}
.next-chip{
  padding:2px 7px;
  border:1.5px solid #0d0d0d;
  font-weight:900;
  font-size:10.5px;
  color:#fff;
}
.next-chip.B{background:var(--red)}
.next-chip.P{background:var(--blue)}

/* Badge lót Hòa (card + modal) */
.tie-chip{
  padding:2px 7px;
  border:1.5px solid #0d0d0d;
  font-weight:900;
  font-size:10.5px;
  background:#ffde59;
  color:#0d0d0d;
  box-shadow:1px 1px 0 #0d0d0d;
  display:inline-flex;
  align-items:center;
  gap:4px;
  white-space:nowrap;
}

/* CARD FOOTER BUTTONS */
.card-footer-btns{
  display:grid;
  grid-template-columns:1fr auto;
  border-top:var(--border);
}
.btn-enter{
  background:var(--blue);
  color:#ffffff;
  border:none;
  padding:11px;
  font-size:13.5px;
  font-weight:900;
  cursor:pointer;
  transition:background .12s;
}
.btn-enter:hover{background:var(--blue-hover)}
.btn-pip-card{
  background:var(--yellow);
  color:var(--ink);
  border:none;
  border-left:var(--border);
  padding:0 16px;
  font-size:13px;
  font-weight:900;
  cursor:pointer;
}
.btn-pip-card:hover{background:#fde047}

/* FLOATING IN-APP PIP WIDGET */
.pip-float{
  position:fixed;
  left:16px;
  bottom:20px;
  width:255px;
  background:#ffffff;
  border:3px solid #0d0d0d;
  box-shadow:6px 6px 0px #0d0d0d;
  z-index:1200;
  display:none;
  user-select:none;
  touch-action:none;
}
.pip-float.show{display:block}
.pip-top-bar{
  background:#ffde59;
  border-bottom:3px solid #0d0d0d;
  padding:7px 10px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  cursor:grab;
}
.pip-top-bar:active{cursor:grabbing}
.pip-tbl-name{
  font-size:15px;
  font-weight:900;
  color:#0d0d0d;
  letter-spacing:0.02em;
}
.pip-top-right{display:flex;align-items:center;gap:6px}
.pip-live-badge{
  background:#22c55e;
  border:2px solid #0d0d0d;
  padding:2px 8px;
  font-size:11px;
  font-weight:900;
  color:#0d0d0d;
}
.pip-close-x{
  background:#fff;
  border:2px solid #0d0d0d;
  width:22px;height:22px;
  display:grid;place-items:center;
  font-size:11px;font-weight:900;
  cursor:pointer;
}
.pip-body{
  padding:12px 14px 14px;
  text-align:center;
  background:#ffffff;
}
.pip-round{
  font-size:14px;
  font-weight:900;
  color:#0d0d0d;
  margin-bottom:8px;
}
.pip-pred-box{
  width:100%;
  padding:12px 10px;
  border:3px solid #0d0d0d;
  font-size:26px;
  font-weight:900;
  color:#ffffff;
  letter-spacing:0.01em;
  text-shadow:1px 1px 0 #0d0d0d;
}
.pip-pred-box.P{background:#ff4d79}
.pip-pred-box.B{background:#ef4444}
.pip-pred-box.WAIT{background:#6b7280;font-size:18px}

/* Hộp lót Hòa trong PiP nổi */
.pip-lot-box{
  margin-top:8px;
  padding:7px 10px;
  background:#ffde59;
  border:2.5px solid #0d0d0d;
  box-shadow:3px 3px 0 #0d0d0d;
  display:none;
  flex-direction:column;
  align-items:center;
  gap:2px;
}
.pip-lot-box.show{display:flex}
.pip-lot-title{
  font-size:11px;
  font-weight:900;
  color:#0d0d0d;
  letter-spacing:0.03em;
}
.pip-lot-main{
  font-size:17px;
  font-weight:900;
  color:#0d0d0d;
  line-height:1.1;
}
.pip-lot-reason{
  font-size:10.5px;
  font-weight:700;
  color:#854d0e;
  font-style:italic;
}

.pip-sub-controls{
  margin-top:9px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:6px;
}
.pip-select{
  flex:1;
  background:#f8fafc;
  border:2px solid #0d0d0d;
  padding:4px 6px;
  font-size:11.5px;
  font-weight:900;
  outline:none;
}
.pip-os-btn{
  background:#2563eb;
  color:#fff;
  border:2px solid #0d0d0d;
  padding:4px 8px;
  font-size:11px;
  font-weight:900;
  cursor:pointer;
  white-space:nowrap;
}

/* MODAL */
.modal-backdrop{
  position:fixed;inset:0;
  background:rgba(13,13,13,.65);
  display:none;
  align-items:center;
  justify-content:center;
  padding:14px;
  z-index:1100;
}
.modal-backdrop.open{display:flex}
.modal-box{
  width:min(680px,100%);
  max-height:90vh;
  background:var(--card);
  border:var(--border);
  box-shadow:8px 8px 0 #0d0d0d;
  display:flex;
  flex-direction:column;
  overflow:hidden;
}
.modal-head{
  background:var(--yellow);
  border-bottom:var(--border);
  padding:12px 16px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
}
.modal-head h3{margin:0;font-size:16px;font-weight:900;text-transform:uppercase}
.btn-close{
  background:#fff;
  border:var(--border-sm);
  box-shadow:2px 2px 0 #0d0d0d;
  padding:4px 10px;
  font-weight:900;
  cursor:pointer;
}
.modal-body{
  padding:14px 16px;
  overflow-y:auto;
}
.modal-summary{
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:8px;
  margin-bottom:12px;
}
.ms-item{
  background:#f8fafc;
  border:var(--border-sm);
  padding:8px 10px;
}
.ms-item small{display:block;font-size:10.5px;font-weight:800;color:var(--muted)}
.ms-item strong{font-size:15px;font-weight:900}

.hist-table{
  width:100%;
  border-collapse:collapse;
  border:var(--border-sm);
  font-size:12.5px;
}
.hist-table th{
  background:#0d0d0d;
  color:#fff;
  padding:8px;
  text-align:left;
  font-weight:800;
}
.hist-table td{
  padding:7px 8px;
  border-bottom:1.5px solid #e2e8f0;
  font-weight:700;
}
.tag-side{
  display:inline-block;
  padding:2px 8px;
  border:1.5px solid #0d0d0d;
  font-weight:900;
  font-size:11px;
  color:#fff;
}
.tag-side.B{background:var(--red)}
.tag-side.P{background:var(--blue)}
.tag-side.T{background:var(--green)}

.tools-grid{
  display:grid;
  grid-template-columns:1fr 1fr;
  gap:10px;
  margin-bottom:12px;
}
@media(max-width:520px){.tools-grid{grid-template-columns:1fr}}
.tool-action{
  background:#fff;
  border:var(--border-sm);
  box-shadow:var(--shadow-sm);
  padding:10px 12px;
  text-align:left;
  cursor:pointer;
  font-weight:800;
}
.tool-action:hover{background:#fefce8}
.json-pre{
  background:#0d0d0d;
  color:#a7f3d0;
  padding:10px;
  font-family:ui-monospace,monospace;
  font-size:11.5px;
  max-height:280px;
  overflow:auto;
  border:var(--border-sm);
  white-space:pre-wrap;
  word-break:break-all;
}
</style>
</head>
<body>
<div class="wrap">
  <!-- TOP BANNER -->
  <header class="top-banner">
    <div class="banner-left">
      <button class="btn-tool" onclick="openToolsModal()">← Kho công cụ</button>
      <div class="brand-box">
        <div class="brand-icon">♠</div>
        <div class="brand-title">
          <h1>Baccarat Sexy</h1>
          <p>Chỉ hiển thị bàn đang hoạt động có lịch sử · Xếp theo tỷ lệ đúng.</p>
        </div>
      </div>
    </div>
    <div class="banner-right">
      <button class="btn-pip-main" onclick="openPiPForTable()">📺 Bật PiP</button>
      <div class="sys-badge"><span class="sys-dot" id="sysDot"></span><span id="sysText">Đang tải...</span></div>
      <button class="btn-tool" style="background:#fff" onclick="loadAllTables(true)">↻ Làm mới</button>
    </div>
  </header>

  <!-- FILTER & SEARCH -->
  <div class="filter-bar">
    <div class="filter-pills" id="filterPills">
      <button class="pill-btn active" data-filter="ALL" onclick="setFilter('ALL', this)">Tất cả</button>
      <button class="pill-btn" data-filter="NUM" onclick="setFilter('NUM', this)">01–15</button>
      <button class="pill-btn" data-filter="C1" onclick="setFilter('C1', this)">C01–C10</button>
      <button class="pill-btn" data-filter="C2" onclick="setFilter('C2', this)">C11–C22</button>
    </div>
    <div class="search-box">
      <input id="searchInput" type="text" placeholder="Tìm theo số bàn (vd: c09, 13)..." oninput="renderGrid()">
    </div>
  </div>

  <div class="count-bar">
    <span id="tableCountText">0 bàn hoạt động</span>
    <span id="uptimeText" style="color:var(--muted);font-size:11.5px"></span>
  </div>

  <!-- MAIN CARDS GRID -->
  <main class="cards-grid" id="cardsGrid">
    <div style="grid-column:1/-1;background:#fff;border:3px solid #0d0d0d;padding:24px;text-align:center;font-weight:800">
      Đang tải danh sách bàn có lịch sử...
    </div>
  </main>
</div>

<!-- FLOATING IN-APP PIP WIDGET -->
<div class="pip-float" id="pipFloatWidget">
  <div class="pip-top-bar" id="pipDragHandle">
    <span class="pip-tbl-name" id="pipTblTitle">C09</span>
    <div class="pip-top-right">
      <span class="pip-live-badge">Trực tiếp</span>
      <button class="pip-close-x" onclick="closeInAppPiP()" title="Đóng PiP">✕</button>
    </div>
  </div>
  <div class="pip-body">
    <div class="pip-round" id="pipRoundText">Phiên 1</div>
    <div class="pip-pred-box P" id="pipPredBox">Player</div>

    <!-- Hộp lót Hòa (hiện khi có tín hiệu) -->
    <div class="pip-lot-box" id="pipLotBox">
      <div class="pip-lot-title">🟡 TÍN HIỆU LÓT HÒA</div>
      <div class="pip-lot-main" id="pipLotMain">20%</div>
      <div class="pip-lot-reason" id="pipLotReason">Cầu 123</div>
    </div>

    <div class="pip-sub-controls">
      <select class="pip-select" id="pipTableSelect" onchange="switchPiPTable(this.value)"></select>
      <button class="pip-os-btn" onclick="launchNativeSystemPiP()" title="Thu nhỏ ra ngoài màn hình điện thoại">Nổi ngoài app ↗</button>
    </div>
  </div>
</div>

<!-- Canvas + Video (không dùng display:none để iOS Safari cho phép bật PiP) -->
<canvas id="pipCanvas" width="480" height="340" style="position:fixed;left:-9999px;top:-9999px;width:240px;height:170px;pointer-events:none"></canvas>
<video id="pipVideo" muted playsinline autoplay webkit-playsinline style="position:fixed;right:2px;bottom:2px;width:2px;height:2px;opacity:0.01;pointer-events:none;z-index:-1"></video>

<!-- MODAL CHI TIẾT BÀN -->
<div class="modal-backdrop" id="detailModal" onclick="if(event.target===this)closeDetailModal()">
  <div class="modal-box">
    <div class="modal-head">
      <h3 id="modalTableTitle">Chi tiết bàn</h3>
      <div style="display:flex;gap:8px">
        <button class="btn-close" style="background:#ff4d79;color:#fff" id="modalPipBtn">📺 Bật PiP bàn này</button>
        <button class="btn-close" onclick="closeDetailModal()">ĐÓNG ✕</button>
      </div>
    </div>
    <div class="modal-body" id="modalTableBody"></div>
  </div>
</div>

<!-- MODAL KHO CÔNG CỤ API -->
<div class="modal-backdrop" id="toolsModal" onclick="if(event.target===this)closeToolsModal()">
  <div class="modal-box">
    <div class="modal-head">
      <h3>Kho công cụ & API Endpoints</h3>
      <button class="btn-close" onclick="closeToolsModal()">ĐÓNG ✕</button>
    </div>
    <div class="modal-body">
      <div class="tools-grid">
        <button class="tool-action" onclick="fetchApiPreview('/api/dudoan')">🎯 GET /api/dudoan<br><small style="color:#4b5563">Dự đoán các bàn hoạt động</small></button>
        <button class="tool-action" onclick="fetchApiPreview('/api/thongke')">📈 GET /api/thongke<br><small style="color:#4b5563">Thống kê đúng / sai</small></button>
        <button class="tool-action" onclick="fetchApiPreview('/tables')">🎲 GET /tables<br><small style="color:#4b5563">Danh sách bàn có lịch sử</small></button>
        <button class="tool-action" onclick="fetchApiPreview('/health')">💚 GET /health<br><small style="color:#4b5563">Trạng thái server & cache</small></button>
      </div>
      <div class="json-pre" id="apiJsonPreview">Chọn một endpoint phía trên để kiểm tra dữ liệu JSON trực tiếp...</div>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let allTablesData = [];
let activeFilter = 'ALL';
let pipTableId = '';
let pipCanvasInterval = null;
let docPipWin = null;

function fmtAcc(num) {
  const n = Number(num || 0);
  return Number.isInteger(n) ? `${n}%` : `${n.toFixed(1).replace('.', ',')}%`;
}

function buildBigRoadMatrix(seq) {
  const rows = 6;
  const cols = 28;
  const grid = Array.from({ length: rows }, () => Array(cols).fill(null));
  if (!seq || !seq.length) return grid;

  const items = seq.slice(-60);
  let col = 0;
  let row = 0;
  let lastSide = null;
  let streakStartCol = 0;

  for (let i = 0; i < items.length; i++) {
    const ch = items[i];
    const isLast = (i === items.length - 1);

    if (i === 0) {
      grid[0][0] = { code: ch, isLast };
      lastSide = (ch === 'T') ? null : ch;
      streakStartCol = 0;
      continue;
    }

    if (ch === 'T') {
      if (row + 1 < rows && !grid[row + 1][col]) {
        row++;
      } else {
        col++;
        if (col >= cols) break;
      }
      grid[row][col] = { code: 'T', isLast };
      continue;
    }

    if (lastSide === null) {
      lastSide = ch;
      if (row + 1 < rows && !grid[row + 1][col]) {
        row++;
      } else {
        col++;
        row = 0;
      }
      if (col >= cols) break;
      grid[row][col] = { code: ch, isLast };
      continue;
    }

    if (ch === lastSide) {
      if (row + 1 < rows && !grid[row + 1][col]) {
        row++;
      } else {
        col++;
      }
    } else {
      streakStartCol++;
      col = streakStartCol;
      row = 0;
      while (col < cols && grid[0][col] !== null) {
        col++;
        streakStartCol = col;
      }
      lastSide = ch;
    }

    if (col >= cols) break;
    grid[row][col] = { code: ch, isLast };
  }

  return grid;
}

function renderRoadHTML(seq) {
  const matrix = buildBigRoadMatrix(seq);
  const cols = matrix[0].length;
  let html = '';
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < 6; r++) {
      const cell = matrix[r][c];
      if (cell) {
        const label = cell.code === 'T' ? 'H' : cell.code;
        html += `<div class="br-cell"><span class="bead-ring ${cell.code} ${cell.isLast ? 'latest' : ''}">${label}</span></div>`;
      } else {
        html += `<div class="br-cell"></div>`;
      }
    }
  }
  return html;
}

function matchFilter(tableName) {
  const up = String(tableName || '').toUpperCase();
  if (activeFilter === 'ALL') return true;
  if (activeFilter === 'NUM') return /^\d+$/.test(up);
  if (activeFilter === 'C1') {
    const m = up.match(/^C0?(\d+)$/);
    return m && Number(m[1]) >= 1 && Number(m[1]) <= 10;
  }
  if (activeFilter === 'C2') {
    const m = up.match(/^C0?(\d+)$/);
    return m && Number(m[1]) >= 11 && Number(m[1]) <= 22;
  }
  return true;
}

function setFilter(f, btn) {
  activeFilter = f;
  document.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderGrid();
}

function renderGrid() {
  const q = ($('searchInput').value || '').trim().toUpperCase();
  const filtered = allTablesData.filter(item => {
    if (!item.seq || item.seq.length === 0) return false;
    if (!matchFilter(item.table)) return false;
    if (q && !String(item.table).toUpperCase().includes(q)) return false;
    return true;
  });

  $('tableCountText').textContent = `${filtered.length} bàn hoạt động`;

  if (!filtered.length) {
    $('cardsGrid').innerHTML = `
      <div style="grid-column:1/-1;background:#fff;border:3px solid #0d0d0d;padding:24px;text-align:center;font-weight:800">
        Không có bàn hoạt động nào khớp với bộ lọc hiện tại.
      </div>`;
    return;
  }

  $('cardsGrid').innerHTML = filtered.map(t => {
    const tblLower = String(t.table).toLowerCase();
    const tblUpper = String(t.table).toUpperCase();
    const roadHtml = renderRoadHTML(t.seq);

    const winCnt = t.correct;
    const loseCnt = t.wrong;
    const tieCnt = t.ties;
    const totalSignals = t.evaluated + tieCnt;
    const maxBar = Math.max(1, totalSignals);

    const winPct = Math.round((winCnt / maxBar) * 100);
    const losePct = Math.round((loseCnt / maxBar) * 100);
    const tiePct = Math.round((tieCnt / maxBar) * 100);

    const np = t.next_prediction;
    const nextBadge = np
      ? `<span class="next-chip ${np.code}">Tay tới: ${np.code === 'B' ? 'BANKER' : 'PLAYER'} ${np.conf}%</span>`
      : `<span style="font-size:10.5px">Chờ tín hiệu</span>`;

    const lotBadge = t.lot
      ? `<span class="tie-chip" title="${t.lot.reason}">🟡 Lót Hòa ${t.lot.confidence}%</span>`
      : '';

    return `
      <article class="t-card">
        <div class="t-card-head">
          <div class="t-name">
            <span class="t-diamond"></span>
            <span>Sexy · Bàn ${tblUpper}</span>
          </div>
          <div class="head-actions">
            <div class="live-tag"><i></i> Đang cập nhật</div>
          </div>
        </div>

        <div class="road-area">
          <div class="road-scroll">
            <div class="big-road">${roadHtml}</div>
          </div>
          <div class="road-legend">
            <div class="leg-items">
              <span class="leg-item"><span class="leg-dot P">P</span> Player (${t.countP})</span>
              <span class="leg-item"><span class="leg-dot B">B</span> Banker (${t.countB})</span>
              <span class="leg-item"><span class="leg-dot T">H</span> Hòa (${tieCnt})</span>
            </div>
            <div class="shoe-meta">
              ${t.shoeId ? `Shoe #${t.shoeId} · ` : ''}Ván #${t.totalHands}
            </div>
          </div>
        </div>

        <div class="stats-area">
          <div class="acc-big">
            <strong>${fmtAcc(t.accuracy)}</strong>
            <small>Tỷ lệ đúng</small>
          </div>
          <div class="bars-col">
            <div class="bar-row">
              <span>Thắng</span>
              <div class="bar-track"><div class="bar-fill win" style="width:${winPct}%"></div></div>
              <span class="bar-num">${winCnt}</span>
            </div>
            <div class="bar-row">
              <span>Thua</span>
              <div class="bar-track"><div class="bar-fill lose" style="width:${losePct}%"></div></div>
              <span class="bar-num">${loseCnt}</span>
            </div>
            <div class="bar-row">
              <span>Hòa</span>
              <div class="bar-track"><div class="bar-fill tie" style="width:${tiePct}%"></div></div>
              <span class="bar-num">${tieCnt}</span>
            </div>
            <div class="card-subfoot">
              <span>${totalSignals} tín hiệu đã đối soát</span>
              <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
                ${lotBadge}
                ${nextBadge}
              </div>
            </div>
          </div>
        </div>

        <div class="card-footer-btns">
          <button class="btn-enter" onclick="openTableDetail('${t.table}')">Vào bàn ${tblLower}</button>
          <button class="btn-pip-card" onclick="openPiPForTable('${t.table}')" title="Mở cửa sổ PiP bàn này">📺 PiP</button>
        </div>
      </article>
    `;
  }).join('');
}

/* ==================== PIP LOGIC ==================== */
function getPiPTableObj() {
  if (!allTablesData.length) return null;
  let found = allTablesData.find(x => String(x.table).toUpperCase() === String(pipTableId).toUpperCase());
  if (!found) {
    found = allTablesData[0];
    pipTableId = found.table;
  }
  return found;
}

function syncPiPUI() {
  const t = getPiPTableObj();
  if (!t) return;

  const sel = $('pipTableSelect');
  sel.innerHTML = allTablesData.map(item =>
    `<option value="${item.table}" ${String(item.table).toUpperCase() === String(t.table).toUpperCase() ? 'selected' : ''}>Bàn ${String(item.table).toUpperCase()}</option>`
  ).join('');

  const tblUpper = String(t.table).toUpperCase();
  const nextRound = Number(t.round || t.totalHands || 0) + 1;
  const np = t.next_prediction;

  $('pipTblTitle').textContent = tblUpper;
  $('pipRoundText').textContent = `Phiên ${nextRound}`;

  const box = $('pipPredBox');
  if (np && np.code) {
    box.className = `pip-pred-box ${np.code}`;
    box.textContent = np.code === 'B' ? 'Banker' : 'Player';
  } else {
    box.className = 'pip-pred-box WAIT';
    box.textContent = 'Đang phân tích...';
  }

  /* Hộp lót Hòa trong PiP nổi */
  const lotBox = $('pipLotBox');
  if (t.lot) {
    lotBox.classList.add('show');
    $('pipLotMain').textContent = `${t.lot.confidence}%`;
    const reasonShort = (t.lot.reason || '').replace(/^Cầu\s+\d+\s*/i, '').trim();
    $('pipLotReason').textContent = reasonShort || t.lot.code || '';
    lotBox.title = t.lot.reason || '';
  } else {
    lotBox.classList.remove('show');
  }

  /* Document PiP nếu đang mở */
  if (docPipWin && !docPipWin.closed) {
    const dTbl = docPipWin.document.getElementById('dPipTbl');
    const dRnd = docPipWin.document.getElementById('dPipRnd');
    const dBox = docPipWin.document.getElementById('dPipBox');
    const dLot = docPipWin.document.getElementById('dPipLot');
    if (dTbl) dTbl.textContent = tblUpper;
    if (dRnd) dRnd.textContent = `Phiên ${nextRound}`;
    if (dBox) {
      if (np && np.code) {
        dBox.textContent = np.code === 'B' ? 'Banker' : 'Player';
        dBox.style.background = np.code === 'B' ? '#ef4444' : '#ff4d79';
      } else {
        dBox.textContent = 'Chờ tín hiệu';
        dBox.style.background = '#6b7280';
      }
    }
    if (dLot) {
      if (t.lot) {
        dLot.style.display = 'block';
        dLot.textContent = `🟡 Lót Hòa ${t.lot.confidence}%`;
      } else {
        dLot.style.display = 'none';
      }
    }
  }

  drawPiPCanvasFrame();
}

function openPiPForTable(tableId) {
  if (tableId) pipTableId = tableId;
  else if (!pipTableId && allTablesData.length) pipTableId = allTablesData[0].table;

  $('pipFloatWidget').classList.add('show');
  syncPiPUI();
  if (!pipCanvasInterval) {
    pipCanvasInterval = setInterval(drawPiPCanvasFrame, 500);
  }
}

function closeInAppPiP() {
  $('pipFloatWidget').classList.remove('show');
}

function switchPiPTable(val) {
  pipTableId = val;
  syncPiPUI();
}

function drawPiPCanvasFrame() {
  const canvas = $('pipCanvas');
  const ctx = canvas.getContext('2d');
  const t = getPiPTableObj();
  const W = canvas.width, H = canvas.height;

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = '#ffde59';
  ctx.fillRect(0, 0, W, 68);

  ctx.strokeStyle = '#0d0d0d';
  ctx.lineWidth = 8;
  ctx.strokeRect(4, 4, W - 8, H - 8);

  ctx.beginPath();
  ctx.moveTo(0, 68);
  ctx.lineTo(W, 68);
  ctx.lineWidth = 5;
  ctx.stroke();

  const tblUpper = t ? String(t.table).toUpperCase() : 'C09';
  const nextRound = t ? (Number(t.round || t.totalHands || 0) + 1) : 1;
  const np = t ? t.next_prediction : null;

  ctx.fillStyle = '#0d0d0d';
  ctx.font = '900 28px sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(tblUpper, 22, 36);

  ctx.fillStyle = '#22c55e';
  ctx.fillRect(W - 146, 15, 126, 38);
  ctx.lineWidth = 4;
  ctx.strokeRect(W - 146, 15, 126, 38);

  ctx.fillStyle = '#0d0d0d';
  ctx.font = '900 18px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Trực tiếp', W - 83, 35);

  ctx.fillStyle = '#0d0d0d';
  ctx.font = '900 26px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(`Phiên ${nextRound}`, W / 2, 114);

  const boxX = 48, boxY = 148, boxW = W - 96, boxH = 104;
  let label = 'Player';
  let bg = '#ff4d79';
  if (np && np.code === 'B') {
    label = 'Banker';
    bg = '#ef4444';
  } else if (!np || !np.code) {
    label = 'Chờ cầu';
    bg = '#6b7280';
  }

  ctx.fillStyle = bg;
  ctx.fillRect(boxX, boxY, boxW, boxH);
  ctx.lineWidth = 5;
  ctx.strokeStyle = '#0d0d0d';
  ctx.strokeRect(boxX, boxY, boxW, boxH);

  ctx.fillStyle = '#ffffff';
  ctx.font = '900 50px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, W / 2, boxY + boxH / 2 + 2);

  /* Vẽ hộp lót Hòa lên canvas nếu có tín hiệu */
  if (t && t.lot) {
    const lotY = boxY + boxH + 12;
    const lotH = 38;
    ctx.fillStyle = '#ffde59';
    ctx.fillRect(boxX, lotY, boxW, lotH);
    ctx.lineWidth = 4;
    ctx.strokeStyle = '#0d0d0d';
    ctx.strokeRect(boxX, lotY, boxW, lotH);

    ctx.fillStyle = '#0d0d0d';
    ctx.font = '900 18px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`🟡 Lót Hòa ${t.lot.confidence}%`, W / 2, lotY + lotH / 2 + 1);
  }
}

async function launchNativeSystemPiP() {
  const t = getPiPTableObj();
  if (!t) return;

  if ('documentPictureInPicture' in window) {
    try {
      docPipWin = await window.documentPictureInPicture.requestWindow({
        width: 270,
        height: 240,
      });
      const tblUpper = String(t.table).toUpperCase();
      const nextRound = Number(t.round || t.totalHands || 0) + 1;
      const np = t.next_prediction;
      const sideTxt = np ? (np.code === 'B' ? 'Banker' : 'Player') : 'Chờ cầu';
      const sideBg = np ? (np.code === 'B' ? '#ef4444' : '#ff4d79') : '#6b7280';
      const optsHtml = allTablesData.map(item =>
        `<option value="${item.table}" ${String(item.table).toUpperCase() === tblUpper ? 'selected' : ''}>Bàn ${String(item.table).toUpperCase()}</option>`
      ).join('');

      docPipWin.document.body.innerHTML = `
        <style>
          *{box-sizing:border-box;margin:0;font-family:system-ui,sans-serif}
          body{background:#fff;border:3px solid #0d0d0d;height:100vh;display:flex;flex-direction:column}
          .top{background:#ffde59;border-bottom:3px solid #0d0d0d;padding:7px 12px;display:flex;justify-content:space-between;align-items:center}
          .top b{font-size:16px;font-weight:900}
          .live{background:#22c55e;border:2px solid #0d0d0d;padding:2px 8px;font-size:11px;font-weight:900}
          .main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:8px 12px;gap:6px}
          .rnd{font-size:14px;font-weight:900}
          .box{width:100%;padding:10px;border:3px solid #0d0d0d;background:${sideBg};color:#fff;font-size:24px;font-weight:900;text-align:center}
          .lot{display:${t.lot ? 'block' : 'none'};width:100%;padding:6px 10px;background:#ffde59;border:2.5px solid #0d0d0d;font-size:13px;font-weight:900;text-align:center;color:#0d0d0d}
          select{width:100%;padding:5px 8px;border:2px solid #0d0d0d;font-weight:800;background:#f8fafc}
        </style>
        <div class="top"><b id="dPipTbl">${tblUpper}</b><span class="live">Trực tiếp</span></div>
        <div class="main">
          <div class="rnd" id="dPipRnd">Phiên ${nextRound}</div>
          <div class="box" id="dPipBox">${sideTxt}</div>
          <div class="lot" id="dPipLot">${t.lot ? `🟡 Lót Hòa ${t.lot.confidence}%` : ''}</div>
          <select id="dPipSel">${optsHtml}</select>
        </div>
      `;
      const sel = docPipWin.document.getElementById('dPipSel');
      if (sel) sel.addEventListener('change', e => switchPiPTable(e.target.value));
      return;
    } catch (_) {}
  }

  try {
    const canvas = $('pipCanvas');
    const video = $('pipVideo');

    drawPiPCanvasFrame();
    if (!pipCanvasInterval) {
      pipCanvasInterval = setInterval(drawPiPCanvasFrame, 500);
    }

    if (!video.srcObject) {
      const stream = canvas.captureStream ? canvas.captureStream(15) : canvas.mozCaptureStream(15);
      video.srcObject = stream;
    }

    await video.play();

    if (video.readyState < 1) {
      await new Promise(resolve => {
        video.onloadedmetadata = () => resolve();
        setTimeout(resolve, 400);
      });
    }

    if (typeof video.webkitSetPresentationMode === 'function') {
      const mode = video.webkitPresentationMode === 'picture-in-picture' ? 'inline' : 'picture-in-picture';
      video.webkitSetPresentationMode(mode);
    } else if (document.pictureInPictureElement) {
      await document.exitPictureInPicture();
    } else if (typeof video.requestPictureInPicture === 'function') {
      await video.requestPictureInPicture();
    } else {
      alert('Trình duyệt iOS này chưa bật PiP. Hãy mở trang bằng Safari gốc (iOS 15+).');
    }
  } catch (e) {
    alert('Không bật được PiP ngoài app: ' + (e && e.message ? e.message : 'Hãy bấm lại lần nữa trên Safari'));
  }
}

(function initDraggablePiP() {
  const widget = $('pipFloatWidget');
  const handle = $('pipDragHandle');
  let dragging = false, startX = 0, startY = 0, origLeft = 0, origTop = 0;

  function onStart(clientX, clientY) {
    dragging = true;
    const rect = widget.getBoundingClientRect();
    widget.style.left = rect.left + 'px';
    widget.style.top = rect.top + 'px';
    widget.style.bottom = 'auto';
    startX = clientX;
    startY = clientY;
    origLeft = rect.left;
    origTop = rect.top;
  }

  function onMove(clientX, clientY) {
    if (!dragging) return;
    const maxL = window.innerWidth - widget.offsetWidth;
    const maxT = window.innerHeight - widget.offsetHeight;
    const nextL = Math.max(0, Math.min(maxL, origLeft + (clientX - startX)));
    const nextT = Math.max(0, Math.min(maxT, origTop + (clientY - startY)));
    widget.style.left = nextL + 'px';
    widget.style.top = nextT + 'px';
  }

  handle.addEventListener('mousedown', e => {
    if (e.target.tagName === 'BUTTON') return;
    onStart(e.clientX, e.clientY);
  });
  window.addEventListener('mousemove', e => onMove(e.clientX, e.clientY));
  window.addEventListener('mouseup', () => dragging = false);

  handle.addEventListener('touchstart', e => {
    if (e.target.tagName === 'BUTTON') return;
    const t = e.touches[0];
    onStart(t.clientX, t.clientY);
  }, { passive: true });
  window.addEventListener('touchmove', e => {
    if (!dragging) return;
    const t = e.touches[0];
    onMove(t.clientX, t.clientY);
  }, { passive: true });
  window.addEventListener('touchend', () => dragging = false);
})();

/* ==================== FETCH DATA ==================== */
async function loadAllTables(force = false) {
  const q = force ? '?force=1' : '';
  try {
    const [tkRes, ddRes, hlRes] = await Promise.all([
      fetch('/api/thongke' + q).then(r => r.json()),
      fetch('/api/dudoan' + q).then(r => r.json()),
      fetch('/health').then(r => r.json())
    ]);

    if (!ddRes.success) throw new Error(ddRes.error || 'Lỗi API');

    const statsMap = {};
    (tkRes.data || []).forEach(s => {
      statsMap[String(s.table).toUpperCase()] = s;
    });

    const combined = (ddRes.data || [])
      .map(item => {
        const key = String(item.table).toUpperCase();
        const st = statsMap[key] || {};
        const seq = String(item.result || '').toUpperCase().split('').filter(c => 'BPT'.includes(c));
        if (!seq.length) return null;

        const handsAll = st.hands || [];
        const hands30 = handsAll.slice(0, 30);

        let correct = 0, wrong = 0, ties = 0;
        hands30.forEach(h => {
          if (h.dung === true) correct++;
          else if (h.dung === false) wrong++;
          else ties++;
        });

        const evaluated = correct + wrong;
        const accuracy = evaluated > 0 ? (correct / evaluated) * 100 : 0;

        return {
          table: item.table,
          shoeId: item.shoeId || '',
          round: item.round || '',
          seq,
          totalHands: seq.length,
          countP: seq.filter(c => c === 'P').length,
          countB: seq.filter(c => c === 'B').length,
          ties: seq.filter(c => c === 'T').length,
          correct,
          wrong,
          evaluated,
          accuracy,
          next_prediction: st.next_prediction || (item.du_doan ? {
            code: item.du_doan === 'BANKER' ? 'B' : 'P',
            conf: item.confidence
          } : null),
          /* lót Hòa: ưu tiên thongke, fallback dudoan */
          lot: st.lot || item.lot || null,
          hands: handsAll
        };
      })
      .filter(Boolean);

    combined.sort((a, b) => {
      if (b.accuracy !== a.accuracy) return b.accuracy - a.accuracy;
      return b.evaluated - a.evaluated;
    });

    allTablesData = combined;
    $('sysText').textContent = ddRes.source === 'stale' ? 'Cache cũ' : 'Đang hoạt động';
    $('sysDot').style.background = '#16a34a';
    if (hlRes && hlRes.uptime != null) {
      const m = Math.floor(hlRes.uptime / 60);
      $('uptimeText').textContent = `Uptime: ${m}m · Cache: ${hlRes.cache_age ?? 0}s`;
    }

    renderGrid();
    syncPiPUI();
  } catch (err) {
    $('sysText').textContent = 'Mất kết nối';
    $('sysDot').style.background = '#dc2626';
  }
}

async function openTableDetail(tableId) {
  $('modalTableTitle').textContent = `Đối soát chi tiết · Bàn ${String(tableId).toUpperCase()}`;
  $('modalPipBtn').onclick = () => {
    closeDetailModal();
    openPiPForTable(tableId);
  };
  $('modalTableBody').innerHTML = `<div style="padding:20px;text-align:center;font-weight:800">Đang tải dữ liệu bàn ${tableId}...</div>`;
  $('detailModal').classList.add('open');

  try {
    const res = await fetch('/api/history?table=' + encodeURIComponent(tableId)).then(r => r.json());
    if (!res.success) throw new Error(res.error || 'Không tải được lịch sử');

    const np = res.next_prediction;
    const nextStr = np ? `${np.du_doan} (${np.conf}%)` : 'Chưa đủ dữ liệu';
    const lotNext = res.lot;
    const lotStr = lotNext
      ? `🟡 ${lotNext.confidence}% — ${lotNext.code}`
      : 'Không có';

    const rowsHtml = (res.hands || []).map(h => {
      const statusBadge = h.dung === true
        ? `<span style="background:#dcfce7;border:1.5px solid #0d0d0d;padding:2px 7px;font-weight:900;color:#15803d">✓ ĐÚNG</span>`
        : (h.dung === false
          ? `<span style="background:#fee2e2;border:1.5px solid #0d0d0d;padding:2px 7px;font-weight:900;color:#b91c1c">✕ SAI</span>`
          : `<span style="background:#fef9c3;border:1.5px solid #0d0d0d;padding:2px 7px;font-weight:900">HÒA</span>`);

      const lotCell = h.lot
        ? `<span class="tie-chip">🟡 ${h.lot.confidence}%</span>`
        : `<span style="color:#9ca3af">—</span>`;

      return `
        <tr>
          <td>#${h.van}</td>
          <td><span class="tag-side ${h.du_doan_code}">${h.du_doan}</span> <small>(${h.conf}%)</small></td>
          <td><span class="tag-side ${h.ket_qua_code}">${h.ket_qua === 'TIE' ? 'HÒA' : h.ket_qua}</span></td>
          <td>${statusBadge}</td>
          <td>${lotCell}</td>
        </tr>
      `;
    }).join('');

    $('modalTableBody').innerHTML = `
      <div class="modal-summary" style="grid-template-columns:repeat(4,1fr)">
        <div class="ms-item"><small>DỰ ĐOÁN TAY TỚI</small><strong>${nextStr}</strong></div>
        <div class="ms-item" style="background:#fef9c3"><small>🟡 LÓT HÒA</small><strong>${lotStr}</strong></div>
        <div class="ms-item"><small>TỶ LỆ ĐÚNG</small><strong>${res.accuracy}% (${res.correct}/${res.evaluated_hands})</strong></div>
        <div class="ms-item"><small>CHUỖI THẮNG MAX</small><strong>${res.max_win_streak} ván</strong></div>
      </div>
      <table class="hist-table">
        <thead>
          <tr><th>Ván</th><th>Dự đoán AI</th><th>Kết quả</th><th>Đối soát</th><th>Lót Hòa</th></tr>
        </thead>
        <tbody>${rowsHtml || '<tr><td colspan="5" style="text-align:center">Chưa có dữ liệu ván</td></tr>'}</tbody>
      </table>
    `;
  } catch (e) {
    $('modalTableBody').innerHTML = `<div style="color:#dc2626;font-weight:800">${e.message}</div>`;
  }
}

function closeDetailModal() {
  $('detailModal').classList.remove('open');
}

function openToolsModal() {
  $('toolsModal').classList.add('open');
}

function closeToolsModal() {
  $('toolsModal').classList.remove('open');
}

async function fetchApiPreview(url) {
  $('apiJsonPreview').textContent = 'Đang gọi ' + url + '...';
  try {
    const r = await fetch(url);
    const j = await r.json();
    $('apiJsonPreview').textContent = JSON.stringify(j, null, 2);
  } catch (e) {
    $('apiJsonPreview').textContent = 'Lỗi: ' + e.message;
  }
}

loadAllTables();
setInterval(() => loadAllTables(false), 12000);
</script>
</body>
</html>
"""


# ---------------- ROUTES ----------------

@app.route("/", methods=["GET"])
def index():
    return Response(HOME_HTML, mimetype="text/html; charset=utf-8")


@app.route("/health", methods=["GET"])
def health():
    force = request.args.get("force") in ("1", "true", "yes")
    if force:
        _fetch_tables(force=True)
    with _lock:
        cached_cnt = len(_cache["data"]) if _cache["data"] else 0
        cache_age = int(time.time() - _cache["ts"]) if _cache["ts"] else None
    return jsonify({
        "status": "ok", "uptime": int(time.time() - _START_TIME),
        "cached_tables": cached_cnt, "cache_age": cache_age,
    })


@app.route("/api/dudoan", methods=["GET"])
def api_dudoan():
    force = request.args.get("force") in ("1", "true", "yes")
    tables, src = _fetch_tables(force=force)
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    tables = [t for t in tables if len(_seq(t.get("result", ""))) > 0]

    table_q = _get_table_query()
    if table_q:
        tables = [t for t in tables if str(t.get("table", "")).upper() == table_q.upper()]
        if not tables:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q} hoặc bàn đang bảo trì"}), 404

    out = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        p = _predict_for_seq(seq)
        if not p:
            du_doan = conf = prob_b = prob_p = None
            lot = None
        else:
            du_doan = "BANKER" if p["rec"] == "B" else "PLAYER"
            conf = _round(p["conf"] * 100)
            prob_b = _round(p["probB"] * 100)
            prob_p = _round(p["probP"] * 100)
            lot = _lot_payload(p.get("tie"))

        out.append({
            "table": t.get("table"), "result": t.get("result", ""),
            "shoeId": t.get("shoeId", ""), "round": t.get("round", ""),
            "history_length": len(seq), "du_doan": du_doan,
            "confidence": conf, "probB": prob_b, "probP": prob_p,
            "lot": lot,
        })

    return _json_response({"success": True, "source": src, "count": len(out), "data": out})


@app.route("/api/history", methods=["GET", "POST"])
def api_history():
    raw_seq = request.args.get("result", "")
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        raw_seq = body.get("result", raw_seq)

    if str(raw_seq).strip():
        seq = _seq(raw_seq)
        hist = _history_for_seq(seq)
        return _json_response({"success": True, "source": "custom", "table": "Custom", **hist})

    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    tables = [t for t in tables if len(_seq(t.get("result", ""))) > 0]

    table_q = _get_table_query()
    if table_q:
        match = next((t for t in tables if str(t.get("table", "")).upper() == table_q.upper()), None)
        if not match:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q} hoặc bàn đang bảo trì"}), 404
    else:
        if not tables:
            return _json_response({"success": True, "source": src, "table": None, **_history_for_seq([])})
        match = tables[0]

    seq = _seq(match.get("result", ""))
    hist = _history_for_seq(seq)
    return _json_response({"success": True, "source": src, "table": match.get("table"), **hist})


@app.route("/api/thongke", methods=["GET"])
def api_thongke():
    force = request.args.get("force") in ("1", "true", "yes")
    tables, src = _fetch_tables(force=force)
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    tables = [t for t in tables if len(_seq(t.get("result", ""))) > 0]

    table_q = _get_table_query()
    if table_q:
        tables = [t for t in tables if str(t.get("table", "")).upper() == table_q.upper()]
        if not tables:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q} hoặc bàn đang bảo trì"}), 404

    stats = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        r = _thongke_for_seq(seq)
        if not r:
            continue
        correct, wrong, total, max_streak = r
        acc = (correct / total * 100.0) if total > 0 else 0.0
        hist = _history_for_seq(seq)

        stats.append({
            "bàn": t.get("table"),
            "table": t.get("table"),
            "lịch_sử": len(seq),
            "đúng": f"{correct} ✅",
            "sai": f"{wrong} ❌",
            "tổng": total,
            "_acc_num": round(acc, 4),
            "tỉ_lệ": f"{_round(acc)}%",
            "chuỗi_sai": max_streak,
            "chuỗi_đúng_max": hist["max_win_streak"],
            "mốc_banker": f"{hist['banker_hits']}/{hist['banker_total']}",
            "next_prediction": hist["next_prediction"],
            "lot": hist["lot"],
            "hands": hist["hands"],
        })

    stats.sort(key=lambda x: x["_acc_num"], reverse=True)
    for s in stats:
        s.pop("_acc_num", None)

    return _json_response({"success": True, "source": src, "count": len(stats), "data": stats})


@app.route("/tables", methods=["GET"])
def list_tables():
    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    active_tables = [t for t in tables if len(_seq(t.get("result", ""))) > 0]

    return jsonify({
        "success": True, "source": src, "count": len(active_tables),
        "data": [{
            "table": t.get("table"), "status": t.get("status", "active"),
            "shoeId": t.get("shoeId", ""), "round": t.get("round", ""),
            "length": len(_seq(t.get("result", ""))), "result": t.get("result", ""),
        } for t in active_tables],
    })


@app.route("/api/session/login", methods=["GET", "POST"])
def api_session_login():
    return _json_response({
        "success": True,
        "message": "Không cần login cho API mới.",
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info(f"Starting BCR API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
