# -*- coding: utf-8 -*-
"""
BCR Baccarat Predictor API — Fix lấy tất cả các bàn + Login game_url
- Hỗ trợ giao diện HTML & xuất/tải file HTML báo cáo (/report.html)
- Có lịch sử (>= 1 ván) là có dự đoán, có dự đoán là có thống kê đối chiếu
- Hỗ trợ /api/session/login, /api/tables/sync, /api/ingest và cấu hình BCR_TABLES_URL
"""

import os
import time
import uuid
import logging
import json
import html as html_lib
from datetime import datetime
from threading import Lock

import requests
from flask import Flask, request, jsonify, Response

from predictor import SmartBCRPredictor, backtest

LOGIN_URL = os.environ.get(
    "BCR_LOGIN_URL",
    "http://222.255.182.114:8080/v1/s/-huRVeS7ITJVYg9L/tables",
).strip()

# Endpoint lấy danh sách tất cả các bàn (nếu có); fallback sang BCR_UPSTREAM nếu đặt
TABLES_URL = (
    os.environ.get("BCR_TABLES_URL")
    or os.environ.get("BCR_UPSTREAM")
    or ""
).strip()

AUTO_LOGIN = os.environ.get("BCR_AUTO_LOGIN", "1").strip().lower() in ("1", "true", "yes")
INGEST_TOKEN = os.environ.get("BCR_INGEST_TOKEN", "").strip()

GAME_UID = int(os.environ.get("GAME_UID", "255173437"))
GAME_TOKEN = os.environ.get(
    "GAME_TOKEN",
    "a2f93f406510510275141796702639436047850",
).strip()
GAME_NEW_JWT = os.environ.get(
    "GAME_NEW_JWT",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJleHAiOjE4MjgyMzg2MzksImV4dEluZm8iOnsiYnJvd3NlcmZpbmdlcmlkIjoiR0VFMy0wMS02ZjBhN2M2ZTYwYzhjODhhYzk5YTAyNGM0NTM5YjZmMDQ2YTc5ZWQwYTQzM2E3YTkzODJlZjA2NzdiNzc4YWNiIiwiY2xpZW50aXAiOiIyMDAxOmVlMDoyMjM6MzdkYTpiN2NlOmQ3NjA6MjU5YzozNGRjIiwiZGV2aWNlIjoiODMzYzhjNTYtNjE3Zi00OWNhLTgyY2ItNGUwOGU0YjMzOTAwIiwiZGV2aWNldHlwZSI6IjEiLCJ4LWRldmljZSI6IjItMSJ9LCJ1IjoiMjU1MTczNDM3IiwidiI6IjE3OTY3MDI2MzkifQ.mO_R0YVNx02EOfijSAcDSsoY6yuY9D_PWoHG6ZlI934",
).strip()
GAME_DEVICE = os.environ.get("GAME_DEVICE", "833c8c56-617f-49ca-82cb-4e08e4b33900").strip()
GAME_FINGER_ID = os.environ.get(
    "GAME_FINGER_ID",
    "GEE3-01-6f0a7c6e60c8c88ac99a024c4539b6f046a79ed0a433a7a9382ef0677b778acb",
).strip()
GAME_INIT_VERSION = int(os.environ.get("GAME_INIT_VERSION", "1796961571000"))

WINDOW_SIZE = max(1, int(os.environ.get("BCR_WINDOW", "15")))
CACHE_TTL = max(1, int(os.environ.get("BCR_CACHE_TTL", "5")))
HTTP_TIMEOUT = max(2, int(os.environ.get("BCR_HTTP_TIMEOUT", "12")))
HTTP_RETRIES = max(1, int(os.environ.get("BCR_HTTP_RETRIES", "2")))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("bcr-api")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
_START_TIME = time.time()

_lock = Lock()
_cache = {"data": None, "ts": 0.0}
_pushed_tables = {}
_session_state = {
    "game_url": None,
    "socket_url": None,
    "updated_at": None,
    "ts": 0.0,
    "last_error": None,
}


def _safe_int(val, default):
    try:
        if val is None or val == "":
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _build_hall_headers(overrides=None):
    overrides = overrides or {}
    now_sec = int(time.time())
    now_ms = int(time.time() * 1000)
    uid = _safe_int(overrides.get("uid"), GAME_UID)
    token = (overrides.get("token") or GAME_TOKEN).strip()
    new_jwt = (overrides.get("newJwt") or GAME_NEW_JWT).strip()
    device_id = (overrides.get("device") or GAME_DEVICE).strip()
    finger_id = (overrides.get("browserfingerid") or GAME_FINGER_ID).strip()

    x_object_id = json.dumps(
        {
            "uid": uid,
            "browserLanguage": "vi",
            "init": {
                "device": device_id,
                "created": _safe_int(overrides.get("created"), now_ms - 10000),
                "version": GAME_INIT_VERSION,
            },
        },
        separators=(",", ":"),
    )

    return {
        "Accept": "application/json, text/plain, */*",
        "Content-Type": "application/json",
        "x-object-id": x_object_id,
        "platformType": "5",
        "deviceType": "1",
        "x-data-mode": "plain",
        "accept-language": "vi",
        "x-request-id": str(overrides.get("x-request-id") or uuid.uuid4()),
        "currency": "VND",
        "timestamp": str(_safe_int(overrides.get("timestamp"), now_sec)),
        "siteCode": "3780",
        "language": "vi",
        "token": token,
        "newJwt": new_jwt,
        "x-device": "2-1",
        "deviceModel": "Samsung SM-A266B",
        "physicalDeviceModel": "Samsung SM-A266B",
        "operatingSystem": "Android",
        "deviceBrand": "Samsung",
        "browserType": "Mobile Chrome v139.0.0.0",
        "appSystem": "Android 17.0.0",
        "device": device_id,
        "domain": "xx8a44.com",
        "webauthnDomain": "xx8a44.com",
        "clienttimezone": "+7",
        "x-custom-referer": "https://xx8a44.com/home/subgame?gameCategoryId=4&platformId=1012",
        "x-version": "7.6.137",
        "appVersion": "v7.6.137",
        "browserfingerid": finger_id,
        "User-Agent": "Mozilla/5.0 (Linux; Android 17.0.0; SM-A266B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Mobile Safari/537.36",
    }


def perform_login(overrides=None):
    overrides = overrides or {}
    now_sec = int(time.time())
    token = (overrides.get("token") or GAME_TOKEN).strip()
    new_jwt = (overrides.get("newJwt") or GAME_NEW_JWT).strip()

    if not token or not new_jwt:
        err = "Thiếu GAME_TOKEN hoặc GAME_NEW_JWT"
        with _lock:
            _session_state["last_error"] = err
        return False, err

    payload = {
        "os_type": _safe_int(overrides.get("os_type"), 2),
        "gameid": _safe_int(overrides.get("gameid"), 10120000),
        "platfromid": _safe_int(overrides.get("platfromid"), 1012),
        "exitUrl": str(overrides.get("exitUrl") or ""),
        "time": _safe_int(overrides.get("time"), now_sec),
    }
    headers = _build_hall_headers(overrides)

    try:
        r = requests.post(LOGIN_URL, headers=headers, json=payload, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        js = r.json()
        data = js.get("data") if isinstance(js, dict) else {}
        game_url = None
        if isinstance(data, dict):
            game_url = data.get("game_url")
            if not game_url and isinstance(data.get("url"), list) and data["url"]:
                first_u = data["url"][0]
                game_url = first_u.get("url") if isinstance(first_u, dict) else first_u

        if not isinstance(js, dict) or js.get("code") != 1 or not game_url:
            err = f"Login thất bại: code={js.get('code') if isinstance(js, dict) else None}, msg={js.get('msg') if isinstance(js, dict) else 'invalid json'}"
            with _lock:
                _session_state["last_error"] = err
            return False, err

        now_iso = datetime.now().isoformat()
        info = {
            "game_url": game_url,
            "socket_url": data.get("socket_url") if isinstance(data, dict) else None,
            "updated_at": now_iso,
            "ts": time.time(),
            "last_error": None,
        }
        with _lock:
            _session_state.update(info)
        return True, info
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        log.warning("perform_login error: %s", err)
        with _lock:
            _session_state["last_error"] = err
        return False, err


def _extract_table_list(payload):
    """Bóc tách danh sách bàn từ nhiều dạng JSON phổ biến."""
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []

    for key in ("tables", "tableList", "table_list", "rooms", "roomList", "list", "items", "data"):
        val = payload.get(key)
        if isinstance(val, list):
            # Kiểm tra xem phần tử có giống bàn không (hoặc nếu key là 'data' và chứa dict lồng)
            if val and isinstance(val[0], dict):
                return val
            if key != "data":
                return val
        elif isinstance(val, dict):
            nested = _extract_table_list(val)
            if nested:
                return nested
    return []


def _parse_history_seq(item):
    """Chuẩn hóa lịch sử ván từ chuỗi BPBT, list, hoặc mảng road/history object."""
    for k in ("result", "history", "road", "beadRoad", "bigRoad", "records", "results", "seq"):
        raw = item.get(k)
        if raw is None:
            continue
        if isinstance(raw, list):
            out = []
            for el in raw:
                if isinstance(el, dict):
                    v = str(
                        el.get("result")
                        or el.get("winner")
                        or el.get("side")
                        or el.get("val")
                        or ""
                    ).upper()
                else:
                    v = str(el).upper()
                if v in ("B", "P", "T"):
                    out.append(v)
                elif v in ("BANKER", "庄"):
                    out.append("B")
                elif v in ("PLAYER", "闲"):
                    out.append("P")
                elif v in ("TIE", "和"):
                    out.append("T")
            if out:
                return "".join(out)
        elif isinstance(raw, str):
            seq = "".join(c for c in raw.upper() if c in ("B", "P", "T"))
            if seq:
                return seq
    return ""


def _normalize_table_item(item):
    if not isinstance(item, dict):
        return None

    tbl = (
        item.get("table")
        or item.get("tableName")
        or item.get("table_name")
        or item.get("tableId")
        or item.get("table_id")
        or item.get("roomName")
        or item.get("roomId")
        or item.get("id")
        or item.get("name")
    )
    if tbl is None or str(tbl).strip() == "":
        return None

    res_str = _parse_history_seq(item)
    return {
        "table": str(tbl).strip(),
        "result": res_str,
        "shoeId": str(item.get("shoeId") or item.get("shoe_id") or item.get("shoe") or ""),
        "round": str(item.get("round") or item.get("roundId") or item.get("round_id") or ""),
        "status": str(item.get("status") or item.get("state") or "active"),
        "countdown": item.get("countdown") if item.get("countdown") is not None else item.get("timeLeft"),
        "updated_at": item.get("updated_at") or datetime.now().isoformat(),
    }


def _merge_with_pushed(upstream_tables):
    with _lock:
        merged = {}
        for t in (upstream_tables or []):
            norm = _normalize_table_item(t)
            if norm:
                merged[norm["table"].upper()] = norm
        for key, pt in _pushed_tables.items():
            if key in merged and not pt.get("result") and merged[key].get("result"):
                continue
            merged[key] = dict(pt)
        return list(merged.values())


def _fetch_remote_tables(force=False):
    if not TABLES_URL:
        return None, "missing_tables_url"

    last_err = None
    session = requests.Session()
    headers = _build_hall_headers()
    try:
        for attempt in range(1, HTTP_RETRIES + 1):
            try:
                r = session.get(TABLES_URL, headers=headers, timeout=HTTP_TIMEOUT)
                if r.status_code in (401, 403) and AUTO_LOGIN:
                    perform_login()
                    r = session.get(TABLES_URL, headers=_build_hall_headers(), timeout=HTTP_TIMEOUT)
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
                log.warning("tables fetch attempt %d/%d failed: %s", attempt, HTTP_RETRIES, last_err)
                if attempt < HTTP_RETRIES:
                    time.sleep(0.4 * attempt)
    finally:
        session.close()

    return None, last_err


def _fetch_tables(force: bool = False):
    now = time.time()
    with _lock:
        has_pushed = len(_pushed_tables) > 0
        cached_valid = (not force) and (_cache["data"] is not None) and ((now - _cache["ts"]) < CACHE_TTL)
        cached_data = list(_cache["data"]) if _cache["data"] is not None else None
        cached_ts = _cache["ts"]

    if cached_valid:
        return _merge_with_pushed(cached_data), "cache"

    if AUTO_LOGIN:
        with _lock:
            sess_ts = _session_state["ts"]
            has_url = bool(_session_state.get("game_url"))
        if (not has_url) or ((now - sess_ts) > 1800):
            perform_login()

    if not TABLES_URL:
        if has_pushed:
            return _merge_with_pushed([]), "ingest"
        return [], "login_and_ingest"

    normalized, err = _fetch_remote_tables(force=force)
    if normalized is not None:
        with _lock:
            _cache["data"] = normalized
            _cache["ts"] = now
        return _merge_with_pushed(normalized), "fresh"

    if cached_data is not None and cached_ts > 0:
        log.warning("Using stale cache (last_err=%s)", err)
        return _merge_with_pushed(cached_data), "stale"

    if has_pushed:
        log.warning("Using pushed ingest data (last_err=%s)", err)
        return _merge_with_pushed([]), "ingest"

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
            "total_hands": 0,
            "evaluated_hands": 0,
            "correct": 0,
            "wrong": 0,
            "accuracy": 0,
            "banker_hits": 0,
            "banker_total": 0,
            "max_win_streak": 0,
            "max_lose_streak": 0,
            "recent_14": [],
            "full_seq": [],
            "next_prediction": None,
            "hands": [],
        }

    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:1])

    hands = []
    correct_count = 0
    wrong_count = 0
    total_eval = 0
    win_streak = 0
    max_win_streak = 0
    lose_streak = 0
    max_lose_streak = 0
    banker_pred_count = 0
    banker_hit_count = 0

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
        })
        pred.add_result(actual)

    next_pred = pred.predict()
    hands.reverse()

    return {
        "total_hands": len(seq),
        "evaluated_hands": total_eval,
        "correct": correct_count,
        "wrong": wrong_count,
        "accuracy": _round((correct_count / total_eval * 100) if total_eval else 0, 1),
        "banker_hits": banker_hit_count,
        "banker_total": banker_pred_count,
        "max_win_streak": max_win_streak,
        "max_lose_streak": max_lose_streak,
        "recent_14": seq[-14:],
        "full_seq": seq,
        "next_prediction": {
            "du_doan": "BANKER" if next_pred["rec"] == "B" else "PLAYER",
            "code": next_pred["rec"],
            "conf": _round(next_pred["conf"] * 100),
            "probB": _round(next_pred["probB"] * 100),
            "probP": _round(next_pred["probP"] * 100),
        },
        "hands": hands,
    }


def _json_response(data, status=200):
    return Response(
        json.dumps(data, ensure_ascii=False),
        status=status,
        mimetype="application/json",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-transform, no-cache",
        },
    )


def _build_report_html(title, hist):
    np = hist.get("next_prediction")
    np_txt = f"{np['du_doan']} ({np['conf']}%)" if np else "Chưa có"
    seq_badges = "".join(
        f'<span style="display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;margin:2px;font-size:11px;font-weight:700;background:#1e1e28;border:1px solid #3a3a4a">{html_lib.escape(c)}</span>'
        for c in hist.get("full_seq", [])
    ) or "Chưa có lịch sử"
    rows = []
    for h in hist.get("hands", []):
        chk = "✓ Đúng" if h["dung"] is True else ("✕ Sai" if h["dung"] is False else "Hòa")
        rows.append(
            f"<tr><td>Ván {h['van']}</td><td>{h['du_doan']} ({h['conf']}%)</td><td>{h['ket_qua']}</td><td>{chk}</td></tr>"
        )
    tbody = "".join(rows) or '<tr><td colspan="4">Chưa có ván đối chiếu</td></tr>'
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0e0e13;color:#f2f2f6;padding:20px;margin:0}}
.box{{max-width:720px;margin:auto;background:#16161e;border:1px solid #2b2b38;border-radius:14px;padding:18px}}
h1{{margin:0 0 6px;font-size:18px;color:#ebd094}}.meta{{color:#8d8d9c;font-size:12px;margin-bottom:14px}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}}
.st{{background:#1e1e29;padding:10px;border-radius:10px}}.st small{{color:#8d8d9c;display:block;font-size:11px}}.st b{{font-size:15px;color:#ebd094}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #272734;text-align:left}}th{{color:#8d8d9c}}
</style>
</head>
<body><div class="box">
<h1>{html_lib.escape(title)}</h1>
<div class="meta">Cập nhật: {now_str} · Lịch sử: {hist['total_hands']} ván</div>
<div class="stats">
  <div class="st"><small>Dự đoán kế tiếp</small><b>{html_lib.escape(np_txt)}</b></div>
  <div class="st"><small>Thống kê đúng/đối chiếu</small><b>{hist['correct']}/{hist['evaluated_hands']} ({hist['accuracy']}%)</b></div>
  <div class="st"><small>Chuỗi thắng/thua max</small><b>{hist['max_win_streak']}W / {hist['max_lose_streak']}L</b></div>
</div>
<div style="margin-bottom:14px">{seq_badges}</div>
<table><thead><tr><th>Ván</th><th>Dự đoán</th><th>Kết quả</th><th>Thống kê</th></tr></thead><tbody>{tbody}</tbody></table>
</div></body></html>"""


HOME_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="google" content="notranslate">
<meta name="theme-color" content="#0b0b0e">
<title>BCR • Baccarat Intelligence</title>
<style>
:root{
  color-scheme:dark;
  --bg:#0b0b0e;
  --panel:#131318;
  --panel2:#1a1a21;
  --panel3:#22222b;
  --line:#292934;
  --gold:#ebd094;
  --gold-strong:#e6b85c;
  --green:#34c77b;
  --red:#ef5350;
  --banker:#d9534f;
  --banker-bg:rgba(217,83,79,.16);
  --banker-bd:rgba(217,83,79,.42);
  --player:#3b82f6;
  --player-bg:rgba(59,130,246,.16);
  --player-bd:rgba(59,130,246,.42);
  --tie:#22c55e;
  --tie-bg:rgba(34,197,94,.16);
  --muted:#8d8d9c;
  --text:#f2f2f6;
}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
body{
  margin:0;
  min-height:100vh;
  background:radial-gradient(ellipse at 50% -15%,#221f19 0%,#101015 35%,var(--bg) 72%);
  font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  color:var(--text);
  padding:16px 12px 42px;
}
button,input,select{font:inherit}
.wrap{width:min(760px,100%);margin:auto}

.top{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}
.brand{display:flex;align-items:center;gap:11px}
.mark{
  width:44px;height:44px;border-radius:14px;display:grid;place-items:center;
  background:linear-gradient(145deg,#f3d078,#b47b2e);color:#17120a;font-size:22px;font-weight:900;
  box-shadow:0 8px 24px rgba(217,169,75,.25);
}
.brand h1{font-size:clamp(17px,4vw,22px);margin:0;letter-spacing:.06em;font-weight:900;color:var(--text)}
.brand p{margin:3px 0 0;color:var(--muted);font-size:12px}
.status{
  display:flex;align-items:center;gap:7px;
  border:1px solid #285744;background:#10251f;color:#80e2b7;
  padding:8px 12px;border-radius:999px;font-size:11.5px;font-weight:700;white-space:nowrap;
}
.dot{width:7px;height:7px;background:var(--green);border-radius:50%;box-shadow:0 0 10px var(--green)}

.hero{
  border:1px solid #353129;border-radius:20px;padding:20px 18px;
  background:linear-gradient(130deg,#1a1815,#121217);
  box-shadow:0 16px 48px rgba(0,0,0,.45);position:relative;overflow:hidden;
}
.hero:after{
  content:"";position:absolute;width:190px;height:190px;border-radius:50%;
  right:-65px;top:-95px;background:rgba(235,208,148,.14);filter:blur(8px);
}
.eyebrow{color:var(--gold);font-size:11px;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.hero h2{font-size:clamp(21px,4.8vw,29px);margin:8px 0 6px;line-height:1.18}
.hero p{color:var(--muted);margin:0;max-width:580px;line-height:1.55;font-size:13px}

.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0 20px}
.stat{
  background:linear-gradient(145deg,var(--panel2),var(--panel));
  border:1px solid var(--line);border-radius:16px;padding:13px 12px;min-width:0;
}
.stat small{display:block;color:var(--muted);font-size:10.5px;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
.stat strong{display:block;margin-top:6px;font-size:clamp(18px,4vw,23px);color:var(--gold);font-variant-numeric:tabular-nums}

.section-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:22px 2px 11px}
.section-head h3{font-size:14px;margin:0;letter-spacing:.04em;font-weight:800;text-transform:uppercase}
.section-head span{color:var(--muted);font-size:11px}

.hand-tracker{
  background:var(--panel);border:1px solid var(--line);
  border-radius:20px;padding:14px;margin-bottom:20px;
}
.table-picker{display:flex;align-items:center;gap:8px;margin-bottom:12px;flex-wrap:wrap}
.table-picker select{
  flex:1;min-width:170px;background:var(--panel2);color:var(--text);
  border:1px solid var(--line);border-radius:11px;padding:9px 11px;
  font-size:13px;font-weight:700;outline:none;
}
.table-picker select:focus{border-color:var(--gold)}
.mini-btn{
  background:var(--panel2);border:1px solid var(--line);color:var(--gold);
  border-radius:11px;padding:9px 12px;font-size:12px;font-weight:700;cursor:pointer;white-space:nowrap;
}
.mini-btn:active{transform:scale(.97)}

.recent-strip{background:var(--panel2);border:1px solid var(--line);border-radius:16px;padding:12px;margin-bottom:11px}
.recent-row-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:9px}
.recent-lbl{font-size:10.5px;font-weight:800;color:var(--muted);letter-spacing:.06em;text-transform:uppercase;white-space:nowrap}
.beads{display:flex;align-items:center;gap:4px;overflow-x:auto}
.beads::-webkit-scrollbar{display:none}
.bead{
  width:20px;height:20px;border-radius:50%;flex:0 0 20px;
  display:grid;place-items:center;font-size:9.5px;font-weight:800;border:1.5px solid transparent;
}
.bead.B{background:#2d1618;border-color:#7d3338;color:#f3a6a8}
.bead.P{background:#152033;border-color:#2f538a;color:#9cc2ff}
.bead.T{background:#14291d;border-color:#2e6f48;color:#8ee6b0}
.bead.last{box-shadow:0 0 0 2px var(--gold)}
.signal-line{
  display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding-top:8px;border-top:1px solid rgba(255,255,255,.05);
}
.signal-txt{font-size:13px;font-weight:700;color:var(--text)}
.signal-txt span{color:var(--gold)}

.sub-tabs{
  display:grid;grid-template-columns:1fr 1fr;gap:6px;
  background:var(--panel2);border:1px solid var(--line);border-radius:14px;padding:4px;margin-bottom:12px;
}
.sub-tab{
  border:1px solid transparent;background:transparent;color:var(--muted);
  border-radius:10px;padding:9px;font-size:13px;font-weight:700;cursor:pointer;transition:.15s;
}
.sub-tab.active{background:var(--panel3);border-color:#444454;color:var(--text)}

.hist-box{background:var(--panel2);border:1px solid var(--line);border-radius:16px;padding:13px}
.hist-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.hist-head h4{margin:0;font-size:15px;font-weight:800}
.tbl-chip{
  background:var(--panel3);border:1px solid var(--line);
  padding:4px 11px;border-radius:999px;font-size:11.5px;font-weight:800;color:var(--text);
}

.acc-card{
  display:flex;align-items:center;gap:14px;
  background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:12px 14px;margin-bottom:9px;
}
.ring-wrap{position:relative;width:50px;height:50px;flex:0 0 50px}
.ring-wrap svg{width:50px;height:50px;transform:rotate(-90deg)}
.ring-bg{fill:none;stroke:#2c2c37;stroke-width:5.5}
.ring-fg{fill:none;stroke:var(--gold);stroke-width:5.5;stroke-linecap:round;transition:stroke-dashoffset .35s}
.ring-pct{position:absolute;inset:0;display:grid;place-items:center;font-size:10.5px;font-weight:800;color:var(--gold)}
.acc-info small{display:block;font-size:10.5px;font-weight:700;color:var(--muted);text-transform:uppercase;margin-bottom:3px}
.acc-info strong{font-size:22px;font-weight:900;color:var(--gold)}

.metric-2{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-bottom:12px}
.m-box{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:11px 13px}
.m-box small{display:block;font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;margin-bottom:4px}
.m-box strong{font-size:16.5px;font-weight:800;color:var(--text)}

.t-head{
  display:grid;grid-template-columns:1fr 1.15fr 1.15fr .7fr;
  padding:7px 4px;border-bottom:1px solid var(--line);
  font-size:10.5px;font-weight:800;color:var(--muted);text-transform:uppercase;
}
.t-head div:nth-child(2),.t-head div:nth-child(3){text-align:center}
.t-head div:last-child{text-align:right}
.t-list{max-height:360px;overflow-y:auto}
.t-row{
  display:grid;grid-template-columns:1fr 1.15fr 1.15fr .7fr;
  align-items:center;padding:10px 4px;border-bottom:1px solid rgba(255,255,255,.04);
}
.t-row:last-child{border-bottom:none}
.van-t{font-size:13px;font-weight:800}
.van-s{font-size:10.5px;color:var(--muted);margin-top:2px}
.p-cell{display:flex;justify-content:center}
.side-pill{
  display:inline-flex;align-items:center;gap:5px;
  padding:4px 11px;border-radius:999px;font-size:11.5px;font-weight:700;min-width:84px;justify-content:center;
}
.side-pill.B{background:var(--banker-bg);border:1px solid var(--banker-bd);color:#f3a3a0}
.side-pill.P{background:var(--player-bg);border:1px solid var(--player-bd);color:#93c5fd}
.side-pill.T{background:var(--tie-bg);border:1px solid rgba(34,197,94,.4);color:#86efac}
.s-dot{width:12px;height:12px;border-radius:50%;display:grid;place-items:center;font-size:7.5px;font-weight:900;color:#fff}
.side-pill.B .s-dot{background:var(--banker)}
.side-pill.P .s-dot{background:var(--player)}
.side-pill.T .s-dot{background:var(--tie)}
.c-cell{display:flex;justify-content:flex-end}
.chk{width:26px;height:26px;border-radius:7px;display:grid;place-items:center;font-size:13px;font-weight:900;color:#fff}
.chk.win{background:var(--green)}
.chk.lose{background:var(--red)}
.chk.tie{background:#4b5563;font-size:10px}

.road-wrap{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:10px;overflow-x:auto}
.road-grid{display:grid;grid-template-rows:repeat(6,28px);grid-auto-flow:column;grid-auto-columns:28px;gap:4px;min-width:max-content}
.r-cell{width:28px;height:28px;border-radius:50%;display:grid;place-items:center;font-size:11px;font-weight:900;border:1.5px solid transparent}
.r-cell.B{background:#34181a;border-color:#9b3b41;color:#ff9e9e}
.r-cell.P{background:#16253d;border-color:#3867ad;color:#9ec5ff}
.r-cell.T{background:#163021;border-color:#328253;color:#8ef0b5}
.r-cell.empty{background:#181820;border-color:#24242e}

.actions{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
@media(max-width:600px){.actions{grid-template-columns:1fr}}
.action{
  display:grid;grid-template-columns:38px 1fr;column-gap:11px;align-items:center;
  padding:14px;text-align:left;border:1px solid var(--line);border-radius:16px;
  background:var(--panel);color:var(--text);cursor:pointer;transition:.18s;
}
.action:hover{border-color:var(--gold);background:var(--panel2)}
.action .ico{grid-row:span 2;font-size:23px;text-align:center}
.action b{display:block;font-size:14px;margin-bottom:3px}
.action small{color:var(--muted);font-size:11.5px}

.lookup{display:flex;gap:8px;flex-wrap:wrap}
.lookup input{
  flex:1 1 100%;background:var(--panel);border:1px solid var(--line);
  border-radius:12px;padding:12px 14px;color:var(--text);outline:none;font-size:13.5px;
}
.lookup input:focus{border-color:var(--gold)}
.primary{
  flex:1;min-height:43px;border:0;border-radius:12px;padding:0 16px;
  background:linear-gradient(120deg,var(--gold),var(--gold-strong));
  color:#17120a;font-weight:900;font-size:13.5px;cursor:pointer;
}

.result{display:none;margin-top:14px;border:1px solid var(--line);border-radius:17px;background:var(--panel);padding:15px}
.result.show{display:block}
.result-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px}
.result-head b{color:var(--gold);font-size:14px}
.result pre{
  margin:0;white-space:pre-wrap;overflow-wrap:anywhere;max-height:360px;overflow:auto;
  background:#0d0d11;border:1px solid var(--line);border-radius:11px;padding:11px;
  color:#cbd5e1;font:11.5px/1.55 ui-monospace,monospace;
}
.pills{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:9px}
.pill{border:1px solid var(--line);padding:5px 9px;border-radius:8px;background:var(--panel2);color:var(--muted);font-size:10.5px;font-weight:700}
.close{border:1px solid var(--line);background:transparent;color:var(--muted);border-radius:8px;padding:5px 9px;cursor:pointer;font-size:12px}

.note{margin-top:24px;text-align:center;color:#748197;font-size:11px;line-height:1.6}
.hidden{display:none!important}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand">
      <div class="mark">♠</div>
      <div>
        <h1>BCR INTELLIGENCE</h1>
        <p>Baccarat analysis dashboard</p>
      </div>
    </div>
    <div class="status"><i class="dot" id="dot"></i><span id="healthText">Đang kết nối</span></div>
  </header>

  <section class="hero">
    <div class="eyebrow">SMART ANALYTICS • BACCARAT</div>
    <h2>Phân tích bàn chơi<br>trong một giao diện.</h2>
    <p>Theo dõi dữ liệu Banker / Player, xem dự đoán và kiểm tra thống kê từng tay của các bàn ngay trên dashboard.</p>
  </section>

  <section class="stats">
    <div class="stat"><small>⏱ Thời gian hoạt động</small><strong id="uptime">—</strong></div>
    <div class="stat"><small>🎰 Tổng số bàn</small><strong id="tables">—</strong></div>
    <div class="stat"><small>💾 Bộ nhớ đệm</small><strong id="cache">—</strong></div>
  </section>

  <div class="section-head">
    <h3>📋 THỐNG KÊ TỪNG TAY THEO BÀN</h3>
    <span>Đối chiếu từng ván</span>
  </div>
  <section class="hand-tracker">
    <div class="table-picker">
      <select id="tableSelect" onchange="onSelectTable(this.value)">
        <option value="">Đang tải danh sách bàn...</option>
      </select>
      <button class="mini-btn" onclick="refreshAll(true)">↻ Làm mới</button>
      <button class="mini-btn" onclick="downloadHtmlReport()">⬇ Xuất HTML</button>
    </div>

    <div class="recent-strip">
      <div class="recent-row-top">
        <span class="recent-lbl">14 VÁN GẦN</span>
        <div class="beads" id="recentBeads"></div>
      </div>
      <div class="signal-line">
        <div class="signal-txt" id="signalText">Đang phân tích cầu...</div>
        <span class="side-pill B" id="nextBadge">—</span>
      </div>
    </div>

    <div class="sub-tabs">
      <button class="sub-tab" id="btnTabCau" onclick="switchSubTab('cau')">⊞ Bảng cầu</button>
      <button class="sub-tab active" id="btnTabHist" onclick="switchSubTab('hist')">🕒 Lịch sử</button>
    </div>

    <div class="hist-box" id="boxHist">
      <div class="hist-head">
        <h4>Lịch sử dự đoán</h4>
        <span class="tbl-chip" id="chipHist">—</span>
      </div>

      <div class="acc-card">
        <div class="ring-wrap">
          <svg viewBox="0 0 60 60">
            <circle class="ring-bg" cx="30" cy="30" r="24"></circle>
            <circle class="ring-fg" id="accRing" cx="30" cy="30" r="24"
                    stroke-dasharray="150.8" stroke-dashoffset="150.8"></circle>
          </svg>
          <div class="ring-pct" id="accPct">0%</div>
        </div>
        <div class="acc-info">
          <small>DỰ ĐOÁN ĐÚNG</small>
          <strong id="accFrac">0/0</strong>
        </div>
      </div>

      <div class="metric-2">
        <div class="m-box">
          <small>MỐC BANKER</small>
          <strong id="bankerStat">0/0</strong>
        </div>
        <div class="m-box">
          <small>CHUỖI ĐÚNG DÀI NHẤT</small>
          <strong id="streakStat">0 ván</strong>
        </div>
      </div>

      <div class="t-head">
        <div>VÁN</div>
        <div>DỰ ĐOÁN</div>
        <div>KẾT QUẢ</div>
        <div>ĐỐI CHIẾU</div>
      </div>
      <div class="t-list" id="handsList">
        <div style="padding:18px;text-align:center;color:var(--muted);font-size:12.5px">Đang tải dữ liệu từng tay...</div>
      </div>
    </div>

    <div class="hist-box hidden" id="boxCau">
      <div class="hist-head">
        <h4>Bảng cầu chi tiết</h4>
        <span class="tbl-chip" id="chipCau">—</span>
      </div>
      <div class="road-wrap">
        <div class="road-grid" id="beadRoadGrid"></div>
      </div>
    </div>
  </section>

  <div class="section-head"><h3>📊 TRUNG TÂM PHÂN TÍCH</h3><span>Dữ liệu cập nhật tự động</span></div>
  <section class="actions">
    <button class="action" onclick="openEndpoint('/api/dudoan','Dự đoán tất cả bàn')"><span class="ico">🎯</span><b>Dự đoán tất cả bàn</b><small>Banker / Player và độ tin cậy</small></button>
    <button class="action" onclick="openEndpoint('/api/thongke','Thống kê đúng / sai')"><span class="ico">📈</span><b>Thống kê đúng / sai</b><small>Tỉ lệ chính xác và chuỗi sai</small></button>
    <button class="action" onclick="openEndpoint('/tables','Tất cả bàn hiện có')"><span class="ico">🎲</span><b>Tất cả bàn hiện có</b><small>Danh sách bàn và độ dài cầu</small></button>
    <button class="action" onclick="openEndpoint('/api/session/login?refresh=1','Làm mới Login / Game URL')"><span class="ico">🔑</span><b>Login lấy Game URL</b><small>Gọi login mở phiên mới</small></button>
  </section>

  <div class="section-head"><h3>🔎 TRA CỨU BÀN</h3><span>Nhập mã bàn để xem riêng</span></div>
  <div class="lookup">
    <input id="tableId" placeholder="Nhập mã bàn, ví dụ: Baccarat C06" autocomplete="off">
    <button class="primary" onclick="lookup('dudoan')">Dự đoán</button>
    <button class="primary" onclick="lookup('thongke')">Thống kê</button>
  </div>

  <section class="result" id="result">
    <div class="result-head"><b id="resultTitle">Kết quả</b><button class="close" onclick="closeResult()">Đóng ✕</button></div>
    <div class="pills" id="resultPills">
      <span class="pill">BANKER / PLAYER</span>
      <span class="pill">BCR ANALYTICS</span>
    </div>
    <div id="resultLinkBox" style="display:none;margin:8px 0 10px;gap:7px;flex-wrap:wrap;align-items:center">
      <input id="resultLink" readonly style="flex:1;min-width:180px;background:#0d0d11;border:1px solid var(--line);border-radius:9px;padding:8px 11px;color:var(--gold);font:11.5px/1.4 ui-monospace,monospace">
      <button class="mini-btn" onclick="copyResultLink(this)">Copy link</button>
      <a id="resultOpen" target="_blank" class="mini-btn" style="text-decoration:none;display:inline-flex;align-items:center">Mở JSON</a>
    </div>
    <pre id="resultBody">Đang tải...</pre>
  </section>

  <footer class="note">BCR INTELLIGENCE · Chỉ mang tính chất tham khảo, không đảm bảo kết quả.</footer>
</div>

<script>
const $ = id => document.getElementById(id);
let currentTable = '';

function fmtUptime(s) {
  s = Math.floor(s || 0);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? h + 'h ' + m + 'm' : m + 'm ' + (s % 60) + 's';
}

function setStatus(ok, text) {
  const el = $('healthText');
  const box = el.parentElement;
  const dot = $('dot');
  el.textContent = text;
  if (ok) {
    box.style.borderColor = '#285744';
    box.style.background = '#10251f';
    box.style.color = '#80e2b7';
    if (dot) {
      dot.style.background = 'var(--green)';
      dot.style.boxShadow = '0 0 10px var(--green)';
    }
  } else {
    box.style.borderColor = '#7a3b3b';
    box.style.background = '#2a1515';
    box.style.color = '#ff8a8a';
    if (dot) {
      dot.style.background = 'var(--red)';
      dot.style.boxShadow = '0 0 10px var(--red)';
    }
  }
}

async function getJSON(url) {
  const r = await fetch(url, { headers: { 'Accept': 'application/json', 'Cache-Control': 'no-cache' } });
  let j;
  try { j = await r.json(); } catch (_) {
    throw Error('Máy chủ trả về dữ liệu không hợp lệ');
  }
  if (!r.ok || j.success === false) {
    throw Error(j.error || 'Không thể tải dữ liệu');
  }
  return j;
}

function switchSubTab(tab) {
  $('btnTabCau').classList.toggle('active', tab === 'cau');
  $('btnTabHist').classList.toggle('active', tab === 'hist');
  $('boxCau').classList.toggle('hidden', tab !== 'cau');
  $('boxHist').classList.toggle('hidden', tab !== 'hist');
}

function renderBeadRoad(seq) {
  const grid = $('beadRoadGrid');
  grid.innerHTML = '';
  const items = (seq || []).slice(-60);
  const cells = Math.max(60, Math.ceil(items.length / 6) * 6);
  for (let i = 0; i < cells; i++) {
    const c = items[i];
    const div = document.createElement('div');
    if (c) { div.className = `r-cell ${c}`; div.textContent = c; }
    else { div.className = 'r-cell empty'; }
    grid.appendChild(div);
  }
}

function renderTableHistory(d) {
  const tbl = d.table || '—';
  $('chipHist').textContent = tbl;
  $('chipCau').textContent = tbl;

  const beads = $('recentBeads');
  beads.innerHTML = '';
  const recent14 = d.recent_14 || [];
  recent14.forEach((c, idx) => {
    const s = document.createElement('span');
    s.className = `bead ${c}` + (idx === recent14.length - 1 ? ' last' : '');
    s.textContent = c;
    beads.appendChild(s);
  });

  const np = d.next_prediction;
  const badge = $('nextBadge');
  if (np) {
    const nextLabel = np.code === 'B' ? 'Banker' : 'Player';
    $('signalText').innerHTML = `Tay kế tiếp · <span>${nextLabel} ${np.conf}%</span> (B ${np.probB}% / P ${np.probP}%)`;
    badge.className = `side-pill ${np.code}`;
    badge.innerHTML = `<span class="s-dot">${np.code}</span>${nextLabel} ${np.conf}%`;
  } else {
    $('signalText').textContent = 'Chưa đủ dữ liệu dự đoán';
    badge.textContent = '—';
  }

  const pct = Math.min(100, Math.max(0, Number(d.accuracy || 0)));
  const circ = 150.8;
  $('accRing').style.strokeDashoffset = circ - (pct / 100) * circ;
  $('accPct').textContent = Math.round(pct) + '%';
  $('accFrac').textContent = `${d.correct ?? 0}/${d.evaluated_hands ?? 0}`;
  $('bankerStat').textContent = `${d.banker_hits ?? 0}/${d.banker_total ?? 0}`;
  $('streakStat').textContent = `${d.max_win_streak ?? 0} ván`;

  const hands = d.hands || [];
  if (!hands.length) {
    $('handsList').innerHTML = '<div style="padding:18px;text-align:center;color:var(--muted);font-size:12.5px">Chưa có cầu cho bàn này. Hãy bấm "Login lấy Game URL", mở game_url để lấy danh sách bàn rồi đẩy qua /api/ingest (hoặc đặt BCR_TABLES_URL).</div>';
  } else {
    $('handsList').innerHTML = hands.map(h => {
      const pLbl = h.du_doan_code === 'B' ? 'Banker' : 'Player';
      const aLbl = h.ket_qua_code === 'B' ? 'Banker' : (h.ket_qua_code === 'P' ? 'Player' : 'Tie');
      const chk = h.dung === true ? '<span class="chk win">✓</span>'
                : (h.dung === false ? '<span class="chk lose">✕</span>' : '<span class="chk tie">Hòa</span>');
      return `
        <div class="t-row">
          <div><div class="van-t">Ván ${h.van}</div><div class="van-s">Tin cậy ${h.conf}%</div></div>
          <div class="p-cell"><span class="side-pill ${h.du_doan_code}"><span class="s-dot">${h.du_doan_code}</span>${pLbl}</span></div>
          <div class="p-cell"><span class="side-pill ${h.ket_qua_code}"><span class="s-dot">${h.ket_qua_code}</span>${aLbl}</span></div>
          <div class="c-cell">${chk}</div>
        </div>
      `;
    }).join('');
  }

  renderBeadRoad(d.full_seq || recent14);
}

async function loadTableHistory(tableId) {
  if (!tableId) return;
  try {
    const res = await getJSON('/api/history?table=' + encodeURIComponent(tableId));
    renderTableHistory(res);
  } catch (e) {
    $('handsList').innerHTML = `<div style="padding:18px;text-align:center;color:#ff8a8a;font-size:12.5px">${e.message}</div>`;
  }
}

async function onSelectTable(val) {
  currentTable = val;
  await loadTableHistory(val);
}

async function refreshAll(manual = false) {
  let health = null;
  const q = manual ? '?force=1' : '';
  try {
    health = await getJSON('/health' + q);
    $('uptime').textContent = fmtUptime(health.uptime);
    $('cache').textContent = health.cache_age == null ? '—' : health.cache_age + 's';
  } catch (e) {
    $('uptime').textContent = '—';
    $('cache').textContent = '—';
    setStatus(false, 'Đang gián đoạn');
    return;
  }

  try {
    const dd = await getJSON('/api/dudoan' + q);
    const list = dd.data || [];
    $('tables').textContent = dd.count ?? list.length ?? 0;
    setStatus(true, dd.source === 'stale' ? 'Dữ liệu cache cũ' : 'Hệ thống hoạt động');

    if (list.length) {
      if (!currentTable || !list.some(x => String(x.table) === String(currentTable))) {
        currentTable = String(list[0].table);
      }
      const sel = $('tableSelect');
      sel.innerHTML = list.map(t => {
        const lbl = t.du_doan === 'BANKER' ? `Banker ${t.confidence ?? 0}%` : (t.du_doan ? `Player ${t.confidence ?? 0}%` : 'Chờ cầu');
        const len = (t.result || '').length;
        return `<option value="${t.table}">Bàn ${t.table} • ${lbl} (${len} ván)</option>`;
      }).join('');
      sel.value = currentTable;

      await loadTableHistory(currentTable);
    } else {
      $('tableSelect').innerHTML = '<option value="">Chưa có bàn nào</option>';
      renderTableHistory({ table: '—', recent_14: [], hands: [] });
    }
  } catch (e) {
    $('tables').textContent = health.cached_tables ?? '—';
    setStatus(false, 'Upstream lỗi');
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

function copyResultLink(btn) {
  const input = $('resultLink');
  input.select();
  input.setSelectionRange(0, 99999);
  navigator.clipboard.writeText(input.value).then(() => {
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

async function lookup(kind) {
  const id = $('tableId').value.trim();
  if (!id) {
    $('tableId').focus();
    return;
  }
  currentTable = id;
  const sel = $('tableSelect');
  for (const opt of sel.options) {
    if (opt.value.toUpperCase() === id.toUpperCase()) {
      sel.value = opt.value;
      currentTable = opt.value;
      break;
    }
  }
  loadTableHistory(currentTable);

  const path = kind === 'dudoan' ? '/api/dudoan?table=' : '/api/thongke?table=';
  const fullPath = path + encodeURIComponent(id);
  await openEndpoint(fullPath, (kind === 'dudoan' ? 'Dự đoán bàn ' : 'Thống kê bàn ') + id);
}

$('tableId').addEventListener('keydown', e => {
  if (e.key === 'Enter') lookup('dudoan');
});

function downloadHtmlReport() {
  const q = currentTable ? ('?table=' + encodeURIComponent(currentTable) + '&download=1') : '?download=1';
  window.open('/report.html' + q, '_blank');
}

refreshAll();
setInterval(() => refreshAll(false), 15000);
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return Response(HOME_HTML, mimetype="text/html; charset=utf-8")


@app.route("/api/session/login", methods=["GET", "POST"])
def api_session_login():
    body = request.get_json(silent=True) if request.method == "POST" else {}
    body = body if isinstance(body, dict) else {}
    force_refresh = (
        request.args.get("refresh") in ("1", "true", "yes")
        or bool(body.get("refresh"))
        or request.method == "POST"
        or not _session_state.get("game_url")
    )

    if not force_refresh:
        with _lock:
            if _session_state.get("game_url"):
                return _json_response({
                    "success": True,
                    "source": "session_cache",
                    "game_url": _session_state["game_url"],
                    "socket_url": _session_state["socket_url"],
                    "updated_at": _session_state["updated_at"],
                })

    ok, res = perform_login(overrides=body)
    if not ok:
        return _json_response({"success": False, "error": res}, status=502)

    return _json_response({
        "success": True,
        "source": "fresh_login",
        **res,
    })


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    if INGEST_TOKEN:
        provided = (
            request.headers.get("X-Ingest-Token")
            or request.headers.get("Authorization", "").replace("Bearer ", "", 1)
            or ""
        ).strip()
        if provided != INGEST_TOKEN:
            return jsonify({"success": False, "error": "Unauthorized ingest token"}), 401

    body = request.get_json(silent=True)
    if body is None:
        return jsonify({"success": False, "error": "Invalid JSON body"}), 400

    items = _extract_table_list(body)
    if not items and isinstance(body, dict):
        items = [body]

    saved = 0
    saved_tables = []
    with _lock:
        for item in items:
            norm = _normalize_table_item(item)
            if norm:
                _pushed_tables[norm["table"].upper()] = norm
                saved += 1
                saved_tables.append(norm["table"])

    if saved == 0:
        return jsonify({"success": False, "error": "Không có dữ liệu bàn hợp lệ để cập nhật"}), 400

    return jsonify({
        "success": True,
        "saved": saved,
        "tables": saved_tables,
        "total_pushed": len(_pushed_tables),
    })


@app.route("/report.html", methods=["GET", "POST"])
def report_html():
    download = request.args.get("download") in ("1", "true", "yes")
    raw_seq = request.args.get("result", "")
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        raw_seq = body.get("result") or request.form.get("result", raw_seq)

    if str(raw_seq).strip():
        seq = _seq(raw_seq)
        hist = _history_for_seq(seq)
        page = _build_report_html(f"Báo cáo HTML ({len(seq)} ván)", hist)
        resp = Response(page, mimetype="text/html; charset=utf-8")
        if download:
            resp.headers["Content-Disposition"] = 'attachment; filename="bcr-report.html"'
        return resp

    tables, src = _fetch_tables()
    if tables is None:
        return Response(f"Lỗi kết nối upstream: {src}", status=502, mimetype="text/plain; charset=utf-8")

    table_q = (request.args.get("table") or "").strip()
    if table_q:
        match = next((t for t in tables if str(t.get("table", "")).upper() == table_q.upper()), None)
        if not match:
            return Response(f"Không thấy bàn {table_q}", status=404, mimetype="text/plain; charset=utf-8")
    else:
        if not tables:
            return Response("Không có dữ liệu bàn", status=404, mimetype="text/plain; charset=utf-8")
        match = tables[0]

    seq = _seq(match.get("result", ""))
    hist = _history_for_seq(seq)
    tname = match.get("table")
    page = _build_report_html(f"Báo cáo HTML - Bàn {tname}", hist)
    resp = Response(page, mimetype="text/html; charset=utf-8")
    if download:
        resp.headers["Content-Disposition"] = f'attachment; filename="bcr-ban-{tname}.html"'
    return resp


@app.route("/health", methods=["GET"])
def health():
    force = request.args.get("force") in ("1", "true", "yes")
    if force:
        _fetch_tables(force=True)
    with _lock:
        cached_cnt = len(_cache["data"]) if _cache["data"] else 0
        cache_age = int(time.time() - _cache["ts"]) if _cache["ts"] else None
        pushed_cnt = len(_pushed_tables)
        has_game_url = bool(_session_state.get("game_url"))
        session_updated = _session_state.get("updated_at")
        last_login_err = _session_state.get("last_error")

    return jsonify({
        "status": "ok",
        "uptime": int(time.time() - _START_TIME),
        "cached_tables": cached_cnt,
        "pushed_tables": pushed_cnt,
        "cache_age": cache_age,
        "tables_url_configured": bool(TABLES_URL),
        "login_configured": bool(GAME_TOKEN and GAME_NEW_JWT),
        "has_game_url": has_game_url,
        "session_updated_at": session_updated,
        "last_login_error": last_login_err,
    })


@app.route("/warmup", methods=["GET"])
def warmup():
    return jsonify({"status": "awake", "ts": int(time.time())})


@app.route("/tables", methods=["GET"])
def list_tables():
    force = request.args.get("force") in ("1", "true", "yes")
    tables, src = _fetch_tables(force=force)
    if tables is None:
        msg = "Không kết nối được upstream" if "error:" in str(src) else src
        return jsonify({"success": False, "error": msg}), 502

    with _lock:
        game_url = _session_state.get("game_url")

    return jsonify({
        "success": True,
        "source": src,
        "count": len(tables),
        "game_url": game_url,
        "data": [
            {
                "table": t.get("table"),
                "status": t.get("status", "active"),
                "shoeId": t.get("shoeId", ""),
                "round": t.get("round", ""),
                "length": len(_seq(t.get("result", ""))),
                "result": t.get("result", ""),
                "last_result": str(t.get("result", ""))[-5:],
            }
            for t in tables
        ],
    })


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

    table_q = (request.args.get("table") or "").strip()
    if table_q:
        match = next((t for t in tables if str(t.get("table", "")).upper() == table_q.upper()), None)
        if not match:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404
    else:
        if not tables:
            return _json_response({"success": True, "source": src, "table": None, **_history_for_seq([])})
        match = tables[0]

    seq = _seq(match.get("result", ""))
    hist = _history_for_seq(seq)
    return _json_response({"success": True, "source": src, "table": match.get("table"), **hist})


@app.route("/api/dudoan", methods=["GET"])
def api_dudoan():
    force = request.args.get("force") in ("1", "true", "yes")
    tables, src = _fetch_tables(force=force)
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    table_q = (request.args.get("table") or "").strip()
    if table_q:
        tables = [t for t in tables if str(t.get("table", "")).upper() == table_q.upper()]
        if not tables:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404

    limit_q = request.args.get("limit")
    if limit_q is not None:
        lim = _safe_int(limit_q, None)
        if lim is not None:
            tables = tables[: max(1, lim)]

    out = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        p = _predict_for_seq(seq)
        if not p:
            du_doan = conf = prob_b = prob_p = None
        else:
            du_doan = "BANKER" if p["rec"] == "B" else "PLAYER"
            conf = _round(p["conf"] * 100)
            prob_b = _round(p["probB"] * 100)
            prob_p = _round(p["probP"] * 100)

        out.append({
            "table": t.get("table"),
            "result": t.get("result", ""),
            "shoeId": t.get("shoeId", ""),
            "round": t.get("round", ""),
            "history_length": len(seq),
            "du_doan": du_doan,
            "confidence": conf,
            "probB": prob_b,
            "probP": prob_p,
        })

    return _json_response({"success": True, "source": src, "count": len(out), "data": out})


@app.route("/api/thongke", methods=["GET"])
def api_thongke():
    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    table_q = (request.args.get("table") or "").strip()
    if table_q:
        tables = [t for t in tables if str(t.get("table", "")).upper() == table_q.upper()]
        if not tables:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404

    limit_q = request.args.get("limit")
    if limit_q is not None:
        lim = _safe_int(limit_q, None)
        if lim is not None:
            tables = tables[: max(1, lim)]

    sort_by = (request.args.get("sort") or "acc").lower()

    stats = []
    for t in tables:
        seq = _seq(t.get("result", ""))
        r = _thongke_for_seq(seq)
        if not r:
            continue
        correct, wrong, total, max_streak = r
        acc = (correct / total * 100.0) if total > 0 else 0.0

        stats.append({
            "bàn": t.get("table"),
            "lịch_sử": len(seq),
            "đúng": f"{correct} ✅",
            "sai": f"{wrong} ❌",
            "tổng": total,
            "_acc_num": round(acc, 4),
            "tỉ_lệ": f"{_round(acc)}%",
            "chuỗi_sai": max_streak,
        })

    if sort_by == "total":
        stats.sort(key=lambda x: x["tổng"], reverse=True)
    else:
        stats.sort(key=lambda x: x["_acc_num"], reverse=True)

    for s in stats:
        s.pop("_acc_num", None)

    return _json_response({"success": True, "source": src, "count": len(stats), "data": stats})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    window_size = WINDOW_SIZE
    table_name = None

    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        seq = _seq(body.get("result", ""))
        window_size = max(1, _safe_int(body.get("window_size"), WINDOW_SIZE))
        if not seq:
            return jsonify({"success": False, "error": "Thiếu hoặc sai 'result'"}), 400
        source = "body"
    else:
        table_q = (request.args.get("table") or "").strip()
        window_size = max(1, _safe_int(request.args.get("window_size"), WINDOW_SIZE))
        tables, src = _fetch_tables()
        if tables is None:
            return jsonify({"success": False, "error": src}), 502
        source = src

        if table_q:
            match = next((t for t in tables if str(t.get("table", "")).upper() == table_q.upper()), None)
            if not match:
                return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404
            seq = _seq(match.get("result", ""))
            table_name = match.get("table")
        else:
            best, best_res = None, None
            for t in tables:
                t_seq = _seq(t.get("result", ""))
                res = backtest(t_seq, window_size=window_size, warmup=1)
                if res and (best_res is None or res.get("accuracy", 0) > best_res.get("accuracy", 0)):
                    best, best_res = t, res
            if not best:
                return jsonify({"success": False, "error": "Không có bàn có lịch sử"}), 404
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
        res = backtest(
            seq,
            window_size=max(1, _safe_int(body.get("window_size"), WINDOW_SIZE)),
            warmup=max(1, _safe_int(body.get("warmup"), 1)),
        )
        if not res:
            return jsonify({"success": False, "error": "Không đủ dữ liệu"}), 400
        return _json_response({"success": True, **res})

    tables, src = _fetch_tables()
    if tables is None:
        return jsonify({"success": False, "error": src}), 502

    table_q = (request.args.get("table") or "").strip()
    top_q = request.args.get("top")

    if table_q:
        match = next((t for t in tables if str(t.get("table", "")).upper() == table_q.upper()), None)
        if not match:
            return jsonify({"success": False, "error": f"Không thấy bàn {table_q}"}), 404
        res = backtest(_seq(match.get("result", "")), warmup=1)
        if not res:
            return jsonify({"success": False, "error": "Bàn chưa có lịch sử"}), 400
        return _json_response({"success": True, "source": src, "table": match.get("table"), **res})

    results = []
    for t in tables:
        res = backtest(_seq(t.get("result", "")), warmup=1)
        if res:
            results.append({"table": t.get("table"), **res})
    results.sort(key=lambda x: x.get("accuracy", 0), reverse=True)

    if top_q is not None:
        top_n = _safe_int(top_q, None)
        if top_n is not None:
            results = results[: max(1, top_n)]

    return _json_response({"success": True, "source": src, "count": len(results), "results": results})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting BCR API on port %d (login=%s, tables_url=%s)", port, LOGIN_URL, TABLES_URL or "<none>")
    app.run(host="0.0.0.0", port=port, debug=False)
