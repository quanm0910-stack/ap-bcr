# -*- coding: utf-8 -*-
"""
SmartBCRPredictor
  • Dự đoán B/P: thuật toán gộp tín hiệu ĐỒNG BỘ với crackbcrv3.html
        sigBet + sigPattern(2..6) + sigMarkov(1..3) + sigDrift(20/40/80)
  • Lót Hoà: GIỮ NGUYÊN logic gốc của bản .py
        detect_tie_warning() với cầu 123 / 2112 / 11 dài / 22 / bệt ≥5
        ngưỡng tối thiểu 16%, chống lặp bằng _last_tie_key
"""


class SmartBCRPredictor:
    def __init__(self, window_size=20, ignore_tie_for_trend=True, learning_rate=0.05):
        self.history = []
        self.window_size = max(1, int(window_size))
        self.ignore_tie_for_trend = ignore_tie_for_trend
        self.learning_rate = learning_rate
        self.prediction_log = []
        self.last_signals = []
        self.last_tie_warning = None
        self._last_tie_key = None

    # ------------------------------------------------------------------
    # Quản lý lịch sử
    # ------------------------------------------------------------------
    def add_result(self, result):
        r = str(result).upper().strip()
        if r not in ("B", "P", "T"):
            return
        if self.prediction_log:
            last = self.prediction_log[-1]
            if not last["evaluated"]:
                last["evaluated"] = True
                last["actual"] = r
        self.history.append(r)

    def load_history(self, results):
        for r in results:
            self.add_result(r)

    # ==================================================================
    # THUẬT TOÁN BẮT HÒA (BCR) — GIỮ NGUYÊN BẢN GỐC .PY
    # ==================================================================
    def detect_tie_warning(self):
        """
        Chỉ báo lót Hòa khi gặp CẦU KHUÔN chuẩn + tín hiệu đủ mạnh + chống lặp.
        Trả về dict {code, confidence, reason, signals} hoặc None.
        """
        raw = [r for r in self.history if r in ("B", "P", "T")]
        seq_bp = "".join(r for r in raw if r in ("B", "P"))
        if len(seq_bp) < 4:
            self._last_tie_key = None
            return None

        signals = []
        best_conf = None
        best_code = None
        best_reason = None
        best_key = None

        def _add(code, conf, reason, sig, key):
            nonlocal best_conf, best_code, best_reason, best_key
            signals.append(sig)
            if best_conf is None or conf > best_conf:
                best_conf = conf
                best_code = code
                best_reason = reason
                best_key = key

        # ① Cầu 123 — cầu khuôn mạnh (conf 20)
        pat_123 = [
            "BPPBBBBB", "PBBPPPPP",
            "BPPBBBB", "PBBPPPP",
            "BPPBBB", "PBBPPP",
        ]
        matched_123 = False
        for p in pat_123:
            if seq_bp.endswith(p):
                matched_123 = True
                _add("cau_123", 20, f"Cầu 123 ({seq_bp[-len(p):]})",
                     f"cau_123:{p}", f"123|{p}")
                break

        # ② Cầu 2112 — cầu khuôn mạnh (conf 19)
        pat_2112 = ["PPBPBB", "BBPBPP"]
        for p in pat_2112:
            if seq_bp.endswith(p):
                _add("cau_2112", 19, f"Cầu 2112 ({seq_bp[-len(p):]})",
                     f"cau_2112:{p}", f"2112|{p}")
                break

        # ③ Cầu 11 — CHỈ nhận cầu đảo 1-1 KÉO DÀI (≥5 nhịp)
        pat_11_strong = ["BPBPB", "PBPBP"]
        for p in pat_11_strong:
            if seq_bp.endswith(p):
                _add("cau_11", 18, f"Cầu 11 dài ({seq_bp[-len(p):]})",
                     f"cau_11:{p}", f"11|{p}")
                break

        # ④ Cầu 22 — cầu khuôn (conf 16), bỏ qua nếu đã khớp 123
        if not matched_123:
            pat_22 = ["BBPP", "PPBB"]
            for p in pat_22:
                if seq_bp.endswith(p):
                    _add("cau_22", 16, f"Cầu 22 ({seq_bp[-len(p):]})",
                         f"cau_22:{p}", f"22|{p}")
                    break

        # ⑤ Cầu Bệt — chỉ báo khi bệt đủ dài (streak >= 5)
        streak = 0
        last = seq_bp[-1]
        for ch in reversed(seq_bp):
            if ch == last:
                streak += 1
            else:
                break
        if streak >= 5:
            conf_bet = 14 + min(streak - 5, 6)   # 14~20
            side_name = "B" if last == "B" else "P"
            _add("cau_bet", conf_bet,
                 f"Cầu Bệt {side_name}×{streak} (sau tay thứ 5)",
                 f"cau_bet:{last}x{streak}", f"bet|{last}|{streak}")

        # Không khớp cầu khuôn nào → không báo
        if best_conf is None:
            self._last_tie_key = None
            return None

        # Siết ngưỡng tối thiểu: dưới 16% không báo
        if best_conf < 16:
            self._last_tie_key = None
            return None

        best_conf = min(best_conf, 26)

        # ===== CHỐNG LẶP: cùng một key thì không báo lại =====
        if self._last_tie_key == best_key:
            return None
        self._last_tie_key = best_key

        return {
            "code": best_code,
            "confidence": best_conf,
            "reason": best_reason,
            "signals": signals,
        }

    # ==================================================================
    # THUẬT TOÁN DỰ ĐOÁN B/P — ĐỒNG BỘ crackbcrv3.html
    # ==================================================================
    def _sig_bet(self, s):
        """Bệt: nếu đang bệt ≥ 3 thì bẻ sang bên kia, còn lại bám bệt."""
        if not s:
            return None
        last = s[-1]
        n = 1
        for i in range(len(s) - 2, -1, -1):
            if s[i] == last:
                n += 1
            else:
                break
        pick = ("P" if last == "B" else "B") if n >= 3 else last
        w = 1.5 if n >= 4 else (1.1 if n >= 3 else 0.6)
        return {"pick": pick, "w": w, "name": f"bệt {last} {n}"}

    def _sig_pattern(self, s, m):
        """Mẫu nhịp độ dài m: dò đuôi m tay đã từng xuất hiện và xem tay kế tiếp."""
        if len(s) < m + 3:
            return None
        suf = "".join(s[-m:])
        cB = cP = hits = 0
        for i in range(len(s) - m):
            if "".join(s[i:i + m]) == suf:
                nx = s[i + m]
                if nx == "B":
                    cB += 1
                elif nx == "P":
                    cP += 1
                hits += 1
        if hits < 2:
            return None
        pick = "B" if cB >= cP else "P"
        w = min(1.6, (abs(cB - cP) / hits) * 1.6 + 0.2)
        return {"pick": pick, "w": w, "name": f"mẫu {m}"}

    def _sig_markov(self, s, order):
        """Markov bậc order trên chuỗi B/P."""
        if len(s) <= order + 1:
            return None
        last = "".join(s[-order:])
        cB = cP = 0
        for i in range(order, len(s)):
            if "".join(s[i - order:i]) == last:
                nx = s[i]
                if nx == "B":
                    cB += 1
                elif nx == "P":
                    cP += 1
        tot = cB + cP
        if tot < 3:
            return None
        pick = "B" if cB >= cP else "P"
        w = min(2.0, (abs(cB - cP) / tot) * 1.8 + tot * 0.06)
        return {"pick": pick, "w": w, "name": f"markov{order}"}

    def _sig_drift(self, s, win):
        """Độ nghiêng cục bộ: đoạn gần nhất lệch bên nào thì bẻ nhẹ."""
        seg = s[-win:]
        if len(seg) < max(8, win * 0.5):
            return None
        b = sum(1 for c in seg if c == "B")
        p = len(seg) - b
        if b == p:
            return None
        pick = "P" if b > p else "B"
        w = min(1.5, abs(b - p) / len(seg) * 2)
        return {"pick": pick, "w": w, "name": f"nghiêng {win}"}

    def _predict_next_signal(self, sides):
        s = [c for c in sides if c != "T"]
        cands = []

        def push(x):
            if x and x["w"] > 0:
                cands.append(x)

        push(self._sig_bet(s))
        for m in (2, 3, 4, 5, 6):
            push(self._sig_pattern(s, m))
        for o in (1, 2, 3):
            push(self._sig_markov(s, o))
        for w in (20, 40, 80):
            push(self._sig_drift(s, w))

        if not cands:
            pick = "P" if (s and s[-1] == "B") else "B"
            return {"pick": pick, "conf": 52, "cau": "cân bằng", "signals": []}

        vB = sum(c["w"] for c in cands if c["pick"] == "B")
        vP = sum(c["w"] for c in cands if c["pick"] == "P")
        tot = vB + vP
        pick = "B" if vB >= vP else "P"
        conf = round(50 + min(24, (abs(vB - vP) / tot) * 45)) if tot > 0 else 52
        top = sorted(cands, key=lambda x: -x["w"])[0]
        return {
            "pick": pick,
            "conf": conf,
            "cau": top["name"],
            "signals": [c["name"] for c in cands],
        }

    # ------------------------------------------------------------------
    # API chính: predict()
    # ------------------------------------------------------------------
    def predict(self):
        sides = list(self.history)

        # 1) Dự đoán B/P theo thuật toán đồng bộ HTML
        bp_res = self._predict_next_signal(sides)
        rec = bp_res["pick"]
        conf = bp_res["conf"]
        prob = 0.5 + (conf / 100.0 - 0.5) * 0.9
        probB = prob if rec == "B" else 1.0 - prob
        probP = 1.0 - probB

        # 2) Lót Hoà: GIỮ NGUYÊN hàm gốc .py
        tie_warning = self.detect_tie_warning()
        self.last_tie_warning = tie_warning
        self.last_signals = bp_res["signals"]

        self.prediction_log.append({
            "evaluated": False, "actual": None,
            "pick": rec, "conf": conf,
        })

        return {
            "rec": rec,
            "probB": probB,
            "probP": probP,
            "conf": conf / 100.0,
            "cau": bp_res["cau"],
            "scores": {},        # giữ key rỗng để tương thích code gọi cũ
            "weights": {},
            "signals": list(bp_res["signals"]),
            "tie": tie_warning,          # {code, confidence, reason, signals} hoặc None
            "lot_hoa": bool(tie_warning) # cờ bool tiện cho UI / API
        }


# ----------------------------------------------------------------------
# Backtest (giữ nguyên chữ ký)
# ----------------------------------------------------------------------
def backtest(seq, window_size=15, warmup=1):
    seq = [c for c in str(seq).upper() if c in ("B", "P", "T")]
    if not seq:
        return None
    eff_warmup = min(max(1, int(warmup)), len(seq))
    pred = SmartBCRPredictor(window_size=window_size)
    pred.load_history(seq[:eff_warmup])
    correct, total = 0, 0
    for i in range(eff_warmup, len(seq)):
        out = pred.predict()
        actual = seq[i]
        if actual != "T":
            total += 1
            if out["rec"] == actual:
                correct += 1
        pred.add_result(actual)
    acc = (correct / total * 100) if total else 0.0
    return {
        "accuracy": round(acc, 2),
        "correct": correct,
        "wrong": total - correct,
        "total": total,
        "length": len(seq),
        "warmup": eff_warmup,
    }
