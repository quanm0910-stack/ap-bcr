# -*- coding: utf-8 -*-
"""
SmartBCRPredictor - Thuật toán dự đoán ĐỒNG BỘ với crackbcrv3.html
  • Tín hiệu gộp: bệt (sigBet) + mẫu 2..6 (sigPattern) + Markov bậc 1..3
                  + nghiêng 20/40/80 (sigDrift)
  • Báo "Lót Hoà" chỉ khi cầu nổi thật đậm (isStrongPattern):
        - Bệt ≥ 5 tay liên tiếp (bỏ qua Hòa)
        - Cầu 1-1 ≥ 6 tay luân phiên
        - Cầu 2-2 nổi đậm (≥ 6 tay) kèm conf ≥ 68%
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

    # ------------------------------------------------------------------
    # Nhóm tín hiệu (đồng bộ với crackbcrv3.html)
    # ------------------------------------------------------------------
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
        """Độ nghiêng cục bộ: đoạn gần nhất đang lệch về bên nào thì bẻ nhẹ."""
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

    # ------------------------------------------------------------------
    # Phát hiện "cầu nổi thật đậm" → báo Lót Hoà
    # ------------------------------------------------------------------
    def _is_strong_pattern(self, sides, conf):
        s_no_tie = [c for c in sides if c != "T"]
        if len(s_no_tie) < 5:
            return False

        # 1. Bệt thật đậm >= 5 tay liên tiếp
        last = s_no_tie[-1]
        run = 1
        for i in range(len(s_no_tie) - 2, -1, -1):
            if s_no_tie[i] == last:
                run += 1
            else:
                break
        if run >= 5:
            return True

        # 2. Cầu 1-1 thật đậm >= 6 tay luân phiên
        if len(s_no_tie) >= 6:
            tail6 = s_no_tie[-6:]
            if all(tail6[i] != tail6[i - 1] for i in range(1, 6)):
                return True

        # 3. Cầu 2-2 nổi đậm kèm conf >= 68%
        if conf >= 68 and len(s_no_tie) >= 6:
            t = s_no_tie[-6:]
            if (t[0] == t[1] and t[2] == t[3] and t[4] == t[5]
                    and t[1] != t[2] and t[3] != t[4]):
                return True

        return False

    # ------------------------------------------------------------------
    # Gộp mọi tín hiệu → pick + conf + cờ Lót Hoà
    # ------------------------------------------------------------------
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
            return {"pick": pick, "conf": 52, "cau": "cân bằng",
                    "lot_hoa": False, "signals": []}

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
            "lot_hoa": self._is_strong_pattern(sides, conf),
            "signals": [c["name"] for c in cands],
        }

    # ------------------------------------------------------------------
    # API chính: predict()
    # ------------------------------------------------------------------
    def predict(self):
        sides = list(self.history)
        res = self._predict_next_signal(sides)
        rec = res["pick"]
        prob = 0.5 + (res["conf"] / 100.0 - 0.5) * 0.9  # map conf→prob tương đối

        tie_warning = None
        if res["lot_hoa"]:
            tie_warning = {
                "code": "LOT_HOA",
                "confidence": res["conf"],
                "reason": f"Cầu nổi đậm ({res['cau']}) → báo Lót Hoà",
                "signals": res["signals"],
            }
        self.last_tie_warning = tie_warning
        self.last_signals = res["signals"]

        self.prediction_log.append({
            "evaluated": False, "actual": None,
            "pick": rec, "conf": res["conf"],
        })

        return {
            "rec": rec,
            "probB": prob if rec == "B" else 1.0 - prob,
            "probP": 1.0 - prob if rec == "B" else prob,
            "conf": res["conf"] / 100.0,
            "cau": res["cau"],
            "scores": {},  # giữ key rỗng để tương thích với code gọi cũ
            "weights": {},
            "signals": list(res["signals"]),
            "tie": tie_warning,
            "lot_hoa": res["lot_hoa"],
        }


# ----------------------------------------------------------------------
# Backtest (giữ nguyên chữ ký để tương thích)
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
