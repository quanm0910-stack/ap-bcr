# -*- coding: utf-8 -*-
"""SmartBCRPredictor - Bộ nhận diện cầu & quy tắc theo ttbcr.txt
   + Thuật toán bắt hòa (BCR) - detect_tie_warning (bản siết tín hiệu mạnh)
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
        self._last_tie_key = None          # chống báo lặp cùng một cầu
        self.weights = {
            "markov": 0.20,
            "streak_road": 0.25,
            "column_shoe": 0.20,
            "derived_bigroad": 0.20,
            "short_momentum": 0.15,
        }

    def add_result(self, result):
        r = str(result).upper().strip()
        if r not in ("B", "P", "T"):
            return
        if self.prediction_log:
            last = self.prediction_log[-1]
            if not last["evaluated"]:
                self._update_weights(last["scores"], r)
                last["evaluated"] = True
                last["actual"] = r
        self.history.append(r)

    def load_history(self, results):
        for r in results:
            self.add_result(r)

    def _opp(self, side):
        return "P" if side == "B" else "B"

    # =====================================================================
    # ===== THUẬT TOÁN BẮT HÒA (BCR) - BẢN SIẾT TÍN HIỆU MẠNH ============
    # =====================================================================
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
        #    Phải khớp đủ đuôi nhịp 1-2-3 rõ ràng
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

        # ③ Cầu 11 — CHỈ nhận cầu đảo 1-1 KÉO DÀI (≥5 nhịp), không nhận BPB/PBP ngắn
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

        # ⑤ Cầu Bệt — chỉ báo khi bệt đủ dài (streak >= 5) để tránh nhiễu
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

    # =====================================================================
    # ===== CÁC HÀM SCORE B/P ==============================================
    # =====================================================================
    def _build_columns(self, seq):
        cols = []
        for c in seq:
            if c not in ("B", "P"):
                continue
            if not cols or cols[-1][-1] != c:
                cols.append([c])
            else:
                cols[-1].append(c)
        return cols

    def _derived_signals(self, seq):
        cols = self._build_columns(seq)
        signals = {"big_eye": None, "small": None, "cockroach": None}
        if len(cols) < 2:
            return signals

        cur_len = len(cols[-1])
        if len(cols) >= 2:
            if cur_len > 1:
                signals["big_eye"] = "B" if len(cols[-2]) >= cur_len else "P"
            else:
                same_prev = (len(cols[-2]) == len(cols[-3])) if len(cols) >= 3 else False
                signals["big_eye"] = "B" if same_prev else "P"

        if len(cols) >= 3:
            if cur_len > 1:
                signals["small"] = "B" if len(cols[-3]) >= cur_len else "P"
            else:
                same_prev = (len(cols[-2]) == len(cols[-4])) if len(cols) >= 4 else False
                signals["small"] = "B" if same_prev else "P"

        if len(cols) >= 4:
            if cur_len > 1:
                signals["cockroach"] = "B" if len(cols[-4]) >= cur_len else "P"
            else:
                same_prev = (len(cols[-2]) == len(cols[-5])) if len(cols) >= 5 else False
                signals["cockroach"] = "B" if same_prev else "P"

        return signals

    def _add_side(self, side, pts, b_pts, p_pts):
        if side == "B":
            return b_pts + pts, p_pts
        return b_pts, p_pts + pts

    def _score_markov(self, bp, signals):
        b_pts = 0.0
        p_pts = 0.0
        matched = []
        n = len(bp)

        rules_m2 = {"BB": "B", "BP": "P", "PP": "P"}
        rules_m3 = {
            "BBB": "B", "BBP": "B", "BPB": "B",
            "PBB": "B", "PBP": "B", "PPB": "P",
        }
        rules_m4 = {
            "BBBB": "P", "BBPB": "B", "BBPP": "P", "BPPB": "P",
            "BPBB": "P", "PBBB": "B", "PBBP": "B", "PBPP": "B",
            "PPBB": "P", "PPBP": "B", "PPPB": "B",
        }

        if n >= 2:
            k2 = "".join(bp[-2:])
            if k2 in rules_m2:
                rec = rules_m2[k2]
                matched.append(f"Markov bậc 2 [{k2}] -> {rec}")
                b_pts, p_pts = self._add_side(rec, 1.0, b_pts, p_pts)

            if k2 == "BP":
                inv = self._opp("P") if signals["big_eye"] == "P" else "P"
                matched.append(f"[Đảo bộ thích ứng] Markov bậc 2 [BP] -> {inv}")
                b_pts, p_pts = self._add_side(inv, 1.1, b_pts, p_pts)

            if k2 == "BB":
                inv = self._opp("B") if signals["cockroach"] == "P" else "B"
                matched.append(f"[Đảo đáp ứng] Markov bậc 2 [BB] -> {inv}")
                b_pts, p_pts = self._add_side(inv, 1.1, b_pts, p_pts)

        if n >= 3:
            k3 = "".join(bp[-3:])
            if k3 in rules_m3:
                rec = rules_m3[k3]
                matched.append(f"Markov bậc 3 [{k3}] -> {rec}")
                b_pts, p_pts = self._add_side(rec, 1.25, b_pts, p_pts)
            if k3 == "PBB":
                matched.append("[Đảo cân thích ứng] Markov bậc 3 [PBB] -> B")
                b_pts, p_pts = self._add_side("B", 1.3, b_pts, p_pts)

        if n >= 4:
            k4 = "".join(bp[-4:])
            if k4 in rules_m4:
                rec = rules_m4[k4]
                matched.append(f"Markov cấp 4 [{k4}] -> {rec}")
                b_pts, p_pts = self._add_side(rec, 1.5, b_pts, p_pts)
            if k4 == "PPBB":
                matched.append("[Đảo cân thích ứng] Markov cấp 4 [PPBB] -> P")
                b_pts, p_pts = self._add_side("P", 1.4, b_pts, p_pts)
            if k4 == "PPPB":
                matched.append("[Đảo cân thích ứng] Markov cấp 4 [PPPB] -> P")
                b_pts, p_pts = self._add_side("P", 1.4, b_pts, p_pts)

        total = b_pts + p_pts
        if total <= 0:
            return {"B": 0.5, "P": 0.5}, matched
        return {"B": b_pts / total, "P": p_pts / total}, matched

    def _score_streak_road(self, bp):
        b_pts = 0.0
        p_pts = 0.0
        matched = []
        n = len(bp)
        if n == 0:
            return {"B": 0.5, "P": 0.5}, matched

        last = bp[-1]
        run = 1
        for i in range(n - 2, -1, -1):
            if bp[i] == last:
                run += 1
            else:
                break

        if run >= 3:
            capped = min(run, 6)
            side_name = "Banker" if last == "B" else "Player"
            matched.append(f"Cầu bệt {side_name} ({capped} tay)")
            follow_w = 1.4 if run < 6 else 1.0
            opp_w = 0.4 if run < 6 else 1.15
            b_pts, p_pts = self._add_side(last, follow_w, b_pts, p_pts)
            b_pts, p_pts = self._add_side(self._opp(last), opp_w, b_pts, p_pts)

        alt_len = 1
        for i in range(n - 1, 0, -1):
            if bp[i] != bp[i - 1]:
                alt_len += 1
            else:
                break
        if alt_len >= 3:
            nhịp = min(alt_len, 8)
            nxt = self._opp(last)
            matched.append(f"Cầu 1-1 đảo đều ({nhịp} nhịp)")
            matched.append(f"Cầu Đảo ngược 1-1 đều ({min(nhịp, 5)} nhịp)")
            b_pts, p_pts = self._add_side(nxt, 1.35, b_pts, p_pts)

        cols = self._build_columns(bp)
        if len(cols) >= 2:
            c_lens = [len(c) for c in cols]
            if len(c_lens) >= 2 and c_lens[-1] == 2 and c_lens[-2] == 2:
                nxt = self._opp(last)
                matched.append("Cầu 2-2 (đủ 2 tay -> đảo bên)")
                matched.append("Cầu 2-2 (bám đủ đôi 2)")
                matched.append("Cầu 2-2 (bám đủ cặp 2)")
                b_pts, p_pts = self._add_side(nxt, 1.3, b_pts, p_pts)

            if len(c_lens) >= 2 and c_lens[-2] == 3 and c_lens[-1] in (2, 3):
                if c_lens[-1] == 2:
                    matched.append("Cầu 3-3 (đang lên tay 2/3)")
                    b_pts, p_pts = self._add_side(last, 1.2, b_pts, p_pts)
                else:
                    matched.append("Cầu 3-3 (đang lên tay 3/3)")
                    b_pts, p_pts = self._add_side(self._opp(last), 1.25, b_pts, p_pts)

            tail2 = c_lens[-2:]
            if tail2 == [1, 2]:
                matched.append("Cầu 1-2-1-2 (đủ 2 -> đảo)")
                b_pts, p_pts = self._add_side(self._opp(last), 1.2, b_pts, p_pts)
            elif tail2 == [2, 1]:
                matched.append("Cầu 2-1-2-1 (đủ 1 -> đảo)")
                b_pts, p_pts = self._add_side(self._opp(last), 1.2, b_pts, p_pts)

            if len(c_lens) >= 3 and c_lens[-3:] == [1, 2, 1]:
                matched.append("Cầu 1-2-1 đối xứng -> đảo")
                b_pts, p_pts = self._add_side(self._opp(last), 1.25, b_pts, p_pts)
            if len(c_lens) >= 3 and c_lens[-3:] == [2, 1, 2]:
                matched.append("Cầu 2-1-2 xứng đáng -> đảo")
                b_pts, p_pts = self._add_side(self._opp(last), 1.25, b_pts, p_pts)

            if len(c_lens) >= 3 and c_lens[-3:] == [1, 2, 3]:
                matched.append("Cầu bậc thang tăng 1-2-3")
                b_pts, p_pts = self._add_side(self._opp(last), 1.25, b_pts, p_pts)
            if len(c_lens) >= 3 and c_lens[-3:] == [3, 2, 1]:
                matched.append("Cầu bậc thang giảm 3-2-1")
                b_pts, p_pts = self._add_side(self._opp(last), 1.25, b_pts, p_pts)

            if len(c_lens) >= 3 and c_lens[-3:] == [2, 3, 2]:
                matched.append("Cầu 2-3-2 xứng đáng -> đảo")
                b_pts, p_pts = self._add_side(self._opp(last), 1.3, b_pts, p_pts)

        total = b_pts + p_pts
        if total <= 0:
            return {"B": 0.5, "P": 0.5}, matched
        return {"B": b_pts / total, "P": p_pts / total}, matched

    def _score_column_shoe(self, bp):
        b_pts = 0.0
        p_pts = 0.0
        matched = []
        n = len(bp)
        if n == 0:
            return {"B": 0.5, "P": 0.5}, matched

        win = bp[-self.window_size:]
        cnt_b = win.count("B")
        cnt_p = win.count("P")
        tot_w = max(1, cnt_b + cnt_p)
        ratio_b = cnt_b / tot_w
        ratio_p = cnt_p / tot_w

        if ratio_p >= 0.60:
            matched.append(f"Giày thiên phẳng (64% tuần hoàn) -> dày P ({cnt_p}P-{cnt_b}B)")
            b_pts, p_pts = self._add_side("P", 1.2, b_pts, p_pts)
        elif ratio_b >= 0.60:
            matched.append(f"Giày thiên bệt (64% tuần hoàn) -> bám B ({cnt_b}B-{cnt_p}P)")
            b_pts, p_pts = self._add_side("B", 1.2, b_pts, p_pts)
        else:
            if cnt_p > cnt_b:
                matched.append(f"Thuận tỷ lệ giày (P:{cnt_p} - B:{cnt_b})")
                b_pts, p_pts = self._add_side("P", 0.85, b_pts, p_pts)
            elif cnt_b > cnt_p:
                matched.append(f"Thuận tỷ lệ giày (P:{cnt_p} - B:{cnt_b})")
                b_pts, p_pts = self._add_side("B", 0.85, b_pts, p_pts)

        if n >= 7:
            k = min(12, n - 1)
            same = 0
            opp_cnt = 0
            for idx in range(n - k, n):
                ref = bp[idx - 6] if (idx - 6) >= 0 else bp[idx % 6]
                if bp[idx] == ref:
                    same += 1
                else:
                    opp_cnt += 1
            ref_next = bp[n - 6] if n >= 6 else bp[n % 6]
            if same / k >= 0.75:
                matched.append(f"Cầu cột 6 bài hát ({same}/{k} tay trùng cột trước)")
                matched.append(f"Cầu bài hát cột 6 ({same}/{k} tay trùng cột trước)")
                b_pts, p_pts = self._add_side(ref_next, 1.35, b_pts, p_pts)
            elif opp_cnt / k >= 0.75:
                matched.append(f"Cầu cột 6 đối nghịch ({opp_cnt}/{k} tay đảo cột trước)")
                b_pts, p_pts = self._add_side(self._opp(ref_next), 1.3, b_pts, p_pts)

        cols = self._build_columns(bp)
        if len(cols) >= 4:
            first_hands = [c[0] for c in cols[:-1]]
            last_first = first_hands[-1]
            hits = sum(1 for x in first_hands[-6:] if x == last_first)
            denom = min(6, len(first_hands))
            if denom >= 4 and hits / denom >= 0.75:
                matched.append(f"Chuyển cột Big Road: {hits}/{denom} lần chạm tay 1 đều đi cầu")
                b_pts, p_pts = self._add_side(last_first, 1.15, b_pts, p_pts)

        total = b_pts + p_pts
        if total <= 0:
            return {"B": 0.5, "P": 0.5}, matched
        return {"B": b_pts / total, "P": p_pts / total}, matched

    def _score_derived_bigroad(self, signals):
        b_pts = 0.0
        p_pts = 0.0
        matched = []
        d = signals.get("big_eye")
        s = signals.get("small")
        g = signals.get("cockroach")

        active = [(k, v) for k, v in (("Đặc", d), ("Nhỏ", s), ("Gián", g)) if v in ("B", "P")]
        if len(active) >= 2:
            desc = ", ".join([f"Cầu {k}:{v}" for k, v in active])
            matched.append(f"Đồng thuận cầu phụ ({desc})")
            for _, v in active:
                b_pts, p_pts = self._add_side(v, 1.0, b_pts, p_pts)

        total = b_pts + p_pts
        if total <= 0:
            return {"B": 0.5, "P": 0.5}, matched
        return {"B": b_pts / total, "P": p_pts / total}, matched

    def _score_short_momentum(self, bp):
        b_pts = 0.0
        p_pts = 0.0
        matched = []
        n = len(bp)
        if n == 0:
            return {"B": 0.5, "P": 0.5}, matched

        if n >= 6:
            w6 = bp[-6:]
            p6 = w6.count("P")
            b6 = w6.count("B")
            if p6 >= 5:
                matched.append(f"Sức mạnh ứng dụng ngắn hạn (6 tay: P:{p6} - B:{b6})")
                matched.append(f"Động tốc độ đảo ngắn hạn (6 tay: P:{p6} - B:{b6})")
                b_pts, p_pts = self._add_side("B", 1.25, b_pts, p_pts)
            elif b6 >= 5:
                matched.append(f"Cung cấp tốc độ ngắn áp đảo (6 tay: P:{p6} - B:{b6})")
                b_pts, p_pts = self._add_side("P", 1.25, b_pts, p_pts)

        if n >= 2 and bp[-1] == "P" and bp[-2] != "P":
            matched.append("Cầu giáp 1 chân P -> đảo sang B")
            matched.append("Cầu bổ sung 1 chân P -> đảo sang B")
            b_pts, p_pts = self._add_side("B", 1.15, b_pts, p_pts)

        total = b_pts + p_pts
        if total <= 0:
            return {"B": 0.5, "P": 0.5}, matched
        return {"B": b_pts / total, "P": p_pts / total}, matched

    def _update_weights(self, sub_scores, actual):
        if actual not in ("B", "P"):
            return
        other = self._opp(actual)
        for key in list(self.weights.keys()):
            s = sub_scores.get(key)
            if not s:
                continue
            self.weights[key] = max(
                0.05, self.weights[key] + self.learning_rate * (s[actual] - s[other])
            )
        total = sum(self.weights.values())
        for k in self.weights:
            self.weights[k] /= total

    def predict(self):
        bp = [x for x in self.history if x in ("B", "P")]
        signals = self._derived_signals(bp)

        s_markov, m_markov = self._score_markov(bp, signals)
        s_streak, m_streak = self._score_streak_road(bp)
        s_col, m_col = self._score_column_shoe(bp)
        s_der, m_der = self._score_derived_bigroad(signals)
        s_short, m_short = self._score_short_momentum(bp)

        scores = {
            "markov": s_markov,
            "streak_road": s_streak,
            "column_shoe": s_col,
            "derived_bigroad": s_der,
            "short_momentum": s_short,
        }
        self.last_signals = m_markov + m_streak + m_col + m_der + m_short

        # THUẬT TOÁN BẮT HÒA (BCR) — bản siết tín hiệu mạnh
        tie_warning = self.detect_tie_warning()
        self.last_tie_warning = tie_warning

        tb = 0.0
        tp = 0.0
        for k, w in self.weights.items():
            tb += w * scores[k]["B"]
            tp += w * scores[k]["P"]

        norm = tb + tp or 1.0
        prob_b = tb / norm
        prob_p = tp / norm
        rec = "B" if prob_b >= prob_p else "P"

        self.prediction_log.append({"scores": scores, "evaluated": False, "actual": None})
        return {
            "rec": rec,
            "probB": prob_b,
            "probP": prob_p,
            "conf": min(1.0, abs(prob_b - prob_p) * 2),
            "scores": scores,
            "weights": dict(self.weights),
            "signals": list(self.last_signals),
            "tie": tie_warning,
        }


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
