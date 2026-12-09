# -*- coding: utf-8 -*-
"""SmartBCRPredictor - Có lịch sử là có dự đoán, có dự đoán là có thống kê"""


class SmartBCRPredictor:
    def __init__(self, window_size=20, ignore_tie_for_trend=True, learning_rate=0.05):
        self.history = []
        self.window_size = window_size
        self.ignore_tie_for_trend = ignore_tie_for_trend
        self.weights = {"frequency": 0.20, "streak": 0.30, "pattern": 0.25, "bias": 0.25}
        self.prediction_log = []
        self.learning_rate = learning_rate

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

    def _score_frequency(self, recent):
        b = recent.count("B")
        p = recent.count("P")
        total = b + p
        if total == 0:
            return {"B": 0.5, "P": 0.5}
        return {
            "B": max(0.0, 0.5 + (0.5 - b / total)),
            "P": max(0.0, 0.5 + (0.5 - p / total)),
        }

    def _score_streak(self, filtered):
        if not filtered:
            return {"B": 0.5, "P": 0.5}
        last = filtered[-1]
        s = 1
        for i in range(len(filtered) - 2, -1, -1):
            if filtered[i] == last:
                s += 1
            else:
                break
        momentum = 0.65 if s <= 3 else (0.55 if s == 4 else 0.35)
        opp = 1 - momentum
        return {"B": momentum, "P": opp} if last == "B" else {"B": opp, "P": momentum}

    def _score_pattern(self, filtered):
        n = len(filtered)
        if n < 2:
            return {"B": 0.5, "P": 0.5}
        plen = min(3, n // 2)
        if plen < 1:
            return {"B": 0.5, "P": 0.5}
        tail = "".join(filtered[-plen:])
        nb = 0
        np_ = 0
        for i in range(0, n - plen):
            if "".join(filtered[i:i + plen]) == tail:
                nxt = filtered[i + plen]
                if nxt == "B":
                    nb += 1
                elif nxt == "P":
                    np_ += 1
        total = nb + np_
        if total == 0:
            return {"B": 0.5, "P": 0.5}
        return {"B": nb / total, "P": np_ / total}

    def _score_base_bias(self):
        return {"B": 0.5068, "P": 0.4932}

    def _update_weights(self, sub_scores, actual):
        if actual not in ("B", "P"):
            return
        other = "P" if actual == "B" else "B"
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
        filtered = (
            [x for x in self.history if x != "T"]
            if self.ignore_tie_for_trend
            else list(self.history)
        )
        recent = filtered[-self.window_size:]
        scores = {
            "frequency": self._score_frequency(recent),
            "streak": self._score_streak(filtered),
            "pattern": self._score_pattern(filtered),
            "bias": self._score_base_bias(),
        }
        tb = 0.0
        tp = 0.0
        for k, w in self.weights.items():
            tb += w * scores[k]["B"]
            tp += w * scores[k]["P"]
        norm = tb + tp or 1
        prob_b = tb / norm
        prob_p = tp / norm
        rec = "B" if prob_b >= prob_p else "P"

        self.prediction_log.append({"scores": scores, "evaluated": False, "actual": None})
        return {
            "rec": rec,
            "probB": prob_b,
            "probP": prob_p,
            "conf": abs(prob_b - prob_p) * 2,
            "scores": scores,
            "weights": dict(self.weights),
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
