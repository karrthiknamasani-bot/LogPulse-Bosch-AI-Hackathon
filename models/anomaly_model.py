"""
Stage 4 model: explainable sequence anomaly detector for OpenStack VM-instance sequences.

Trained ONLY on normal training sequences (labels are never features). Five detectors:
  1. unseen_event       - event type never seen in normal training            (rare / new event detection)
  2. unseen_transition  - event A -> event B never seen in normal training     (sequence / n-gram, DeepLog-style)
  3. length             - sequence length far from normal (robust z-score)     (statistical threshold)
  4. frequency          - one event repeated far more/less than normal         (frequency-based)
  5. isolation_forest   - unusual combination of event counts                  (ML on numeric features)
Ensemble: anomaly if (1) or (2) fires, or at least two of (3)(4)(5) fire.
"""
from collections import Counter

import numpy as np
from sklearn.ensemble import IsolationForest

START, END = "<start>", "<end>"
METHODS = ["unseen_event", "unseen_transition", "length", "frequency", "isolation_forest"]
WEIGHTS = {"unseen_event": 40, "unseen_transition": 25, "length": 10, "frequency": 10, "isolation_forest": 15}


def _bigrams(seq):
    s = [START] + list(seq) + [END]
    return list(zip(s[:-1], s[1:]))


class SequenceAnomalyModel:
    def __init__(self, len_z=3.5, freq_z=4.0, if_quantile=0.01, seed=42):
        self.len_z, self.freq_z, self.if_quantile, self.seed = len_z, freq_z, if_quantile, seed

    def _counts(self, seqs):
        X = np.zeros((len(seqs), len(self.vocab) + 1))
        for i, s in enumerate(seqs):
            for e, c in Counter(s).items():
                X[i, self.idx[e]] = c
            X[i, -1] = len(s)
        return X

    def fit(self, train_seqs):
        if len(train_seqs) < 5:
            raise ValueError("Need at least 5 normal training sequences")
        self.vocab = sorted({e for s in train_seqs for e in s})
        self.idx = {e: i for i, e in enumerate(self.vocab)}
        self.bigrams = {b for s in train_seqs for b in _bigrams(s)}
        L = np.array([len(s) for s in train_seqs], float)
        self.len_med = np.median(L)
        self.len_scale = max(1.4826 * np.median(np.abs(L - self.len_med)), 1.0)
        self.len_range = (int(L.min()), int(L.max()))
        X = self._counts(train_seqs)[:, :-1]
        self.cnt_mean, self.cnt_std = X.mean(0), np.maximum(X.std(0), 0.5)
        self.iforest = IsolationForest(n_estimators=200, random_state=self.seed).fit(self._counts(train_seqs))
        self.if_threshold = np.quantile(self.iforest.decision_function(self._counts(train_seqs)), self.if_quantile)
        return self

    def score(self, seqs, templates=None):
        templates = templates or {}
        known = [[e for e in s if e in self.idx] for s in seqs]
        Xc = self._counts(known)
        Xc[:, -1] = [len(s) for s in seqs]
        if_scores = self.iforest.decision_function(Xc)
        out = []
        for i, s in enumerate(seqs):
            unseen = sorted({e for e in s if e not in self.idx})
            ubig = [b for b in _bigrams(s) if b not in self.bigrams]
            lz = (len(s) - self.len_med) / self.len_scale
            fz = (Xc[i, :-1] - self.cnt_mean) / self.cnt_std
            j = int(np.argmax(np.abs(fz))) if len(fz) else 0
            flags = {
                "unseen_event": bool(unseen),
                "unseen_transition": bool(ubig),
                "length": abs(lz) > self.len_z,
                "frequency": bool(len(fz)) and abs(fz[j]) > self.freq_z,
                "isolation_forest": bool(if_scores[i] < self.if_threshold),
            }
            weak = flags["length"] + flags["frequency"] + flags["isolation_forest"]
            is_anom = flags["unseen_event"] or flags["unseen_transition"] or weak >= 2
            score = min(100, sum(WEIGHTS[k] for k, v in flags.items() if v))
            sev = ("High" if (flags["unseen_event"] and score >= 50) or score >= 65 else
                   "Medium" if is_anom else "Low" if score > 0 else "Normal")
            reasons = []
            if unseen:
                reasons.append("new event type(s) never seen in normal runs: " +
                               "; ".join(f"E{e} '{templates.get(e, '?')[:70]}'" for e in unseen[:3]))
            if ubig:
                a, b = ubig[0]
                reasons.append(f"{len(ubig)} unusual step(s), first: E{a} -> E{b} "
                               f"('{str(templates.get(a, a))[:40]}' -> '{str(templates.get(b, b))[:40]}')")
            if flags["length"]:
                reasons.append(f"length {len(s)} vs normal {self.len_range[0]}-{self.len_range[1]} (z={lz:.1f})")
            if flags["frequency"]:
                e = self.vocab[j]
                reasons.append(f"E{e} appears {int(Xc[i, j])}x vs normal ~{self.cnt_mean[j]:.1f}x (z={fz[j]:.1f})")
            if flags["isolation_forest"]:
                reasons.append(f"IsolationForest: unusual event-count profile (score {if_scores[i]:.3f})")
            out.append({"is_anomaly": bool(is_anom), "anomaly_score": score, "severity": sev,
                        **{f"m_{k}": int(v) for k, v in flags.items()},
                        "unseen_events": " ".join(map(str, unseen)), "n_unseen_transitions": len(ubig),
                        "length_z": round(float(lz), 2), "iforest_score": round(float(if_scores[i]), 4),
                        "reasons": " | ".join(reasons) if reasons else "matches normal behaviour"})
        return out
