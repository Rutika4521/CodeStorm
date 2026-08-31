"""Thread-safe serving metrics and privacy-preserving decision audit logging."""
from __future__ import annotations

from collections import Counter, deque
import datetime as dt
import json
import os
from pathlib import Path
import queue
import threading
from typing import Any


class ServingMonitor:
    def __init__(self, window_size: int = 10_000):
        self._lock = threading.Lock()
        self.latencies_ms = deque(maxlen=window_size)
        self.scores = deque(maxlen=window_size)
        self.actions = Counter()
        self.feedback = Counter()
        self.baseline_scores: list[float] = []

    def observe(self, latency_ms: float, score: float, action: str) -> None:
        with self._lock:
            self.latencies_ms.append(float(latency_ms))
            self.scores.append(float(score))
            self.actions[str(action)] += 1
            if len(self.baseline_scores) < 1000:
                self.baseline_scores.append(float(score))

    def record_feedback(self, predicted_action: str, analyst_label: str) -> None:
        with self._lock:
            self.feedback["total"] += 1
            if predicted_action in {"REVIEW", "BLOCK"} and analyst_label == "LEGITIMATE":
                self.feedback["false_positive"] += 1

    def snapshot(self) -> dict[str, Any]:
        import numpy as np
        with self._lock:
            latency = np.asarray(self.latencies_ms, dtype=float)
            scores = np.asarray(self.scores, dtype=float)
            total = sum(self.actions.values())
            baseline_mean = float(np.mean(self.baseline_scores)) if self.baseline_scores else 0.0
            score_mean = float(scores.mean()) if len(scores) else 0.0
            feedback_total = self.feedback["total"]
            return {
                "requests": total,
                "latency_ms": {
                    "mean": float(latency.mean()) if len(latency) else 0.0,
                    "p50": float(np.percentile(latency, 50)) if len(latency) else 0.0,
                    "p95": float(np.percentile(latency, 95)) if len(latency) else 0.0,
                    "p99": float(np.percentile(latency, 99)) if len(latency) else 0.0,
                },
                "decision_rates": {
                    action.lower(): self.actions[action] / total if total else 0.0
                    for action in ("ALLOW", "REVIEW", "BLOCK")
                },
                "score_drift": {
                    "baseline_mean": baseline_mean,
                    "window_mean": score_mean,
                    "absolute_mean_shift": abs(score_mean - baseline_mean),
                    "baseline_observations": len(self.baseline_scores),
                },
                "analyst_feedback": {
                    "total": feedback_total,
                    "false_positives": self.feedback["false_positive"],
                    "false_positive_rate": self.feedback["false_positive"] / feedback_total
                    if feedback_total else 0.0,
                },
            }


class AsyncAuditLogger:
    """Queue audit events so disk I/O never delays payment authorization."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.queue: queue.Queue[dict | None] = queue.Queue(maxsize=100_000)
        self.thread = threading.Thread(target=self._writer, daemon=True, name="fraud-audit-writer")
        self.thread.start()

    def write(self, event: dict) -> None:
        event = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), **event}
        self.queue.put_nowait(event)

    def _writer(self) -> None:
        while True:
            event = self.queue.get()
            if event is None:
                self.queue.task_done()
                break
            payload = (json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode()
            descriptor = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                os.write(descriptor, payload)
            finally:
                os.close(descriptor)
                self.queue.task_done()

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join(timeout=5)
