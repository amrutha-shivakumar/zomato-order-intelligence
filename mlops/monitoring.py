"""In-process monitoring: a counter, a gauge and a latency distribution, plus structured JSON logging."""
import json
import os
import time
from collections import deque

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Monitor:
    def __init__(self):
        self.total_predictions = 0          # counter
        self.total_errors = 0               # counter
        self.last_flags = deque(maxlen=100)  # for the gauge
        self.latencies_ms = []              # distribution

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flagged=None):
        """One JSON line per prediction: never the raw request body, personal data or keys."""
        self.total_predictions += 1
        self.latencies_ms.append(latency_ms)
        if flagged is not None:
            self.last_flags.append(int(flagged))
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        line = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), "endpoint": endpoint,
                "model_version": model_version, "prediction": prediction, "confidence": confidence,
                "latency_ms": round(latency_ms, 3)}
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(line) + "\n")

    def record_error(self):
        self.total_errors += 1

    def flagged_share_last_100(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self.last_flags)) if self.last_flags else 0.0

    def latency_percentiles(self):
        a = np.array(self.latencies_ms)
        return {p: float(np.percentile(a, p)) for p in (50, 95, 99)} if len(a) else {}


MONITOR = Monitor()
