from __future__ import annotations

from typing import Dict, List

from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry, generate_latest


class Metrics:
    def __init__(self, latency_buckets: List[float], prob_buckets_step: float) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "ctr_requests_total",
            "Total CTR service requests",
            labelnames=("endpoint", "method", "status"),
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "ctr_request_latency_seconds",
            "Request latency in seconds",
            labelnames=("endpoint",),
            buckets=tuple(latency_buckets),
            registry=self.registry,
        )
        self.route_total = Counter(
            "ctr_route_total",
            "Routing counts per model",
            labelnames=("model",),
            registry=self.registry,
        )
        # Build probability buckets 0..1
        prob_buckets = [i * prob_buckets_step for i in range(int(1.0 / prob_buckets_step) + 1)]
        self.pred_prob = Histogram(
            "ctr_pred_prob",
            "Predicted CTR probability",
            buckets=tuple(prob_buckets),
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "ctr_model_loaded",
            "Model loaded gauge (0/1)",
            labelnames=("model",),
            registry=self.registry,
        )

    def exposition(self) -> bytes:
        return generate_latest(self.registry)