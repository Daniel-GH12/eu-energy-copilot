"""Trace exporters for JSONL audit logs, OpenTelemetry spans, and optional self-hosted Langfuse."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock
from typing import Any, Protocol, runtime_checkable

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.models import RunTrace

logger = logging.getLogger(__name__)


@runtime_checkable
class TraceExporter(Protocol):
    """Protocol implemented by all structured run trace sinks."""

    def export(self, run_trace: RunTrace) -> None: ...


class JSONLTraceExporter:
    """Thread-safe newline-delimited JSON audit trace exporter."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def export(self, run_trace: RunTrace) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = run_trace.model_dump_json() + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)


class _InMemorySpanRecorder(SpanExporter):
    """Lightweight OTel span sink preserving exported spans for inspection/testing without stdout noise."""

    def __init__(self, max_spans: int = 500) -> None:
        self.spans: list[Any] = []
        self._max_spans = max_spans
        self._lock = Lock()

    def export(self, spans: Any) -> SpanExportResult:
        with self._lock:
            self.spans.extend(spans)
            if len(self.spans) > self._max_spans:
                self.spans = self.spans[-self._max_spans :]
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class OpenTelemetryTraceExporter:
    """Emits OpenTelemetry GenAI parent + per-node spans using opentelemetry-sdk."""

    def __init__(self, *, service_name: str = "eu-energy-copilot") -> None:
        self.service_name = service_name
        self.recorder = _InMemorySpanRecorder()
        resource = Resource.create({"service.name": service_name})
        self._provider = TracerProvider(resource=resource)
        self._provider.add_span_processor(SimpleSpanProcessor(self.recorder))
        self._tracer = self._provider.get_tracer(service_name)

    def export(self, run_trace: RunTrace) -> None:
        with self._tracer.start_as_current_span(
            "eu_energy_copilot.run",
            attributes={
                "eu_energy.run_id": run_trace.run_id,
                "eu_energy.session_id": run_trace.session_id,
                "eu_energy.route": run_trace.route or "unknown",
                "eu_energy.hitl_status": run_trace.hitl_status,
                "eu_energy.total_latency_ms": run_trace.total_latency_ms,
                "gen_ai.system": run_trace.provider,
                "gen_ai.request.model": run_trace.model,
                "gen_ai.usage.input_tokens": run_trace.usage.prompt_tokens,
                "gen_ai.usage.output_tokens": run_trace.usage.completion_tokens,
                "eu_energy.cost_eur": run_trace.usage.estimated_cost_eur,
                "eu_energy.guardrails_count": len(run_trace.guardrails_triggered),
            },
        ):
            for node in run_trace.nodes:
                with self._tracer.start_as_current_span(
                    f"node.{node.node}",
                    attributes={
                        "node.status": node.status,
                        "node.latency_ms": node.latency_ms,
                        "node.tokens_in": node.tokens_in,
                        "node.tokens_out": node.tokens_out,
                        "node.cost_eur": node.cost_eur,
                        "node.tools": ",".join(node.tools_called),
                    },
                ):
                    pass

    @staticmethod
    def get_global_tracer(name: str) -> otel_trace.Tracer:
        return otel_trace.get_tracer(name)


class LangfuseTraceExporter:
    """Optional self-hosted Langfuse exporter enabled when LANGFUSE_* env vars are configured."""

    def __init__(self, *, host: str, public_key: str, secret_key: str) -> None:
        self._client: Any | None = None
        try:
            from langfuse import Langfuse

            self._client = Langfuse(host=host, public_key=public_key, secret_key=secret_key)
        except ImportError:
            logger.info("langfuse package not installed; LangfuseTraceExporter disabled.")
        except Exception as exc:
            logger.warning("Failed to initialize Langfuse client: %s", exc)

    @property
    def is_active(self) -> bool:
        return self._client is not None

    def export(self, run_trace: RunTrace) -> None:
        if self._client is None:
            return
        try:
            trace_obj = self._client.trace(
                id=run_trace.run_id,
                session_id=run_trace.session_id,
                name="eu_energy_copilot.run",
                metadata={
                    "route": run_trace.route,
                    "provider": run_trace.provider,
                    "model": run_trace.model,
                    "cost_eur": run_trace.usage.estimated_cost_eur,
                    "hitl_status": run_trace.hitl_status,
                    "guardrails": run_trace.guardrails_triggered,
                },
            )
            for node in run_trace.nodes:
                trace_obj.span(
                    name=f"node.{node.node}",
                    metadata={
                        "status": node.status,
                        "latency_ms": node.latency_ms,
                        "tokens_in": node.tokens_in,
                        "tokens_out": node.tokens_out,
                        "cost_eur": node.cost_eur,
                        "tools_called": node.tools_called,
                    },
                )
            self._client.flush()
        except Exception as exc:
            logger.warning("Langfuse trace export failed: %s", exc)


def build_default_exporters(settings: Settings) -> list[TraceExporter]:
    """Assemble configured observability exporters (always JSONL + optional OTel & Langfuse)."""
    exporters: list[TraceExporter] = [JSONLTraceExporter(settings.trace_jsonl_path)]
    if settings.otel_enabled:
        exporters.append(OpenTelemetryTraceExporter(service_name=settings.otel_service_name))
    if (
        settings.langfuse_host
        and settings.langfuse_public_key
        and settings.langfuse_secret_key is not None
    ):
        lf = LangfuseTraceExporter(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
        )
        if lf.is_active:
            exporters.append(lf)
    return exporters
