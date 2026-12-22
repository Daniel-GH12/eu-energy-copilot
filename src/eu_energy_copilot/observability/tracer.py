"""In-memory ring buffer and multi-sink dispatcher for structured RunTrace records."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from threading import Lock

from eu_energy_copilot.domain.models import RunTrace
from eu_energy_copilot.observability.exporters import TraceExporter


class TraceStore:
    """Stores recent RunTrace objects for API retrieval and dispatches them to exporters."""

    def __init__(
        self,
        exporters: Sequence[TraceExporter] | None = None,
        *,
        max_entries: int = 200,
    ) -> None:
        self._exporters: list[TraceExporter] = list(exporters or [])
        self._max_entries = max_entries
        self._traces: OrderedDict[str, RunTrace] = OrderedDict()
        self._lock = Lock()

    def record(self, run_trace: RunTrace) -> None:
        """Save run trace in memory and export to all configured observability backends."""
        with self._lock:
            self._traces[run_trace.run_id] = run_trace
            self._traces.move_to_end(run_trace.run_id)
            while len(self._traces) > self._max_entries:
                self._traces.popitem(last=False)

        for exporter in self._exporters:
            exporter.export(run_trace)

    def get(self, run_id: str) -> RunTrace | None:
        with self._lock:
            return self._traces.get(run_id)

    def list_recent(self, limit: int = 20) -> list[RunTrace]:
        with self._lock:
            items = list(self._traces.values())
        return list(reversed(items[-limit:]))
