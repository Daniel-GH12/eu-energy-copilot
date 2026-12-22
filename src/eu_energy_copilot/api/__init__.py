"""FastAPI async REST and SSE backend for eu-energy-copilot."""

from eu_energy_copilot.api.app import app, create_app

__all__ = ["app", "create_app"]
