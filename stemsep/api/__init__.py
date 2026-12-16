"""Aplikacja webowa: REST API (FastAPI) do separacji stemów i serwowanie zbudowanego frontendu."""

from stemsep.api.app import create_app

__all__ = ["create_app"]
