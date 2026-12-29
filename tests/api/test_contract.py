"""API contract tests — swap a fake CacheStore via app.dependency_overrides
(the hook cache_store.get_cache_store already exposes) and assert the wire
shape of /forecast/urea, /health, and the 503 fallback."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.cache_store import CacheUnavailable, get_cache_store


@pytest.fixture
def client(fake_cache_store):
    """Client with the fake store wired in. Cleans overrides on teardown so
    the next test starts fresh."""
    app.dependency_overrides[get_cache_store] = lambda: fake_cache_store
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_forecast_urea_returns_200_and_typed_shape(client):
    r = client.get("/forecast/urea")
    assert r.status_code == 200, r.text
    body = r.json()

    # Envelope
    assert body["schema_version"] == 1
    assert body["as_of_date"] == "2026-06"

    # Anchor + N derives ISO months alongside display labels
    assert body["forecast"]["months"] == ["2026-07", "2026-08", "2026-09"]
    assert body["forecast"]["labels"] == ["Jul 2026", "Aug 2026", "Sep 2026"]

    # Signal fields are normalised to snake_case on the wire even though the
    # on-disk cache uses camelCase (currentPrice / bestMonth / bestPrice).
    sig = body["signal"]
    assert sig["current_price"] == 655.0
    assert sig["best_month"]    == "In 2 months"
    assert sig["best_price"]    == 670.0
    assert "currentPrice" not in sig, "wire format must be snake_case, not aliased"
    assert "bestMonth"    not in sig
    assert "bestPrice"    not in sig


def test_health_returns_expected_fields(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()

    assert body["status"] == "ok"
    assert body["schema_version"] == 1
    assert body["as_of_date"]   == "2026-06"
    assert body["data_through"] == "2026-06"
    assert isinstance(body["cache_age_seconds"], int)


def test_cache_unavailable_returns_503_with_retry_after():
    """A CacheStore that raises CacheUnavailable must surface as 503 with a
    Retry-After header — the exception handler in main.py owns this contract,
    routes shouldn't crash the process."""
    class BrokenStore:
        def read(self):
            raise CacheUnavailable("test: cache missing")
        def mtime(self):
            raise CacheUnavailable("test: cache missing")

    app.dependency_overrides[get_cache_store] = lambda: BrokenStore()
    try:
        client = TestClient(app)
        r = client.get("/forecast/urea")
        assert r.status_code == 503, r.text
        assert r.headers.get("Retry-After") == "5"
        assert r.json()["code"] == "cache_unavailable"
    finally:
        app.dependency_overrides.clear()


def test_range_view_is_served_with_base_rate_label(client):
    for path in ("/forecast/urea", "/forecast/urea/summary"):
        body = client.get(path).json()
        rv = body["range_view"]
        assert rv["rise_rate_label"] == "historical base rate, not a prediction"
        assert [h["horizon"] for h in rv["horizons"]] == [1, 2, 3]
        assert rv["horizons"][1]["p10"] == 615.0 and rv["horizons"][1]["historical_rise_rate"] == 0.52
        assert body["band_method"] == "naive"


def test_signal_is_still_served_but_marked_deprecated(client):
    """Kept for one release so existing consumers don't break; flagged in OpenAPI."""
    assert client.get("/forecast/urea").json()["signal"]["signal"] == "NEUTRAL"
    spec = client.get("/openapi.json").json()["components"]["schemas"]
    for model in ("ForecastBundle", "ForecastSummary"):
        assert spec[model]["properties"]["signal"].get("deprecated") is True, model


def test_natgas_fields_stay_available_under_schema_version_1(client):
    """signal is the only source of these fields, and consumers read them. Dropping
    signal means bumping schema_version and providing them somewhere else first."""
    for path in ("/forecast/urea", "/forecast/urea/summary"):
        body = client.get(path).json()
        assert body["schema_version"] == 1, path
        for field in ("current_price", "ng_current", "ng_change_30d", "key_driver"):
            assert body["signal"][field] is not None, (path, field)


@pytest.mark.parametrize("cached, served", [("naive", "naive"), ("model", "model"), (None, "model")])
def test_band_method_is_always_present(cache_fixture, cached, served):
    """Field meanings depend on band_method (docs/API.md), so every forecast route must
    return it, including for caches written before the field existed (those are 'model')."""
    from datetime import datetime, timezone

    from fastapi.testclient import TestClient
    from api.cache_store import get_cache_store
    from api.main import app
    payload = {k: v for k, v in cache_fixture.items() if k != "band_method"}
    if cached is not None:
        payload["band_method"] = cached

    class _Store:
        def read(self):
            return payload

        def mtime(self):
            return datetime(2026, 7, 1, tzinfo=timezone.utc)

    app.dependency_overrides[get_cache_store] = lambda: _Store()
    try:
        for path in ("/forecast/urea", "/forecast/urea/summary", "/monte-carlo/urea"):
            assert TestClient(app).get(path).json()["band_method"] == served, path
    finally:
        app.dependency_overrides.clear()


def test_cache_without_range_view_still_serves(fake_cache_store, cache_fixture):
    """Caches written before range_view existed return range_view = null, not a 500."""
    from fastapi.testclient import TestClient
    from api.cache_store import get_cache_store
    from api.main import app
    old = {k: v for k, v in cache_fixture.items() if k not in ("range_view", "band_method")}

    class _Old:
        def read(self):
            return old

        def mtime(self):
            return fake_cache_store.mtime()

    app.dependency_overrides[get_cache_store] = lambda: _Old()
    try:
        body = TestClient(app).get("/forecast/urea").json()
        assert body["range_view"] is None and body["band_method"] == "model"
    finally:
        app.dependency_overrides.clear()
