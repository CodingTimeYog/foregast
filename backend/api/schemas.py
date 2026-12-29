"""Pydantic v2 response models mirroring data/processed/cache.json.

Wire-format normalisations vs. the on-disk cache:
  * signal.{currentPrice,bestMonth,bestPrice} → snake_case on the wire.
  * signal.as_of_date is dropped — top-level as_of_date is canonical.
  * forecast gains months: list[str] (ISO YYYY-MM) alongside display labels.
  * Envelope carries schema_version: 1.
"""

from __future__ import annotations

from typing import Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class _Base(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


_BAND_METHOD_DOC = (
    "Which band is served. 'naive': current price x empirical quantiles of historical "
    "h-month changes (chosen because it beat the model band on interval score). "
    "'model': XGBoost point forecast + Monte Carlo over out-of-sample residuals. "
    "Caches written before this field existed are 'model'."
)

_RANGE_VIEW_DOC = (
    "What the app shows: served P10-P90 per horizon and the historical rise rate (a base "
    "rate, not a prediction). Null for caches written before it existed."
)

_SIGNAL_DEPRECATION = (
    "Deprecated: the BUY/WAIT/NEUTRAL call stays for existing consumers until schema_version 2, "
    "which must first provide ng_current, ng_change_30d and key_driver elsewhere. No evaluated "
    "model showed a reliable direction edge over the baselines; use range_view."
)


class LabeledSeries(_Base):
    labels: list[str]
    values: list[float]


class ForecastBand(_Base):
    labels: list[str] = Field(description="Display labels, e.g. 'Jun 2026'.")
    months: list[str] = Field(description="ISO YYYY-MM strings derived from the anchor (anchor+1..+N).")
    mean:   list[float] = Field(description="Served P50 per horizon. With band_method='naive' this is "
                                            "current price x the median historical h-month change, "
                                            "not the model's point forecast.")
    low:    list[float] = Field(description="Served P10 per horizon (see band_method).")
    high:   list[float] = Field(description="Served P90 per horizon (see band_method).")


class RangeHorizon(_Base):
    horizon: int   = Field(description="Months ahead (1-3).")
    label:   str   = Field(description="Target month label, e.g. 'Jul 2026'.")
    p10:     float = Field(description="Served P10 ($/mt).")
    p50:     float = Field(description="Served P50 ($/mt).")
    p90:     float = Field(description="Served P90 ($/mt).")
    historical_rise_rate: Optional[float] = Field(
        default=None,
        description="Share of past h-month periods in which urea rose. A historical base rate, "
                    "not a prediction. Null when band_method is 'model'.",
    )


class RangeView(_Base):
    """Replaces the BUY/WAIT/NEUTRAL signal: the served range per horizon plus
    the historical rise rate, labeled as a base rate rather than a prediction."""
    band_method:     str
    current_price:   float
    rise_rate_label: str = Field(description="Always 'historical base rate, not a prediction'.")
    basis:           str = Field(description="Plain-English description of how the range is built.")
    horizons:        list[RangeHorizon]


class SignalPayload(_Base):
    signal:           str   = Field(description="BUY_NOW | CONSIDER_BUYING | WAIT | NEUTRAL")
    urgency:          str   = Field(description="HIGH | MODERATE | LOW")
    recommendation:   str
    rationale:        str
    key_driver:       str
    forecast_summary: str
    confidence:       float = Field(
        description="Probability driving the call. For WAIT this is (1 - prob_rising); "
                    "for BUY/CONSIDER/NEUTRAL it equals prob_rising."
    )
    current_price:    float = Field(validation_alias="currentPrice")
    best_month:       str   = Field(validation_alias="bestMonth")
    best_price:       float = Field(validation_alias="bestPrice")
    forecast_t1:      float = Field(description="Served P50, t+1 (see band_method).")
    forecast_t2:      float = Field(description="Served P50, t+2 (see band_method).")
    forecast_t3:      float = Field(description="Served P50, t+3 (see band_method).")
    p10_t2:           float
    p90_t2:           float
    prob_rising:      float = Field(
        description="P(price at t+2 > today). With band_method='naive' this is the share of "
                    "historical 2-month changes that were rises."
    )
    ng_current:       float
    ng_change_30d:    float


class MonteCarloStats(_Base):
    """Served band statistics. Despite the name, with band_method='naive' these
    come from historical h-month changes, not Monte Carlo draws."""
    n_simulations: int = Field(description="Monte Carlo draws (model) or number of historical "
                                            "2-month changes behind the t2 distribution (naive).")
    p10_t1: float
    p25_t1: float
    p50_t1: float
    p75_t1: float
    p90_t1: float
    p10_t2: float
    p25_t2: float
    p50_t2: float
    p75_t2: float
    p90_t2: float
    p10_t3: float
    p25_t3: Optional[float] = Field(default=None, description="Not produced by current pipeline.")
    p50_t3: float
    p75_t3: Optional[float] = Field(default=None, description="Not produced by current pipeline.")
    p90_t3: float
    prob_rising_t2:         float
    prob_10pct_increase_t2: float
    prob_20pct_increase_t2: float


class ModelMetadata(_Base):
    """Backtest of the XGBoost model. With band_method='naive' the served forecast is NOT this
    model's output, so test_* does not describe the accuracy of what is served."""
    training_window_start: str
    training_window_end:   str
    test_rmse_t1: float
    test_mae_t1:  float
    test_dir_acc_t1: float
    test_clf_acc_t1: float
    residual_mean_t1: float
    residual_std_t1:  float
    test_rmse_t2: float
    test_mae_t2:  float
    test_dir_acc_t2: float
    test_clf_acc_t2: float
    residual_mean_t2: float
    residual_std_t2:  float
    test_rmse_t3: float
    test_mae_t3:  float
    test_dir_acc_t3: float
    test_clf_acc_t3: float
    residual_mean_t3: float
    residual_std_t3:  float


class ForecastBundle(_Base):
    schema_version: int = 1
    generated_at:   AwareDatetime
    as_of_date:     str = Field(description="Anchor month (YYYY-MM). First forecast month is anchor+1.")
    urea_history:        LabeledSeries
    natgas_history:      LabeledSeries
    forecast:            ForecastBand
    range_view:          Optional[RangeView] = Field(default=None, description=_RANGE_VIEW_DOC)
    signal:              SignalPayload = Field(deprecated=_SIGNAL_DEPRECATION)
    band_method:         str = Field(default="model", description=_BAND_METHOD_DOC)
    monte_carlo:         MonteCarloStats
    sim_t2_distribution: list[float]
    model_metadata:      ModelMetadata


class ForecastSummary(_Base):
    schema_version: int = 1
    generated_at:   AwareDatetime
    as_of_date:     str
    forecast:       ForecastBand
    range_view:     Optional[RangeView] = Field(default=None, description=_RANGE_VIEW_DOC)
    signal:         SignalPayload = Field(deprecated=_SIGNAL_DEPRECATION)
    band_method:    str = Field(default="model", description=_BAND_METHOD_DOC)


class MonteCarloBundle(_Base):
    schema_version:      int = 1
    band_method:         str = Field(default="model", description=_BAND_METHOD_DOC)
    monte_carlo:         MonteCarloStats
    sim_t2_distribution: list[float]


class HealthResponse(_Base):
    status:            str
    schema_version:    int = 1
    cache_age_seconds: int
    as_of_date:        str = Field(description="Anchor month in the cache (YYYY-MM).")
    data_through:      str = Field(
        description="Last month present in the cache's history series (YYYY-MM). "
                    "Equals as_of_date today because run_pipeline intersects NG and urea; "
                    "may exceed it if the producer later exposes the trailing NG-only month."
    )
