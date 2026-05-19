"""Application configuration via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="DECISIONAPI_",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # runtime
    env: str = Field(default="local")
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=False)

    # model artifacts
    model_path: Path = Field(default=Path("models/case.onnx"))
    sklearn_path: Path = Field(default=Path("models/case.pkl"))
    background_path: Path = Field(default=Path("models/shap_background.npy"))
    model_version: str = Field(default="case-gbm-0.4.0")

    # decision thresholds — PD = probability of default
    pd_approve_below: float = Field(default=0.20, ge=0.0, le=1.0)
    pd_decline_above: float = Field(default=0.50, ge=0.0, le=1.0)
    max_approved_multiple: float = Field(
        default=3.0,
        description="Cap approval at this multiple of avg monthly inflow.",
    )
    max_nsf_3mo: int = Field(default=3, ge=0)

    # parser
    max_pdf_bytes: int = Field(default=10 * 1024 * 1024)
    min_statement_months: int = Field(default=3, ge=1)

    # observability
    metrics_enabled: bool = Field(default=True)

    # http
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_cors(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"invalid log level: {v}")
        return v

    @field_validator("pd_decline_above")
    @classmethod
    def _decline_above_approve(cls, v: float, info) -> float:
        approve = info.data.get("pd_approve_below", 0.2)
        if v <= approve:
            raise ValueError("pd_decline_above must be > pd_approve_below")
        return v

    @property
    def is_production(self) -> bool:
        return self.env == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
