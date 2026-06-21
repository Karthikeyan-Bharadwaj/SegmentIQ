"""Pydantic configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    csv_path: Path | None = None
    customer_column: str = "customer_id"
    date_column: str = "invoice_date"
    amount_column: str = "amount"
    synthetic_customers: int = Field(2000, gt=0)
    synthetic_days: int = Field(365, gt=0)
    observation_split: float = Field(0.75, gt=0, lt=1)  # calibration vs holdout boundary


class RFMConfig(BaseModel):
    scaling: Literal["robust", "standard"] = "robust"


class ClusterConfig(BaseModel):
    method: Literal["kmeans", "gmm"] = "kmeans"
    k_min: int = Field(2, ge=2)
    k_max: int = Field(8, ge=2)
    random_state: int = 42

    @model_validator(mode="after")
    def _check_k(self) -> "ClusterConfig":
        if self.k_max < self.k_min:
            raise ValueError("k_max must be >= k_min")
        return self


class CLVConfig(BaseModel):
    horizon_days: int = Field(180, gt=0)
    discount_rate_annual: float = Field(0.10, ge=0)  # for monthly discounting
    penalizer: float = Field(0.0, ge=0)


class ProjectionConfig(BaseModel):
    method: Literal["umap", "pca"] = "umap"  # falls back to PCA if umap missing


class PersonaConfig(BaseModel):
    enabled: bool = False
    backend: Literal["ollama"] = "ollama"
    model: str = "llama3"
    host: str = "http://localhost:11434"


class StoreConfig(BaseModel):
    db_path: Path = Path("artifacts/segmentiq.db")


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class AppConfig(BaseModel):
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    rfm: RFMConfig = Field(default_factory=RFMConfig)
    cluster: ClusterConfig = Field(default_factory=ClusterConfig)
    clv: CLVConfig = Field(default_factory=CLVConfig)
    projection: ProjectionConfig = Field(default_factory=ProjectionConfig)
    persona: PersonaConfig = Field(default_factory=PersonaConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


def load_config(path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return AppConfig.model_validate(raw)
