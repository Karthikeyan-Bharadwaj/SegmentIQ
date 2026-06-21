"""Optional local-LLM persona text per segment (Ollama only, off by default).

No Anthropic API is used. When disabled (the default) we return a deterministic
template-based blurb so the rest of the pipeline never depends on a model server.
"""

from __future__ import annotations

import pandas as pd

from .config import PersonaConfig
from .logging_setup import get_logger

log = get_logger(__name__)


def _template_persona(row: pd.Series) -> str:
    return (
        f"Segment '{row['name']}' has {int(row['n_customers'])} customers with a median of "
        f"{row['frequency']:.0f} repeat purchases, median spend ${row['monetary']:.0f}, and "
        f"last seen ~{row['recency_days']:.0f} days ago."
    )


def generate_personas(profile: pd.DataFrame, cfg: PersonaConfig) -> dict[int, str]:
    out: dict[int, str] = {}
    for _, row in profile.iterrows():
        seg = int(row["segment"])
        if not cfg.enabled:
            out[seg] = _template_persona(row)
            continue
        try:
            out[seg] = _ollama_persona(row, cfg)
        except Exception as exc:  # pragma: no cover - network/optional
            log.warning("persona generation failed (%s); using template", exc)
            out[seg] = _template_persona(row)
    return out


def _ollama_persona(row: pd.Series, cfg: PersonaConfig) -> str:  # pragma: no cover
    import requests

    prompt = (
        "Write a 2-sentence marketing persona for this customer segment. "
        f"Name: {row['name']}. Customers: {int(row['n_customers'])}. "
        f"Median repeat purchases: {row['frequency']:.0f}. "
        f"Median spend: ${row['monetary']:.0f}. "
        f"Days since last purchase: {row['recency_days']:.0f}."
    )
    resp = requests.post(
        f"{cfg.host}/api/generate",
        json={"model": cfg.model, "prompt": prompt, "stream": False},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()
