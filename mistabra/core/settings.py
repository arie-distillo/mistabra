from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(start: Path | None = None) -> Path | None:
    """Load MISTABRA_* style variables from the first `.env` found in `start` (default: the current directory) or its
    parents. Variables already set in the environment win. Returns the file used, if any. No dependency needed."""
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        f = d / ".env"
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip().removeprefix("export ").strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                elif " #" in v:
                    v = v.split(" #", 1)[0].strip()
                os.environ.setdefault(k, v)
            return f
    return None


KEY_VARS = {"anthropic": ["ANTHROPIC_API_KEY"], "openai": ["OPENAI_API_KEY"], "openrouter": ["OPENROUTER_API_KEY"]}


def _key_for(provider: str, env) -> tuple[str | None, str | None]:
    """The API key for this provider: MISTABRA_API_KEY first, then only the provider's own variable — never another
    service's key. Returns (variable name, value)."""
    for var in ["MISTABRA_API_KEY", *KEY_VARS.get(provider, [])]:
        if env.get(var):
            return var, env[var]
    return None, None


def describe_key(provider: str) -> str:
    var, val = _key_for(provider, os.environ)
    return f"{var}={val[:6]}…{val[-4:]}" if val and len(val) > 12 else (f"{var}=(short)" if val else "no key")


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() not in ("", "0", "false", "no")



def _log_path(value: str | None, kind: str) -> Path | None:
    """MISTABRA_CALL_LOG / MISTABRA_FAILURE_LOG: a file (appended to), or a folder — an existing one, or a path without
    an extension, or one ending in a separator — which gets a new file per run: <folder>/<kind>-<YYYYMMDD-HHMMSS>.jsonl."""
    if not value:
        return None
    p = Path(value)
    if p.is_dir() or not p.suffix or value.endswith(("/", "\\")):
        return p / f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    return p

@dataclass
class Settings:
    """Everything configurable, in one place.

    LLM setup is uniform across providers (all calls go through PydanticAI): `provider` picks the model class, `model` (reasoning tier) and
    `fast_model` (operational tier) pick the models, `api_key` and `base_url` pass through.
    `force_fake` wins over any key, so tests can never reach a paid model.
    """
    provider: str = "fake"                  # fake | anthropic | openai (any OpenAI-compatible endpoint) | openrouter
    model: str = ""                         # reasoning tier: writing, linking and assessing hypotheses
    fast_model: str = ""                    # fast tier: selecting observations (defaults to model)
    api_key: str | None = None
    base_url: str | None = None
    force_fake: bool = False
    timeout_s: float = 120.0
    cache_path: Path | None = None          # optional on-disk cache of model outputs (SQLite); in-memory otherwise
    max_tokens: int = 4000                  # per call; thinking models count their reasoning against it
    reasoning: str | None = None            # None = model default | none | low | medium | high (openai / openrouter)
    failure_log: Path | None = None         # append failed model calls (prompt, raw output, error) as JSON lines
    call_log: Path | None = None            # append every model call (prompt, validated output; cached ones too) as JSON lines
    temperature: float = 0.0                # sampling temperature for every call
    cache_salt: str = ""                    # part of the cache key: a different salt gives a fresh, independently cached run
    concurrency: int = 8                    # model requests in flight at once (independent calls run in parallel)

    max_calls: int | None = None            # stop with an error after this many model calls (cache hits are free)
    unconfirmed_cap: float = 0.8            # highest strength while no supporting signal is confirmed by a person
    proposed_weight: float = 0.5            # weight of a signal nobody has reviewed; confirmed = 1, rejected = 0
    max_earlier: int = 60                   # earlier observations shown beside a new one, the most recent: groups are looked for among them
    signal_floor: float = 0.2               # a signal weaker than this, for or against, is shown but does not add up
    baseline_band: float = 0.2              # a hypothesis whose effect on the risk is weaker than this counts as a baseline
    stands_out_margin: float = 0.2          # how much stronger than its best baseline a hypothesis must be to stand out

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """Settings from MISTABRA_* environment variables, after loading a `.env` file if one is found."""
        load_dotenv()
        e = os.environ
        s = cls(
            provider=e.get("MISTABRA_PROVIDER", "fake"),
            model=e.get("MISTABRA_MODEL", ""),
            fast_model=e.get("MISTABRA_FAST_MODEL", ""),
            api_key=_key_for(e.get("MISTABRA_PROVIDER", "fake"), e)[1],
            base_url=e.get("MISTABRA_BASE_URL"),
            force_fake=_truthy(e.get("MISTABRA_FORCE_FAKE")),
            cache_path=Path(e["MISTABRA_CACHE"]) if e.get("MISTABRA_CACHE") else None,
            max_tokens=int(e.get("MISTABRA_MAX_TOKENS") or 4000),
            reasoning=e.get("MISTABRA_REASONING") or None,
            failure_log=_log_path(e.get("MISTABRA_FAILURE_LOG"), "failures"),
            call_log=_log_path(e.get("MISTABRA_CALL_LOG"), "calls"),
            concurrency=int(e.get("MISTABRA_CONCURRENCY") or 8),
            temperature=float(e.get("MISTABRA_TEMPERATURE") or 0.0),
            signal_floor=float(e.get("MISTABRA_SIGNAL_FLOOR") or 0.2),
            baseline_band=float(e.get("MISTABRA_BASELINE_BAND") or 0.2),
            stands_out_margin=float(e.get("MISTABRA_STANDS_OUT_MARGIN") or 0.2),
            max_calls=int(e["MISTABRA_MAX_CALLS"]) if e.get("MISTABRA_MAX_CALLS") else None,
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        s.__post_init__()
        return s

    def __post_init__(self):
        if not self.model:
            self.model = {"anthropic": "claude-sonnet-4-5", "openai": "gpt-4o", "openrouter": "anthropic/claude-sonnet-4.5"}.get(self.provider, "fake-model")
        if not self.fast_model:
            self.fast_model = self.model
        if self.reasoning not in (None, "none", "low", "medium", "high"):
            raise ValueError(f"reasoning must be none | low | medium | high, not {self.reasoning!r}")
        for name in ("proposed_weight", "unconfirmed_cap", "signal_floor", "baseline_band",
                     "stands_out_margin"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, not {v}")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be between 0 and 2, not {self.temperature}")
        for name in ("concurrency", "max_tokens", "max_earlier"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a whole number of at least 1, not {v!r}")

    def thresholds(self):
        """The numbers the method uses, to be recorded in a journal (`thresholds_set`)."""
        from ..ontology.combine import Thresholds
        return Thresholds(signal_floor=self.signal_floor, baseline_band=self.baseline_band, stands_out_margin=self.stands_out_margin,
                          proposed_weight=self.proposed_weight, unconfirmed_cap=self.unconfirmed_cap)

    @property
    def uses_real_llm(self) -> bool:
        return self.provider != "fake" and bool(self.api_key or self.base_url) and not self.force_fake
