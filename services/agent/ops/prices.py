"""Model prices for the cost estimate in the LLM Ops report.

The file is JSON: {"provider/model": {"input_per_1m_paise": 0, "output_per_1m_paise": 0}}.
Prices are whole paise per one million tokens. A missing file, or a model with no entry, means
cost 0. A bad file is an error that names the field: we never guess what it meant.
Cost is worked out at report time and never stored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PRICE_FIELDS = ("input_per_1m_paise", "output_per_1m_paise")
_TOKENS_PER_PRICE_UNIT = 1_000_000


class PriceFileError(ValueError):
    """The price file is wrong. The message names the field (never the file's values)."""


@dataclass(frozen=True)
class Price:
    """Paise per one million tokens, for input and for output."""

    input_per_1m_paise: int = 0
    output_per_1m_paise: int = 0


def _parse_entry(key: str, entry: object) -> Price:
    """One model's prices, or PriceFileError naming the field."""
    if not isinstance(entry, dict):
        raise PriceFileError(f'"{key}": must be an object with {" and ".join(PRICE_FIELDS)}')
    for name in entry:
        if name not in PRICE_FIELDS:
            raise PriceFileError(f'"{key}": unknown field "{name}"')
    values: dict[str, int] = {}
    for name in PRICE_FIELDS:
        if name not in entry:
            raise PriceFileError(f'"{key}.{name}": is missing')
        value = entry[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise PriceFileError(f'"{key}.{name}": must be a whole number of paise')
        if value < 0:
            raise PriceFileError(f'"{key}.{name}": must not be negative')
        values[name] = value
    return Price(**values)


def parse_prices(data: object) -> dict[str, Price]:
    """Check a decoded price file and return {"provider/model": Price}."""
    if not isinstance(data, dict):
        raise PriceFileError("the file must be a JSON object of provider/model entries")
    prices: dict[str, Price] = {}
    for key, entry in data.items():
        provider, _slash, model = key.partition("/")
        if not provider or not model:
            raise PriceFileError(f'"{key}": the key must look like provider/model')
        prices[key] = _parse_entry(key, entry)
    return prices


def load_prices(path: Path | None) -> dict[str, Price]:
    """Read the price file. No path or no file gives no prices (every cost is 0)."""
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise PriceFileError(f"the file is not valid JSON (line {error.lineno})") from None
    except OSError:
        raise PriceFileError("the file could not be read") from None
    return parse_prices(data)


def cost_paise(price: Price | None, input_tokens: int, output_tokens: int) -> int:
    """Estimated cost in whole paise (rounded down). No price means 0."""
    if price is None:
        return 0
    total = input_tokens * price.input_per_1m_paise + output_tokens * price.output_per_1m_paise
    return total // _TOKENS_PER_PRICE_UNIT
