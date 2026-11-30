"""The fixed, versioned prompt every backend gets, and the parser for its answer.

Bump PROMPT_VERSION whenever the wording or the schema changes, so scoring can
compare prompt versions instead of mixing them.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .schema import Estimate, EstimateItem

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You estimate the carbohydrates in a meal from a photo.
You describe the food only. You never give dosing or medical advice."""

USER_PROMPT = """Look at the meal in this photo and list every food and drink you can see.

Work in this order for each item:
1. Name the food as specifically as you can (for example "white rice, cooked", "apple juice").
2. Estimate its portion weight in grams, as served. Use plates, cutlery, hands and packaging for scale.
3. Estimate its carb percentage: grams of carbohydrate per 100 g of that food as served.
4. Compute its carbs: weight_g * carb_pct / 100.

Then give a low and a high bound for the whole meal's carbs that you are about 80% sure contain the true total.
Include items with zero or near-zero carbs (meat, butter) so the list is complete.
If something is ambiguous (sweetened or not, whole or half), pick the likelier option and say so in confidence_note.

Answer with JSON only, no prose and no code fences, exactly in this shape:
{
  "items": [
    {"name": "string", "weight_g": number, "carb_pct": number, "carbs_g": number}
  ],
  "total_carbs_g": number,
  "low_carbs_g": number,
  "high_carbs_g": number,
  "meal_tags": ["string"],
  "confidence_note": "string"
}

meal_tags are short lowercase labels such as "pasta", "fruit", "drink", "sandwich", "dessert", "snack"."""

# Tolerance for flagging item arithmetic that doesn't add up (grams).
_ITEM_TOL_G = 1.0
_TOTAL_TOL_G = 2.0


class PromptParseError(ValueError):
    pass


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    # Strip ``` fences if a model added them anyway.
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost {...} block.
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise PromptParseError("no JSON object in response")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PromptParseError(f"invalid JSON: {exc}") from exc


def _num(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise PromptParseError(f"{field} is not a number")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
        if m:
            return float(m.group(0))
    raise PromptParseError(f"{field} is not a number: {value!r}")


def parse_response(text: str) -> Estimate:
    """Turn a model's text into an Estimate.

    The meal point estimate is always the sum of the item carbs as the model
    stated them, so scoring measures what the model actually said per item.
    Disagreements (item carbs vs weight * pct, model total vs sum) are kept as
    flags rather than silently fixed.
    """
    data = _extract_json(text)
    raw_items = data.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise PromptParseError("items missing or empty")

    items: list[EstimateItem] = []
    flags: list[str] = []
    for i, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise PromptParseError(f"item {i} is not an object")
        name = str(raw.get("name", "")).strip() or f"item {i + 1}"
        weight = _num(raw.get("weight_g"), f"items[{i}].weight_g")
        pct = _num(raw.get("carb_pct"), f"items[{i}].carb_pct")
        if "carbs_g" in raw and raw["carbs_g"] is not None:
            carbs = _num(raw["carbs_g"], f"items[{i}].carbs_g")
        else:
            carbs = weight * pct / 100.0
            flags.append(f"{name}: carbs_g missing, computed")
        if weight < 0 or pct < 0 or carbs < 0 or pct > 100:
            raise PromptParseError(f"item {name!r} has out-of-range values")
        if abs(weight * pct / 100.0 - carbs) > _ITEM_TOL_G:
            flags.append(
                f"{name}: carbs_g {carbs:g} != weight*pct {weight * pct / 100.0:.1f}"
            )
        items.append(EstimateItem(name=name, weight_g=weight, carb_pct=pct, carbs_g=carbs))

    point = round(sum(it.carbs_g for it in items), 1)
    model_total = None
    if data.get("total_carbs_g") is not None:
        model_total = _num(data["total_carbs_g"], "total_carbs_g")
        if abs(model_total - point) > _TOTAL_TOL_G:
            flags.append(f"total_carbs_g {model_total:g} != sum of items {point:g}")

    low = _num(data.get("low_carbs_g", point), "low_carbs_g")
    high = _num(data.get("high_carbs_g", point), "high_carbs_g")
    if low > high:
        low, high = high, low
    if not (low <= point <= high):
        flags.append(f"range {low:g}-{high:g} widened to include sum {point:g}")
        low, high = min(low, point), max(high, point)

    tags = data.get("meal_tags") or []
    if not isinstance(tags, list):
        tags = [str(tags)]
    tags = sorted({str(t).strip().lower() for t in tags if str(t).strip()})

    return Estimate(
        items=items,
        low_g=round(low, 1),
        high_g=round(high, 1),
        point_g=point,
        tags=tags,
        confidence_note=str(data.get("confidence_note", "")).strip(),
        model_total_g=model_total,
        arithmetic_flags=flags,
    )
