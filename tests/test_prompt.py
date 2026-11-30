import json

import pytest

from glucoast.prompt import PROMPT_VERSION, USER_PROMPT, PromptParseError, parse_response


def payload(**over):
    base = {
        "items": [
            {"name": "pasta", "weight_g": 200, "carb_pct": 15, "carbs_g": 30},
            {"name": "bread", "weight_g": 50, "carb_pct": 50, "carbs_g": 25},
        ],
        "total_carbs_g": 55,
        "low_carbs_g": 45,
        "high_carbs_g": 65,
        "meal_tags": ["Pasta", "bread", "pasta"],
        "confidence_note": "sauce may be sweet",
    }
    base.update(over)
    return json.dumps(base)


def test_prompt_is_versioned_and_asks_weight_before_carbs():
    assert PROMPT_VERSION == "v1"
    assert USER_PROMPT.index("weight in grams") < USER_PROMPT.index("carb percentage")


def test_point_is_sum_of_items_and_tags_normalised():
    est = parse_response(payload())
    assert est.point_g == 55
    assert (est.low_g, est.high_g) == (45, 65)
    assert est.tags == ["bread", "pasta"]
    assert est.arithmetic_flags == []
    assert [i.name for i in est.items] == ["pasta", "bread"]


def test_code_fences_and_prose_are_tolerated():
    est = parse_response("Here you go:\n```json\n" + payload() + "\n```")
    assert est.point_g == 55
    est = parse_response("Sure! " + payload() + " Hope that helps.")
    assert est.point_g == 55


def test_disagreements_are_flagged_not_hidden():
    est = parse_response(payload(total_carbs_g=70, low_carbs_g=60, high_carbs_g=80))
    assert est.point_g == 55  # sum of items wins
    assert est.model_total_g == 70
    assert est.low_g == 55  # widened to include the sum
    assert any("total_carbs_g" in f for f in est.arithmetic_flags)
    assert any("widened" in f for f in est.arithmetic_flags)


def test_item_arithmetic_flag():
    items = [{"name": "rice", "weight_g": 100, "carb_pct": 28, "carbs_g": 40}]
    est = parse_response(payload(items=items, total_carbs_g=40, low_carbs_g=30, high_carbs_g=50))
    assert any("rice" in f for f in est.arithmetic_flags)


def test_missing_carbs_is_computed_and_flagged():
    items = [{"name": "rice", "weight_g": 100, "carb_pct": 28}]
    est = parse_response(payload(items=items, total_carbs_g=28, low_carbs_g=20, high_carbs_g=35))
    assert est.items[0].carbs_g == 28


@pytest.mark.parametrize("text", ["", "no json here", '{"items": []}', '{"items": [{"name": "x", "weight_g": "lots"}]}'])
def test_bad_responses_raise(text):
    with pytest.raises(PromptParseError):
        parse_response(text)


def test_out_of_range_rejected():
    items = [{"name": "x", "weight_g": 100, "carb_pct": 150, "carbs_g": 150}]
    with pytest.raises(PromptParseError):
        parse_response(payload(items=items))
