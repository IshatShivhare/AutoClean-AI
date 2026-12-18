import pytest

from autoclean.cleaning import CleaningPlan, apply_plan
from autoclean.cleaning.rules import detect_issues
from autoclean.llm.cleaning_advisor import (
    AICleaningAdvice,
    AIMapping,
    AISuggestion,
    advise_cleaning,
    build_cleaning_prompt,
)
from autoclean.llm.client import LLMError
from autoclean.profiling import profile_frame


@pytest.fixture
def setup(messy_df):
    profile = profile_frame(messy_df)
    return messy_df, profile, detect_issues(profile)


def advice(*items, summary="Mostly fine."):
    return AICleaningAdvice(summary=summary, suggestions=list(items))


def item(**kw):
    base = {"category": "labels", "issue": "x", "reasoning": "because"}
    return AISuggestion(**{**base, **kw})


def test_without_llm_returns_rules(setup):
    df, profile, rules = setup
    result = advise_cleaning(df, profile, rules, None, share_samples=True)
    assert result.suggestions == rules and not result.used_ai


def test_llm_error_falls_back_with_note(setup, fake_llm_factory):
    df, profile, rules = setup
    llm = fake_llm_factory({AICleaningAdvice: LLMError("quota")})
    result = advise_cleaning(df, profile, rules, llm, share_samples=True)
    assert result.suggestions == rules and not result.used_ai
    assert "quota" in result.notes[0]


def test_ai_mapping_merges_with_rule_mapping(setup, fake_llm_factory):
    df, profile, rules = setup
    reply = advice(
        item(
            column="Country",
            operation="map_values",
            mapping=[
                AIMapping(source="USA", target="United States"),
                AIMapping(source="CA", target="Canada"),
                AIMapping(source="Brasil", target="Brazil"),  # not in the data: dropped
            ],
        )
    )
    result = advise_cleaning(
        df, profile, rules, fake_llm_factory({AICleaningAdvice: reply}), share_samples=True
    )
    assert result.used_ai and result.summary == "Mostly fine."
    country = next(
        s for s in result.suggestions if s.column == "Country" and s.category == "labels"
    )
    assert country.source == "ai"
    targets = {p["from"]: p["to"] for p in country.params["mapping"]}
    assert targets["U.S.A"] == "United States"  # rule variant follows the AI's canonical name
    assert "Brasil" not in targets
    cleaned, _ = apply_plan(df, CleaningPlan(steps=[country.to_step()]))
    assert set(cleaned["Country"]) == {"United States", "Canada", "Mexico"}


def test_invalid_ai_items_are_discarded(setup, fake_llm_factory):
    df, profile, rules = setup
    reply = advice(
        item(column="NotAColumn", category="missing", operation="fill_mode"),
        item(column="FirstName", category="missing", operation="fill_mean"),  # text column
        item(column="Plan", category="missing", operation="fill_constant"),  # no value
        item(
            column="Country",
            operation="map_values",
            mapping=[AIMapping(source="Atlantis", target="X")],
        ),
    )
    result = advise_cleaning(
        df, profile, rules, fake_llm_factory({AICleaningAdvice: reply}), share_samples=True
    )
    assert result.discarded == 4
    assert "4 AI suggestion(s) were ignored" in result.notes[0]
    assert {(s.column, s.category) for s in result.suggestions} == {
        (s.column, s.category) for s in rules
    }


def test_ai_category_must_match_its_operation(setup, fake_llm_factory):
    """Regression: a fill step filed under 'types' replaced the to_numeric step and ran too early."""
    df, profile, rules = setup
    reply = advice(
        item(column="Monthly_Spend", category="types", operation="fill_median"),
        item(column="Plan", category="missing", operation="drop_column", reasoning="Mostly noise."),
    )
    result = advise_cleaning(
        df, profile, rules, fake_llm_factory({AICleaningAdvice: reply}), share_samples=True
    )
    found = {(s.column, s.category): s for s in result.suggestions}
    assert result.discarded == 1
    assert found[("Monthly_Spend", "types")].operation == "to_numeric"
    assert found[("Plan", "missing")].operation == "drop_column"


def test_ai_can_override_a_rule_choice(setup, fake_llm_factory):
    df, profile, rules = setup
    reply = advice(
        item(
            column="Plan",
            category="missing",
            operation="fill_constant",
            fill_value="None",
            reasoning="A missing plan most likely means no subscription.",
        )
    )
    result = advise_cleaning(
        df, profile, rules, fake_llm_factory({AICleaningAdvice: reply}), share_samples=True
    )
    plan = next(s for s in result.suggestions if s.column == "Plan" and s.category == "missing")
    assert plan.operation == "fill_constant" and plan.params == {"value": "None"}
    assert "fill_mode" in plan.alternatives
    assert plan.id == "missing:Plan"


def test_no_values_leave_the_machine_without_consent(setup, fake_llm_factory):
    df, profile, rules = setup
    prompt = build_cleaning_prompt(profile, rules, share_samples=False)
    for value in ("Alice", "U.S.A", "$210,000", "Gold"):
        assert value not in prompt
    assert "Country" in prompt  # column names and statistics are shared
    reply = advice(
        item(
            column="Country", operation="map_values", mapping=[AIMapping(source="USA", target="US")]
        )
    )
    llm = fake_llm_factory({AICleaningAdvice: reply})
    result = advise_cleaning(df, profile, rules, llm, share_samples=False)
    assert result.discarded == 1
    assert "U.S.A" not in llm.prompts[0]


def test_values_are_shared_with_consent(setup, fake_llm_factory):
    df, profile, rules = setup
    llm = fake_llm_factory({AICleaningAdvice: advice()})
    advise_cleaning(df, profile, rules, llm, share_samples=True)
    assert "U.S.A" in llm.prompts[0]
