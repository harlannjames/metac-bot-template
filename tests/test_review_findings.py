"""One test per confirmed problem in the December 2026 review of the forecasting bot.

Every test here fails on the code as reviewed and should pass once that problem is
fixed. Copy this file into the bot's tests/ folder and run it with
`uv run pytest tests/test_review_findings.py`. It uses the stand-ins from
test_claude_bot.py, so it costs nothing and posts nothing.
"""

import json
import re

import httpx2
import pytest

import claude_bot as cb
import test_claude_bot as t
from budget import Ledger
from forecasting_tools import (
    BinaryQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import DiscreteQuestion

NAMES = ["p05", "p10", "p20", "p30", "p40", "p50", "p60", "p70", "p80", "p90", "p95"]


def values(*numbers):
    return {"reasoning": "Because.", "explanation": "Because.", **dict(zip(NAMES, numbers))}


def yes(percent):
    return {"explanation": "Because.", **t.yes(percent)}


def season(*questions, **kwargs):
    return t.FakeMetaculus({cb.SPRING_2027: list(questions)}, **kwargs)


def numeric(low, high, *, open_low, open_high):
    return t.make(
        NumericQuestion, lower_bound=low, upper_bound=high,
        open_lower_bound=open_low, open_upper_bound=open_high,
    )


class BrokenApi(t.FakeApi):
    """Answers every call with an HTTP error until `status` is set to None."""

    def __init__(self, forecasts, status):
        super().__init__(forecasts)
        self.status = status

    def __call__(self, request):
        if self.status is None:
            return super().__call__(request)
        error = {"type": "api_error", "message": "stand-in error"}
        return httpx2.Response(self.status, json={"type": "error", "error": error})


@pytest.mark.parametrize("status", [401, 429, 500, 529])
def test_1_an_outage_does_not_use_up_a_question(tmp_path, status):
    api = BrokenApi([yes(50)], status)
    metaculus = season(t.make(BinaryQuestion))
    for _ in range(3):
        t.run(tmp_path, api, metaculus)
    api.status = None
    t.run(tmp_path, api, metaculus)
    assert metaculus.predictions, "the question is still open but was given up on"


def test_2_skipping_a_main_season_question_is_reported(tmp_path):
    Ledger(tmp_path / "spend.csv", 1).add(999, cb.SPRING_2027, "full", "posted", 97.0)
    tally, _ = t.run(tmp_path, t.FakeApi([yes(50)]), season(t.make(BinaryQuestion)))
    assert tally.problems, "a main-season question was skipped and the run stays green"


def test_3a_equal_percentiles_on_an_open_lower_edge(tmp_path):
    question = t.make(
        DiscreteQuestion, lower_bound=9.5, upper_bound=29.5, open_lower_bound=True,
        open_upper_bound=True, cdf_size=21,
    )
    answer = values(8, 8, 10, 11, 11, 12, 13, 14, 15, 17, 19)
    metaculus = season(question)
    t.run(tmp_path, t.FakeApi([answer]), metaculus)
    assert metaculus.predictions


def test_3b_one_odd_forecast_of_five_is_dropped_alone(tmp_path):
    good = values(1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 16)
    odd = values(0, 0, 0, 1, 2, 3, 4, 5, 6, 8, 10)
    metaculus = season(numeric(0, 20, open_low=True, open_high=True))
    t.run(tmp_path, t.FakeApi([good, good, odd, good, good]), metaculus)
    assert metaculus.predictions


@pytest.mark.parametrize("name", ["BinaryAnswer", "MultipleChoiceAnswer", "NumericAnswer", "DateAnswer"])
def test_4_the_answer_form_does_not_ask_for_reasoning(name):
    assert not {"reasoning", "thinking", "trace"} & set(getattr(cb, name).model_fields)


def test_5_the_test_run_is_never_green_without_a_post(tmp_path):
    api = BrokenApi([yes(50)], 401)
    area = t.FakeMetaculus({cb.TEST_AREA: [t.make(BinaryQuestion, n) for n in range(1, 5)]})
    for press in range(1, 6):
        tally, _ = t.run(tmp_path, api, area, mode="test", limit=4)
        assert tally.problems, f"press {press} is green although nothing was posted"


def test_6_a_missing_comment_is_added_by_a_later_run(tmp_path):
    question = t.make(BinaryQuestion)
    metaculus = season(question, comment_failures=99)
    t.run(tmp_path, t.FakeApi([yes(50)]), metaculus)
    question.already_forecasted = True  # what Metaculus reports after the forecast lands
    metaculus.comment_failures = 0
    t.run(tmp_path, t.FakeApi([yes(50)]), metaculus)
    assert metaculus.comments


@pytest.mark.parametrize(
    "names", [["0-1", "2–3", "Other"], ["0-1", "2-3 ", "Other"], ["0-1", "2-3", "other"]]
)
def test_7_option_names_survive_small_differences(tmp_path, names):
    question = t.make(MultipleChoiceQuestion, options=["0-1", "2-3", "Other"])
    answer = {
        "reasoning": "Because.", "explanation": "Because.",
        "options": [
            {"option": name, "probability_percent": chance}
            for name, chance in zip(names, [20, 50, 30])
        ],
    }
    api, metaculus = t.FakeApi([answer]), season(question)
    t.run(tmp_path, api, metaculus)
    # Listing the exact names in the answer form (an "enum") is an equally good fix.
    forms = [json.dumps(b["output_config"]["format"]) for b, _ in api.requests if "tools" not in b]
    names_are_fixed = all('"2-3"' in form and '"Other"' in form for form in forms)
    assert metaculus.predictions or names_are_fixed


def test_8_a_forecast_near_zero_stays_near_zero(tmp_path):
    metaculus = season(numeric(0, 100, open_low=False, open_high=True))
    answer = values(0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.2, 2, 3, 5, 8)
    t.run(tmp_path, t.FakeApi([answer]), metaculus)
    curve = [float(point) for point in metaculus.predictions[1]]
    assert curve[1] - curve[0] > 0.10, f"only {curve[1] - curve[0]:.1%} below 0.5; the forecast says about 35%"


def test_9_pauses_do_not_refill_the_search_allowance(tmp_path):
    paused = t.sse([t.text("Still searching.")], stop_reason="pause_turn")
    api = t.FakeApi([yes(50)], research=[paused] * 5)
    t.run(tmp_path, api, season(t.make(BinaryQuestion)))
    allowed = [body["tools"][0]["max_uses"] for body, _ in api.requests if "tools" in body]
    assert sum(allowed) <= 3 * cb.FULL.searches, f"up to {sum(allowed)} searches for one question"


def test_12_cut_off_replies_are_counted(tmp_path):
    class CutOff(t.FakeApi):
        def __call__(self, request):
            reply = super().__call__(request)
            if "tools" in json.loads(request.content):
                return reply
            text = re.sub(r"event: message_delta.*", "", reply.text, flags=re.S)
            return httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"})

    _, whole = t.run(tmp_path / "whole", t.FakeApi([yes(50)]), season(t.make(BinaryQuestion)))
    _, cut = t.run(tmp_path / "cut", CutOff([yes(50)]), season(t.make(BinaryQuestion)))
    assert cut.spent_this_cycle() > 0.5 * whole.spent_this_cycle()
