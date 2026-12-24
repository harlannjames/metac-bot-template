"""Offline tests. A stand-in replaces both Claude and Metaculus, so nothing here
costs money or posts anything."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import claude_bot as cb
from budget import Ledger, cost_of, cycle_start
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import DiscreteQuestion

BRIEF = "The official source shows the value. " * 20
SOON = datetime.now(timezone.utc) + timedelta(hours=2)


def sse(content, stop_reason="end_turn"):
    """Encode a reply the way the streaming API sends it."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1", "type": "message", "role": "assistant",
                "model": cb.MODEL, "content": [], "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 0},
            },
        }
    ]
    for index, block in enumerate(content):
        start = {**block, "text": ""} if block["type"] == "text" else block
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        if block["type"] == "text":
            events.append({
                "type": "content_block_delta", "index": index,
                "delta": {"type": "text_delta", "text": block["text"]},
            })
        events.append({"type": "content_block_stop", "index": index})
    events.append({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": 1000},
    })
    events.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def text(value):
    return {"type": "text", "text": value}


class FakeApi:
    """Answers research calls with a brief and forecast calls from a list."""

    def __init__(self, forecasts, research=None):
        self.forecasts = list(forecasts)
        self.research = list(research or [])
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((body, request.headers))
        if "tools" in body:
            reply = self.research.pop(0) if self.research else sse([text(BRIEF)])
        else:
            answer = self.forecasts.pop(0) if len(self.forecasts) > 1 else self.forecasts[0]
            reply = sse([text(json.dumps(answer))])
        return httpx2.Response(200, text=reply, headers={"content-type": "text/event-stream"})

    def client(self):
        return anthropic.AsyncAnthropic(
            api_key="test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self)),
        )


class FakeMetaculus:
    def __init__(self, by_tournament, comment_failures=0):
        self.by_tournament = by_tournament
        self.comment_failures = comment_failures
        self.predictions = {}
        self.comments = []
        self.asked_for = []

    def get_all_open_questions_from_tournament(self, tournament):
        self.asked_for.append(tournament)
        return self.by_tournament.get(tournament, [])

    def post_binary_question_prediction(self, question_id, value):
        self.predictions[question_id] = value

    post_numeric_question_prediction = post_binary_question_prediction
    post_multiple_choice_question_prediction = post_binary_question_prediction

    def post_question_comment(self, post_id, comment, **kwargs):
        if self.comment_failures:
            self.comment_failures -= 1
            raise ConnectionError("down")
        self.comments.append((post_id, comment))


def make(kind, number=1, **extra):
    return kind(
        question_text=f"Question {number}?", id_of_post=number, id_of_question=number,
        page_url=f"https://example.com/{number}", close_time=SOON,
        already_forecasted=False, **extra,
    )


def run(tmp_path, api, metaculus, mode="tournament", **kwargs):
    ledger = Ledger(tmp_path / "spend.csv", 1)
    client = cb.RetryingPoster(metaculus, wait_seconds=0)
    tally = cb.run(mode, claude=api.client(), client=client, ledger=ledger, **kwargs)
    return tally, ledger


def yes(percent):
    return {"explanation": "Because.", "probability_yes_percent": percent}


def spread(start, step, count=11):
    names = ["p05", "p10", "p20", "p30", "p40", "p50", "p60", "p70", "p80", "p90", "p95"]
    return {"explanation": "Because.", **{n: start + step * i for i, n in enumerate(names)}}


def test_binary_is_averaged_posted_and_commented(tmp_path):
    api = FakeApi([yes(p) for p in (10, 20, 30, 40, 50)])
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    tally, ledger = run(tmp_path, api, metaculus)
    assert not tally.problems
    assert metaculus.predictions[1] == pytest.approx(0.30)
    assert "Because." in metaculus.comments[0][1]
    # One research call and five forecasts, each 1,000 tokens in and out.
    assert len(api.requests) == 6
    assert ledger.spent_this_cycle() == pytest.approx(6 * 0.024)


def test_enters_the_spring_season_and_minibench(tmp_path):
    metaculus = FakeMetaculus({})
    run(tmp_path, FakeApi([yes(50)]), metaculus)
    assert metaculus.asked_for == [33232, "minibench"]


def test_test_mode_only_touches_the_test_area(tmp_path):
    metaculus = FakeMetaculus({})
    run(tmp_path, FakeApi([yes(50)]), metaculus, mode="test")
    assert metaculus.asked_for == ["bot-testing-area"]


def test_extreme_forecasts_are_pulled_in(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    run(tmp_path, FakeApi([yes(100)]), metaculus)
    assert metaculus.predictions[1] == pytest.approx(0.98)


def test_multiple_choice(tmp_path):
    answer = {
        "explanation": "Because.",
        "options": [
            {"option": "B", "probability_percent": 30},
            {"option": "A", "probability_percent": 70},
        ],
    }
    question = make(MultipleChoiceQuestion, options=["A", "B"])
    metaculus = FakeMetaculus({cb.SPRING_2027: [question]})
    tally, _ = run(tmp_path, FakeApi([answer]), metaculus)
    assert not tally.problems
    assert metaculus.predictions[1] == pytest.approx({"A": 0.7, "B": 0.3})


BOUNDS = dict(lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True)


def check_cdf(cdf, size):
    assert len(cdf) == size
    assert cdf[0] == 0 and cdf[-1] < 1
    assert all(a < b for a, b in zip(cdf, cdf[1:]))


def test_numeric_makes_a_valid_curve(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(NumericQuestion, **BOUNDS)]})
    tally, _ = run(tmp_path, FakeApi([spread(20, 5)]), metaculus)
    assert not tally.problems
    check_cdf(metaculus.predictions[1], 201)
    assert metaculus.predictions[1][90] == pytest.approx(0.5, abs=0.02)


def test_discrete_makes_a_valid_curve(tmp_path):
    question = make(
        DiscreteQuestion, lower_bound=-0.5, upper_bound=10.5, cdf_size=12,
        open_lower_bound=False, open_upper_bound=True,
    )
    metaculus = FakeMetaculus({cb.SPRING_2027: [question]})
    tally, _ = run(tmp_path, FakeApi([spread(1, 0.7)]), metaculus)
    assert not tally.problems
    check_cdf(metaculus.predictions[1], 12)


def test_date_makes_a_valid_curve(tmp_path):
    names = [k for k in spread(0, 1) if k != "explanation"]
    answer = {"explanation": "Because."} | {
        n: f"2027-03-{i + 5:02d}T00:00:00Z" for i, n in enumerate(names)
    }
    question = make(
        DateQuestion,
        lower_bound=datetime(2027, 3, 1, tzinfo=timezone.utc),
        upper_bound=datetime(2027, 4, 1, tzinfo=timezone.utc),
        open_lower_bound=False, open_upper_bound=True,
    )
    metaculus = FakeMetaculus({cb.SPRING_2027: [question]})
    tally, _ = run(tmp_path, FakeApi([answer]), metaculus)
    assert not tally.problems
    check_cdf(metaculus.predictions[1], 201)


def test_bad_forecasts_are_never_posted(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(NumericQuestion, **BOUNDS)]})
    tally, ledger = run(tmp_path, FakeApi([spread(80, -5)]), metaculus)
    assert metaculus.predictions == {}
    assert "increasing order" in tally.problems[0]
    assert ledger.failures(1) == 1


def test_gives_up_after_three_failures(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    api = FakeApi([yes(500)])
    for _ in range(5):
        run(tmp_path, api, metaculus)
    assert len(api.requests) == 3 * 6


def test_empty_research_is_a_failure(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    api = FakeApi([yes(50)], research=[sse([text("Nothing.")])])
    tally, _ = run(tmp_path, api, metaculus)
    assert metaculus.predictions == {}
    assert "research brief was empty" in tally.problems[0]


def test_paused_research_is_resumed(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    api = FakeApi([yes(50)], research=[sse([text("Looking.")], "pause_turn")])
    tally, _ = run(tmp_path, api, metaculus)
    assert not tally.problems
    assert [m["role"] for m in api.requests[1][0]["messages"]] == ["user", "assistant"]


def test_comment_is_retried(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]}, comment_failures=2)
    tally, _ = run(tmp_path, FakeApi([yes(50)]), metaculus)
    assert not tally.problems and len(metaculus.comments) == 1


def test_missing_comment_is_reported(tmp_path):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]}, comment_failures=99)
    tally, _ = run(tmp_path, FakeApi([yes(50)]), metaculus)
    assert "posting the comment failed" in tally.problems[0]


def test_answered_questions_are_skipped(tmp_path):
    question = make(BinaryQuestion)
    question.already_forecasted = True
    api = FakeApi([yes(50)])
    run(tmp_path, api, FakeMetaculus({cb.SPRING_2027: [question]}))
    assert api.requests == []


def test_one_bad_question_does_not_stop_the_others(tmp_path):
    good, bad = make(BinaryQuestion, 1), make(NumericQuestion, 2, **BOUNDS)
    metaculus = FakeMetaculus({cb.SPRING_2027: [bad, good]})
    tally, _ = run(tmp_path, FakeApi([yes(50)]), metaculus)
    assert list(metaculus.predictions) == [1]
    assert len(tally.problems) == 1


def test_public_log_has_no_forecast(tmp_path, capsys):
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    run(tmp_path, FakeApi([yes(37)]), metaculus)
    printed = capsys.readouterr().out
    assert "37" not in printed and "Because" not in printed
    assert (tmp_path / "spend.csv").read_text().splitlines()[0] == (
        "time_utc,question_id,tournament,effort_tier,status,usd"
    )


def test_spending_rules(tmp_path):
    def tier(tournament, day, *spent):
        path = tmp_path / f"{tournament}{day}{spent}.csv"
        path.write_text(
            "time_utc,question_id,tournament,effort_tier,status,usd\n"
            + "".join(f"2027-02-01T01:00:00+00:00,1,{t},full,posted,{usd}\n" for t, usd in spent)
        )
        now = datetime(2027, 2, day, tzinfo=timezone.utc)
        return cb.choose_tier(tournament, Ledger(path, 1), now)

    main = cb.SPRING_2027
    assert tier(main, 2) is cb.FULL
    assert tier(main, 2, (main, 40)) is cb.LIGHT  # too fast for the start of a month
    assert tier(main, 15, (main, 40)) is cb.FULL
    assert tier(main, 27, (main, 86)) is cb.LIGHT
    assert tier(main, 27, (main, 97)) is None
    assert tier("minibench", 2, (main, 60)) is cb.LIGHT
    assert tier("minibench", 2, ("minibench", 20)) is None
    assert tier(main, 15, ("minibench", 20)) is cb.FULL


def test_credit_month():
    utc = timezone.utc
    assert cycle_start(datetime(2027, 1, 5, tzinfo=utc), 9) == datetime(2026, 12, 9, tzinfo=utc)
    assert cycle_start(datetime(2027, 1, 9, tzinfo=utc), 9) == datetime(2027, 1, 9, tzinfo=utc)
    assert cycle_start(datetime(2027, 3, 30, tzinfo=utc), 31) == datetime(2027, 2, 28, tzinfo=utc)
    assert cycle_start(datetime(2027, 2, 28, tzinfo=utc), 31) == datetime(2027, 2, 28, tzinfo=utc)


@pytest.mark.parametrize("text, day", [("9", 9), (" 9th\n", 9), ("31", 31), ("", 1), (None, 1)])
def test_reset_day_is_read_kindly(text, day):
    assert cb.read_reset_day(text) == day


def test_cost_includes_searches_and_cache():
    usage = SimpleNamespace(
        input_tokens=100_000, output_tokens=10_000,
        cache_creation_input_tokens=100_000, cache_read_input_tokens=1_000_000,
        server_tool_use=SimpleNamespace(web_search_requests=10),
    )
    assert cost_of(usage, cb.MODEL) == pytest.approx(0.4 + 0.2 + 0.5 + 0.2 + 0.1)


def test_request_shape(tmp_path):
    api = FakeApi([yes(50)])
    run(tmp_path, api, FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]}))
    research, headers = api.requests[0]
    forecast, _ = api.requests[1]
    assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    assert [t["type"] for t in research["tools"]] == ["web_search_20260318", "web_fetch_20260318"]
    assert research["fallbacks"] == "default"
    assert forecast["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert not {"temperature", "tool_choice", "thinking"} & (set(research) | set(forecast))


class Refusal(Exception):
    def __init__(self, code):
        self.response = SimpleNamespace(status_code=code)


@pytest.mark.parametrize("code, tries, status", [(400, 1, "failed"), (503, 4, "outage")])
def test_failed_posts_say_what_went_wrong(tmp_path, code, tries, status):
    class Closed(FakeMetaculus):
        attempts = 0

        def post_binary_question_prediction(self, question_id, value):
            self.attempts += 1
            raise Refusal(code)

    metaculus = Closed({cb.SPRING_2027: [make(BinaryQuestion)]})
    tally, ledger = run(tmp_path, FakeApi([yes(37)]), metaculus)
    assert metaculus.attempts == tries
    assert "forecast" in tally.problems[0] and str(code) in tally.problems[0]
    assert "37" not in tally.problems[0]
    assert ledger.last_result(1) == status


def test_unreadable_questions_are_reported_once_a_day(tmp_path):
    metaculus = FakeMetaculus({})
    metaculus.unreadable = [77]
    first, _ = run(tmp_path, FakeApi([yes(50)]), metaculus)
    second, _ = run(tmp_path, FakeApi([yes(50)]), metaculus)
    assert "77" in first.problems[0] and not second.problems


def test_the_client_remembers_unreadable_posts():
    client = cb.BotMetaculusClient(token="x")
    with pytest.raises(Exception):
        client._post_json_to_questions_while_handling_groups({"id": 5}, "unpack_subquestions")
    assert client.unreadable == [5]


def test_posted_questions_are_not_paid_for_twice(tmp_path):
    api = FakeApi([yes(50)])
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]})
    run(tmp_path, api, metaculus)
    run(tmp_path, api, metaculus)  # Metaculus still says it is unanswered
    assert len(api.requests) == 6


def test_repeated_outages_cannot_spend_without_limit(tmp_path):
    ledger = Ledger(tmp_path / "spend.csv", 1)
    ledger.add(1, cb.SPRING_2027, "full", "outage", cb.MAX_USD_WITHOUT_A_POST)
    api = FakeApi([yes(50)])
    run(tmp_path, api, FakeMetaculus({cb.SPRING_2027: [make(BinaryQuestion)]}))
    assert api.requests == []


def test_wrong_units_are_asked_about_once_more(tmp_path):
    api = FakeApi([spread(20_000_000, 5)] + [spread(20, 5)] * 9)
    metaculus = FakeMetaculus({cb.SPRING_2027: [make(NumericQuestion, **BOUNDS)]})
    tally, _ = run(tmp_path, api, metaculus)
    assert not tally.problems and len(api.requests) == 7


def test_test_mode_tries_each_type_once(tmp_path):
    area = [make(BinaryQuestion, 1), make(BinaryQuestion, 2), make(NumericQuestion, 3, **BOUNDS)]
    picked = cb.one_of_each_type(area)
    assert sorted(q.id_of_question for q in picked) == [1, 3]


def test_a_backup_models_cost_is_added():
    attempt = dict(
        input_tokens=1000, output_tokens=1000,
        cache_creation_input_tokens=0, cache_read_input_tokens=0,
    )
    usage = SimpleNamespace(
        **attempt, server_tool_use=None,
        iterations=[
            SimpleNamespace(**attempt, model=cb.MODEL),
            SimpleNamespace(**attempt, model="claude-opus-4-8"),
        ],
    )
    assert cost_of(usage, cb.MODEL) == pytest.approx(0.024 + 0.030)
