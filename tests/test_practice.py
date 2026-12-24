"""Offline tests of practice mode, with the same stand-ins as the main tests."""

import math
from datetime import datetime, timezone

import pytest
from cryptography.fernet import InvalidToken

import claude_bot as cb
import practice as pr
import test_claude_bot as t
from budget import Ledger
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import QuestionState


MIDDLE = [f"landed at {n}% of the curve" for n in (49, 50, 51)]


class FakeMetaculus(t.FakeMetaculus):
    def __init__(self, *questions):
        super().__init__({cb.MINIBENCH: list(questions)})
        self.by_post = {q.id_of_post: q for q in questions}

    def get_question_by_post_id(self, post_id, group_question_mode):
        return self.by_post[post_id]


class Setup:
    def __init__(self, tmp_path, metaculus, token="abc"):
        self.metaculus = metaculus
        self.ledger = Ledger(tmp_path / "spend.csv", 1)
        self.saved = pr.SavedForecasts(tmp_path / "practice.enc", token)
        self.results = tmp_path / "results.csv"

    def practice(self, api):
        return pr.run(
            claude=api.client(), client=self.metaculus, ledger=self.ledger, saved=self.saved
        )

    def score(self):
        tally = cb.Tally()
        pr.score_settled(self.metaculus, self.saved, self.results, tally)
        assert not tally.problems
        return pr.read_results(self.results)


def test_saves_and_never_posts(tmp_path):
    metaculus = FakeMetaculus(t.make(BinaryQuestion))
    setup = Setup(tmp_path, metaculus)
    api = t.FakeApi([t.yes(p) for p in (10, 20, 30, 40, 50)])
    tally = setup.practice(api)
    assert not tally.problems and len(tally.posted) == 1
    assert metaculus.predictions == {} and metaculus.comments == []
    assert setup.saved.all()[0]["chance"] == pytest.approx(0.30)
    # One research call and five forecasts: the main season's setting.
    assert len(api.requests) == 6
    assert setup.ledger.spent_this_cycle(tournament=pr.PRACTICE) == pytest.approx(6 * 0.024)
    setup.practice(api)
    assert len(api.requests) == 6  # not paid for twice


def test_posting_is_refused(tmp_path):
    client = pr.ReadOnlyClient(FakeMetaculus())
    for name in dir(cb.MetaculusClient):
        if name.startswith(("post_", "create_", "resolve_", "delete_")):
            with pytest.raises(PermissionError):
                getattr(client, name)


def test_saved_file_hides_forecasts(tmp_path):
    setup = Setup(tmp_path, FakeMetaculus(t.make(BinaryQuestion)))
    setup.practice(t.FakeApi([t.yes(37)]))
    raw = setup.saved.path.read_text() + setup.ledger.path.read_text()
    assert "0.37" not in raw and "37%" not in raw and "chance" not in raw
    other = Setup(tmp_path, setup.metaculus, token="another")
    api = t.FakeApi([t.yes(50)])
    with pytest.raises(InvalidToken):
        other.practice(api)
    assert not api.requests  # found out before spending


def test_stops_at_its_own_limit(tmp_path):
    setup = Setup(tmp_path, FakeMetaculus(t.make(BinaryQuestion)))
    setup.ledger.add("practice-9", pr.PRACTICE, "full", "practiced", pr.PRACTICE_LIMIT)
    api = t.FakeApi([t.yes(50)])
    assert setup.practice(api).skipped == 1
    assert not api.requests


def test_practice_does_not_change_what_the_live_bot_answers(tmp_path):
    question = t.make(BinaryQuestion)
    setup = Setup(tmp_path, FakeMetaculus(question))
    setup.practice(t.FakeApi([t.yes(50)]))
    assert cb.needs_answer(question, setup.ledger)
    setup.ledger.add(2, cb.MINIBENCH, "light", "posted", 1)
    assert not pr.needs_practice(t.make(BinaryQuestion, 2), setup.ledger)


def test_every_type_is_saved_and_scored(tmp_path):
    bounds = dict(open_lower_bound=False, open_upper_bound=True)
    questions = [
        t.make(BinaryQuestion, 1),
        t.make(MultipleChoiceQuestion, 2, options=["1", "2"]),
        t.make(NumericQuestion, 3, lower_bound=0, upper_bound=100, **bounds),
        t.make(
            DateQuestion, 4,
            lower_bound=datetime(2027, 3, 1, tzinfo=timezone.utc),
            upper_bound=datetime(2027, 4, 1, tzinfo=timezone.utc), **bounds,
        ),
        t.make(BinaryQuestion, 5),
        t.make(BinaryQuestion, 6),
    ]
    names = [k for k in t.spread(0, 1) if k != "explanation"]
    dates = {n: f"2027-03-{i + 5:02d}T00:00:00Z" for i, n in enumerate(names)}
    answers = {
        1: t.yes(80),
        2: {"explanation": "x", "options": [
            {"option": "1", "probability_percent": 25},
            {"option": "2", "probability_percent": 75},
        ]},
        3: t.spread(20, 5),
        4: {"explanation": "x"} | dates,
        5: t.yes(50),
        6: t.yes(50),
    }
    setup = Setup(tmp_path, FakeMetaculus())
    for number, question in enumerate(questions, 1):
        setup.metaculus = FakeMetaculus(question)
        assert not setup.practice(t.FakeApi([answers[number]])).problems

    setup.metaculus = FakeMetaculus(*questions)
    assert setup.score() == []  # nothing has settled
    settled = {1: "yes", 2: "2", 3: "45", 4: "2027-03-10T00:00:00Z", 5: "annulled"}
    for number, text in settled.items():
        questions[number - 1].resolution_string = text
    rows = {int(row["question_id"]): row for row in setup.score()}
    assert set(rows) == {1, 2, 3, 4, 5}  # 6 is still waiting
    assert float(rows[1]["score"]) == pytest.approx(100 * (math.log2(0.8) + 1), abs=0.1)
    assert float(rows[2]["score"]) == pytest.approx(100 * (math.log2(0.75) + 1), abs=0.1)
    assert rows[3]["forecast"] in MIDDLE
    assert rows[4]["forecast"] in MIDDLE
    assert float(rows[3]["score"]) > 0 and float(rows[4]["score"]) > 0
    assert rows[5]["score"] == ""
    assert len(setup.score()) == 5  # scored once only

    text = "\n".join(pr.summary(pr.read_results(setup.results), waiting=1))
    assert "Settled and scored: 4. Still waiting: 1." in text
    assert "said 60-90%: 1 questions, average 80%, happened 1" in text
    assert "2 of 2" in text


def test_a_hidden_answer_is_reported(tmp_path):
    question = t.make(BinaryQuestion)
    setup = Setup(tmp_path, FakeMetaculus(question))
    setup.practice(t.FakeApi([t.yes(50)]))
    question.state = QuestionState.RESOLVED
    tally = cb.Tally()
    pr.score_settled(setup.metaculus, setup.saved, setup.results, tally)
    assert "did not show the answer" in tally.problems[0]


def test_range_scores_match_metaculus():
    # Knowing nothing: 5% past the open top, the rest spread evenly.
    record = {
        "type": "range", "values": [0, 1, 2, 3, 4], "open_low": False, "open_high": True,
        "heights": [0, 0.2375, 0.475, 0.7125, 0.95],
    }
    for outcome in (0, 0.5, 2, 4, 9, "above_upper_bound"):
        assert pr.log_score(record, outcome)[0] == pytest.approx(0)
    sharp = record | {"heights": [0, 0.01, 0.02, 0.96, 0.97]}
    assert pr.log_score(sharp, 2.5)[0] == pytest.approx(50 * math.log(0.94 / 0.2375))
    assert pr.log_score(sharp, 1.5)[0] < -100
