"""Practice mode: forecasts open questions, posts nothing, and scores them once settled.

Uses the same bot as the live runs, at the main season's setting. Forecasting open
questions means the answer can't be found online, which it can for past questions.

    python practice.py           forecast the open questions not yet practiced on
    python practice.py --score   do that, then score the ones that have settled

The repository is public, so forecasts are saved encrypted (ledger/practice.enc) until
their question settles. After that they move to ledger/practice_results.csv.
"""

import argparse
import asyncio
import base64
import csv
import hashlib
import json
import logging
import math
import os
import sys
from bisect import bisect_left
from datetime import datetime
from pathlib import Path
from statistics import mean

import anthropic
from cryptography.fernet import Fernet, InvalidToken

import claude_bot as cb
from bot_helpers import check_environment
from budget import Ledger
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion
from forecasting_tools.data_models.questions import QuestionState

PRACTICE = "practice"  # the name practice spending has in the ledger
PRACTICE_LIMIT = 20.0  # US dollars a month, inside the bot's overall limit
TOURNAMENT = cb.MINIBENCH
TIER = cb.FULL

SAVED_PATH = Path("ledger/practice.enc")
RESULTS_PATH = Path("ledger/practice_results.csv")
RESULT_FIELDS = ["question_id", "title", "url", "type", "forecast", "outcome", "score"]


class ReadOnlyClient:
    """Lets the bot read Metaculus, and refuses anything else."""

    def __init__(self, client) -> None:
        self._client = client

    def __getattr__(self, name):
        if not name.startswith("get_"):
            raise PermissionError(f"practice mode may not use {name}")
        return getattr(self._client, name)


class SavedForecasts:
    """One encrypted forecast a line. The key comes from the Metaculus token."""

    def __init__(self, path: Path, token: str) -> None:
        self.path = path
        digest = hashlib.sha256(f"practice forecasts:{token}".encode()).digest()
        self._box = Fernet(base64.urlsafe_b64encode(digest))

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text().split()
        return [json.loads(self._box.decrypt(line.encode())) for line in lines]

    def add(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            file.write(self._box.encrypt(json.dumps(record).encode()).decode() + "\n")


# ---- Forecasting ----


def as_record(question, prediction) -> dict:
    record = {
        "question_id": question.id_of_question,
        "post_id": question.id_of_post,
        "title": question.question_text,
        "url": question.page_url,
    }
    if isinstance(question, BinaryQuestion):
        return record | {"type": "binary", "chance": prediction}
    if isinstance(question, MultipleChoiceQuestion):
        chances = {o.option_name: o.probability for o in prediction.predicted_options}
        return record | {"type": "multiple_choice", "chances": chances}
    curve = prediction.get_cdf()
    return record | {
        "type": "range",
        "values": [point.value for point in curve],
        "heights": [point.percentile for point in curve],
        "open_low": question.open_lower_bound,
        "open_high": question.open_upper_bound,
    }


def money_left(ledger: Ledger) -> bool:
    return (
        ledger.spent_this_cycle(tournament=PRACTICE) < PRACTICE_LIMIT
        and ledger.spent_this_cycle() < cb.MONTHLY_LIMIT
    )


def ledger_id(question) -> str:
    # Kept apart from the live bot's rows, so practice never changes what it answers.
    return f"{PRACTICE}-{question.id_of_question}"


async def practice_on(question, *, claude, client, ledger, saved, tally) -> None:
    if not money_left(ledger):
        tally.skipped += 1
        return
    job = cb.Job(TIER)
    cb.current_job.set(job)
    status = "practiced"
    try:
        bot = cb.ClaudeBot(claude=claude, tier=TIER, metaculus_client=client)
        report = await bot.forecast_question(question)
        saved.add(as_record(question, report.prediction))
        tally.posted.append(question.page_url)  # here it means "saved"
    except Exception as error:
        status = "outage" if job.claude_was_down else "failed"
        problem = cb.safe_error(cb.root_cause(error))
        tally.problems.append(f"{question.page_url} {problem}")
    ledger.add(ledger_id(question), PRACTICE, TIER.name, status, job.usd)


def needs_practice(question, ledger: Ledger) -> bool:
    # The live bot's own forecasts get scored by Metaculus, so don't pay for them twice.
    return (
        not question.already_forecasted
        and ledger.last_result(question.id_of_question) != "posted"
        and ledger.last_result(ledger_id(question)) != "practiced"
        and not cb.given_up(ledger, ledger_id(question))
    )


async def practice_on_all(questions, **context) -> None:
    limit = asyncio.Semaphore(cb.MAX_QUESTIONS_AT_ONCE)

    async def one(question):
        async with limit:
            await practice_on(question, **context)

    await asyncio.gather(*(one(question) for question in questions))


def run(*, claude, client, ledger, saved) -> cb.Tally:
    tally = cb.Tally()
    saved.all()  # stops here if the file can't be read, before spending anything
    client = ReadOnlyClient(client)
    try:
        found = client.get_all_open_questions_from_tournament(TOURNAMENT)
    except Exception as error:
        tally.problems.append(f"could not list questions: {cb.safe_error(error)}")
        return tally
    questions = [q for q in found if needs_practice(q, ledger)]
    asyncio.run(
        practice_on_all(
            questions, claude=claude, client=client, ledger=ledger, saved=saved, tally=tally
        )
    )
    return tally


# ---- Scoring ----


def log_score(record: dict, outcome) -> tuple[float, str]:
    """Metaculus's baseline score, and the forecast in words.

    0 is what knowing nothing would score, and 100 is the best a yes/no or
    multiple-choice forecast can do.
    """
    if record["type"] == "binary":
        chance = record["chance"] if outcome else 1 - record["chance"]
        return 100 * (math.log2(chance) + 1), f"{record['chance']:.0%}"
    if record["type"] == "multiple_choice":
        chance = max(record["chances"][outcome], 0.001)  # the least Metaculus accepts
        score = 100 * (math.log(chance) / math.log(len(record["chances"])) + 1)
        return score, f"{chance:.0%} on the outcome"

    values, heights = record["values"], record["heights"]
    if outcome == "below_lower_bound":
        outcome = -math.inf
    elif outcome == "above_upper_bound":
        outcome = math.inf
    open_edges = record["open_low"] + record["open_high"]
    if outcome < values[0]:
        chance, know_nothing, height = heights[0], 0.05, heights[0] / 2
    elif outcome > values[-1]:
        chance, know_nothing, height = 1 - heights[-1], 0.05, (1 + heights[-1]) / 2
    else:
        i = max(bisect_left(values, outcome), 1)
        chance = heights[i] - heights[i - 1]
        know_nothing = (1 - 0.05 * open_edges) / (len(values) - 1)
        height = (heights[i] + heights[i - 1]) / 2
    score = 50 * math.log(chance / know_nothing)
    # The point on the bot's own curve where the outcome landed.
    return score, f"landed at {height:.0%} of the curve"


def outcome_of(record: dict, client):
    """The settled answer in Metaculus's words and as a value to score.

    The words are empty while there is no answer. The value is None if it won't count.
    """
    found = client.get_question_by_post_id(
        record["post_id"], group_question_mode="unpack_subquestions"
    )
    group = found if isinstance(found, list) else [found]
    question = next(q for q in group if q.id_of_question == record["question_id"])
    text = question.resolution_string or ""
    if not text and question.state == QuestionState.RESOLVED:
        raise cb.UnusableReply("it has settled, but Metaculus did not show the answer")
    if text in ("", "annulled", "ambiguous"):
        return text, None
    if record["type"] == "binary":
        return text, {"yes": True, "no": False}[text]
    if record["type"] == "multiple_choice" or text.endswith("_bound"):
        return text, text
    answer = question.typed_resolution
    return text, answer.timestamp() if isinstance(answer, datetime) else float(answer)


def read_results(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def score_settled(client, saved: SavedForecasts, results: Path, tally: cb.Tally) -> None:
    client = ReadOnlyClient(client)
    done = {row["question_id"] for row in read_results(results)}
    for record in saved.all():
        if str(record["question_id"]) in done:
            continue
        try:
            words, outcome = outcome_of(record, client)
            if not words:
                continue
            score = forecast = ""
            if outcome is not None:
                points, forecast = log_score(record, outcome)
                score = f"{points:.1f}"
        except Exception as error:
            tally.problems.append(f"could not score {record['url']}: {cb.safe_error(error)}")
            continue
        is_new = not results.exists()
        with results.open("a", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            if is_new:
                writer.writerow(RESULT_FIELDS)
            writer.writerow([
                record["question_id"], record["title"], record["url"], record["type"],
                forecast, words, score,
            ])


def summary(rows: list[dict[str, str]], waiting: int) -> list[str]:
    scored = [row for row in rows if row["score"]]
    lines = [f"Settled and scored: {len(scored)}. Still waiting: {waiting}."]
    for kind in ("binary", "multiple_choice", "range"):
        scores = [float(row["score"]) for row in scored if row["type"] == kind]
        if scores:
            lines.append(f"  {kind}: {len(scores)} questions, average score {mean(scores):.0f}")

    binary = [row for row in scored if row["type"] == "binary"]
    for low, high in ((0, 10), (10, 40), (40, 60), (60, 90), (90, 101)):
        said = [
            (float(row["forecast"].rstrip("%")), row["outcome"] == "yes")
            for row in binary
            if low <= float(row["forecast"].rstrip("%")) < high
        ]
        if said:
            lines.append(
                f"  said {low}-{min(high, 100)}%: {len(said)} questions, average "
                f"{mean(p for p, _ in said):.0f}%, happened {sum(yes for _, yes in said)}"
            )

    heights = [
        float(row["forecast"].split()[2].rstrip("%"))
        for row in scored
        if row["type"] == "range"
    ]
    if heights:
        inside = sum(10 <= height <= 90 for height in heights)
        lines.append(
            f"  number and date answers inside the middle 80% of the curve: "
            f"{inside} of {len(heights)} (good is about 8 in 10)"
        )
    return lines


# ---- Command line ----


def main() -> None:
    parser = argparse.ArgumentParser(description="Practice without posting")
    parser.add_argument("--score", action="store_true", help="also score settled questions")
    args = parser.parse_args()

    # Logs on a public repository can be read by anyone, and the libraries log forecasts.
    logging.disable(logging.CRITICAL)
    for name in ("METACULUS_TOKEN", "ANTHROPIC_API_KEY"):
        os.environ[name] = os.getenv(name, "").strip()
    check_environment(strict=True)
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is missing.")

    client = cb.BotMetaculusClient()
    ledger = Ledger(cb.LEDGER_PATH, cb.read_reset_day(os.getenv("CREDIT_RESET_DAY")))
    saved = SavedForecasts(SAVED_PATH, os.environ["METACULUS_TOKEN"])
    before = ledger.spent_this_cycle()
    try:
        tally = run(
            claude=anthropic.AsyncAnthropic(max_retries=4, timeout=300),
            client=client,
            ledger=ledger,
            saved=saved,
        )
    except InvalidToken:
        sys.exit(
            "Can't read ledger/practice.enc. It was saved with a different Metaculus "
            "token. Delete that file to start over."
        )
    print(f"Practiced on {len(tally.posted)} questions. Nothing was posted.")
    print(f"Skipped to save credits: {tally.skipped}.")
    print(
        f"This run cost ${ledger.spent_this_cycle() - before:.2f}. Practice this month: "
        f"${ledger.spent_this_cycle(tournament=PRACTICE):.2f} of ${PRACTICE_LIMIT:.0f}."
    )
    if args.score:
        score_settled(client, saved, RESULTS_PATH, tally)
        rows = read_results(RESULTS_PATH)
        print("\n".join(summary(rows, waiting=len(saved.all()) - len(rows))))
    for problem in tally.problems:
        print(f"::error::{problem}")
    if tally.problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
