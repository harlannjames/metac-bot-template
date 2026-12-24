"""Tracks what each question cost, so the bot stays inside the monthly API credits.

The ledger is a CSV that the GitHub workflow commits back to the repository. It
holds costs and outcomes only. Forecasts never go in it, because the repository is
public and questions may still be open.
"""

import calendar
import csv
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["time_utc", "question_id", "tournament", "effort_tier", "status", "usd"]

# US dollars per million tokens, from Anthropic's price list in December 2026.
PRICES = {
    "claude-opus-5-6": {"in": 4.0, "out": 20.0, "cache_write": 5.0, "cache_read": 0.2},
}
# Used when a backup model answers, so that costs are over-counted, not missed.
UNKNOWN_MODEL_PRICE = {"in": 5.0, "out": 25.0, "cache_write": 6.25, "cache_read": 0.5}
USD_PER_WEB_SEARCH = 0.01
# A reply that is cut off never says how long it was.
GUESSED_TOKENS_WHEN_CUT_OFF = 5_000


def _tokens_usd(usage, model: str | None) -> float:
    price = PRICES.get(model or "", UNKNOWN_MODEL_PRICE)
    return (
        (usage.input_tokens or 0) * price["in"]
        + (usage.output_tokens or 0) * price["out"]
        + (usage.cache_creation_input_tokens or 0) * price["cache_write"]
        + (usage.cache_read_input_tokens or 0) * price["cache_read"]
    ) / 1_000_000


def cost_of(usage, model: str, *, cut_off: bool = False) -> float:
    # When a refused request moves to a backup model, both attempts can be billed.
    # The totals cover the last one only, so add up the attempts where listed.
    attempts = getattr(usage, "iterations", None) or []
    usd = max(
        _tokens_usd(usage, model),
        sum(_tokens_usd(a, getattr(a, "model", None) or model) for a in attempts),
    )
    if cut_off:
        usd += GUESSED_TOKENS_WHEN_CUT_OFF * PRICES[model]["out"] / 1_000_000
    searches = usage.server_tool_use.web_search_requests if usage.server_tool_use else 0
    return usd + (searches or 0) * USD_PER_WEB_SEARCH


def _reset_moment(year: int, month: int, reset_day: int) -> datetime:
    """Renewals on the 29th to 31st fall on the last day of shorter months."""
    day = min(reset_day, calendar.monthrange(year, month)[1])
    return datetime(year, month, day, tzinfo=timezone.utc)


def cycle_bounds(now: datetime, reset_day: int) -> tuple[datetime, datetime]:
    """Start and end of the current credit month."""
    this = _reset_moment(now.year, now.month, reset_day)
    if now >= this:
        year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
        return this, _reset_moment(year, month, reset_day)
    year, month = (now.year - 1, 12) if now.month == 1 else (now.year, now.month - 1)
    return _reset_moment(year, month, reset_day), this


def cycle_start(now: datetime, reset_day: int) -> datetime:
    return cycle_bounds(now, reset_day)[0]


class Ledger:
    def __init__(self, path: Path, reset_day: int) -> None:
        self.path = path
        self.reset_day = reset_day

    def _rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with self.path.open(newline="") as file:
            return list(csv.DictReader(file))

    def _rows_about(self, question_id) -> list[dict[str, str]]:
        return [row for row in self._rows() if row["question_id"] == str(question_id)]

    def spent_this_cycle(self, now: datetime | None = None, tournament=None) -> float:
        start = cycle_start(now or datetime.now(timezone.utc), self.reset_day)
        return sum(
            float(row["usd"])
            for row in self._rows()
            if datetime.fromisoformat(row["time_utc"]) >= start
            and tournament in (None, row["tournament"])
        )

    def share_of_cycle_gone(self, now: datetime | None = None) -> float:
        now = now or datetime.now(timezone.utc)
        start, end = cycle_bounds(now, self.reset_day)
        return (now - start) / (end - start)

    def failures(self, question_id) -> int:
        return sum(row["status"] == "failed" for row in self._rows_about(question_id))

    def usd_without_a_post(self, question_id) -> float:
        rows = self._rows_about(question_id)
        return sum(float(row["usd"]) for row in rows if row["status"] != "posted")

    def last_result(self, question_id) -> str | None:
        rows = self._rows_about(question_id)
        return rows[-1]["status"] if rows else None

    def first_time_today(self, status: str, question_id="") -> bool:
        """Records an event, and says whether it is new today."""
        today = datetime.now(timezone.utc).date().isoformat()
        for row in self._rows_about(question_id):
            if row["status"] == status and row["time_utc"].startswith(today):
                return False
        self.add(question_id, "", "", status, 0)
        return True

    def add(self, question_id, tournament, effort_tier, status, usd) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists()
        with self.path.open("a", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            if is_new:
                writer.writerow(FIELDS)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            writer.writerow(
                [now, question_id, tournament, effort_tier, status, f"{usd:.4f}"]
            )
