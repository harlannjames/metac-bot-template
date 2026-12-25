# About this bot

Entered in the Spring 2027 FutureEval Bot Tournament and MiniBench. Built on the
[Metaculus template](https://github.com/Metaculus/metac-bot-template) (MIT license).
The code was written with Claude.

**How it works**

1. Every 20 minutes GitHub looks for open questions the bot has not answered.
2. Claude Opus 5.6 searches the web, opens the source that will settle the question, and writes a brief.
3. Claude forecasts five times from that brief, each time from scratch. MiniBench questions get three forecasts and fewer searches.
4. Yes/no forecasts are averaged and kept between 2% and 98%. Number and date forecasts become curves, and the median curve is used. Multiple choice uses the template's own method.
5. The forecast is posted with a private comment holding the brief and the reasoning.

No person sees or changes a forecast before it is posted.

**Spending rules**, set at the top of `claude_bot.py`, for $100 of credits a month: everything
stops at $97. MiniBench gets at most $20 of that. The main season uses the cheaper setting while
spending runs well ahead of the calendar, and from $85. `ledger/spend.csv` holds the costs and
outcomes, never a forecast.

**Practice mode** (`practice.py`) runs the same bot on open MiniBench questions and posts nothing.
Forecasts are saved encrypted until their question settles, then scored in
`ledger/practice_results.csv`. It has its own $20 monthly limit inside the $97. It only runs while
the repository variable `PRACTICE` is `on`.

**Files:** `claude_bot.py` is the bot, `number_curve.py` draws number forecasts, `budget.py` tracks spending, `tests/` runs offline and free
(`uv run pytest tests`). `main.py` is the unchanged Metaculus template, which the bot builds on.
