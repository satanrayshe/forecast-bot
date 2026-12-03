# forecast-bot

An autonomous forecasting bot for the [Metaculus AI benchmark](https://www.metaculus.com/futureeval/):
the two-week **MiniBench** rounds and the seasonal **FutureEval** tournament.

It runs entirely on GitHub Actions and, by default, uses only free services:
Google AI Studio's free Gemini tier for reasoning, and free news and market
feeds for research. No human is involved in any forecast: the scheduled
workflow finds new questions, researches them, forecasts, and posts the
forecast and its reasoning to Metaculus through the API.

## How it works

Every 20 minutes the *Forecast on tournaments* workflow runs `main.py`:

1. **Find work.** It lists open questions in the current MiniBench round first,
   then the seasonal FutureEval tournament, and drops every question this bot
   account has already forecast. Benchmark questions are typically open for
   only about three hours, which is why the workflow runs every 20 minutes. Questions closing soonest go first. A run
   handles at most 12 questions (`MAX_QUESTIONS_PER_RUN`) and stops after 45
   minutes; anything left is picked up by the next run.

2. **Research** (no model calls, no cost):
   - a Google News search built from the question's key words, giving the
     latest dated headlines;
   - AskNews articles, if AskNews keys are configured (optional);
   - related Manifold Markets prices, clearly labelled as possibly being a
     different question, so they count as weak evidence only.

3. **Forecast with a small ensemble.** Three forecasters read the same
   question, resolution criteria, fine print and research. Each one uses a
   *different* Gemini model and a *different* angle:
   - **outside view**: start from reference classes and base rates, then adjust;
   - **inside view**: start from the latest news, key actors and scheduled events;
   - **red team**: write down the obvious answer, then hunt for reasons it is
     wrong (resolution technicalities, timing, data quirks).

   All prompts stress the status quo, honest uncertainty and wide ranges for
   numeric questions. Different models and angles make different mistakes,
   which makes the combined forecast more robust.

4. **Read the answers.** Final answers are parsed locally with regular
   expressions (probability, option percentages, or six percentiles). Only when
   that fails does a small model restate the answer in the strict format.

5. **Combine and post.** Binary forecasts use the median of the members
   (clipped to 2%-98%). Multiple-choice and numeric/date forecasts are combined
   by the `forecasting-tools` package. The forecast is posted together with a
   comment containing each member's reasoning, its model and its angle.

Conditional questions follow the official template's method (parent and child
first, then the two conditional branches).

## Staying inside the free tier

Free Gemini models have small per-minute and per-day limits and are sometimes
overloaded. The bot is built for that (`llm_pool.py`):

- calls to the same model are spaced out (8 s by default);
- overloaded (HTTP 503) and per-minute (HTTP 429) errors are retried with
  exponential backoff, honouring the "retry in N s" hint from the API;
- a model whose daily quota is used up, or which is not offered on the free
  tier, is set aside for the rest of the run and the next model in the list is
  used instead;
- when every model is spent the run stops cleanly; unforecast questions stay
  unforecast and are retried on later runs (daily quotas reset at midnight
  Pacific time).

A question costs about three model calls, plus one occasionally for parsing.

Default models (`config.py`), all on the Gemini free tier:

| Role | Models |
|---|---|
| Forecasters (one each) | `gemini/gemini-4-hydrogen`, `gemini/gemini-3-flash-preview`, `gemini/gemini-3.5-flash-lite` |
| Fallbacks, in order | `gemini/gemini-3.8-flash`, `gemini/gemini-3.1-flash-lite`, `gemini/gemini-3.7-flash`, `gemini/gemini-3.6-flash`, `gemini/gemini-3.5-flash`, `gemini/gemma-4-31b-it` |
| Answer re-formatting | `gemini/gemini-3.1-flash-lite`, `gemini/gemini-3.5-flash-lite` |

The newest Flash models (3.5 to 3.8) are listed for free keys but were mostly
answering "high demand" when this was set up, so they are fallbacks rather
than ensemble members. Pro-class models, Google Search grounding and the 2.5
models are not available on a new free key.

## Setup

Repository secrets (Settings -> Secrets and variables -> Actions):

| Secret | Needed | Purpose |
|---|---|---|
| `METACULUS_TOKEN` | yes | the bot account's API token |
| `GEMINI_API_KEY` | yes (default provider) | Google AI Studio key |
| `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET` | no | extra news research; skipped if absent |
| `OPENROUTER_API_KEY` | no | only when switching to OpenRouter |

Workflows:

- **Test Bot** (manual): runs the unit tests, then forecasts one question of
  each type in the [bot-testing-area](https://www.metaculus.com/tournament/bot-testing-area/)
  tournament. It fails unless every selected question gets a forecast.
- **Forecast on tournaments** (every 20 minutes, also manual): the real run.
- **Unit tests** (on push).

### Switching to OpenRouter

If credits become available, set the repository *variable* `LLM_PROVIDER` to
`openrouter` and add the `OPENROUTER_API_KEY` secret. The OpenRouter preset in
`config.py` uses three model families plus a web-search research model. Any
list can be overridden without code changes through repository variables such
as `FORECASTER_MODELS`, `FALLBACK_MODELS`, `PARSER_MODELS` and `RESEARCH_MODEL`
(comma-separated litellm model names).

### Tournaments

By default the bot forecasts on `minibench` (always the current round), the
current FutureEval season from `forecasting-tools`, and the likely slugs of the
January 2027 season, which are skipped until they exist. To pin the list, set
the repository variable `TOURNAMENTS`, for example
`minibench,spring-futureeval-2027`.

### Local runs

```bash
uv sync
cp .env.template .env   # fill in the keys
uv run python main.py --mode test_questions --dry-run
uv run pytest -q tests
```

## Files

- `main.py`: the bot (question selection, prompts, ensemble, posting)
- `config.py`: providers, models, tournaments and limits
- `llm_pool.py`: pacing, retries, backoff and model fallback
- `research.py`: Google News, AskNews and Manifold research
- `parsing.py`: local answer parsers
- `bot_helpers.py`: environment checks and run summaries

## Credits

Built on the official [Metaculus bot template](https://github.com/Metaculus/metac-bot-template)
and the [forecasting-tools](https://github.com/Metaculus/forecasting-tools)
package (MIT). The ensemble of perspectives and the use of prediction-market
prices as evidence follow ideas published by earlier open-source tournament
bots. See [NOTICE](NOTICE).
