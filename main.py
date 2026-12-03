"""
Forecast bot for the Metaculus AI benchmark (MiniBench and FutureEval).

Built on the official Metaculus bot template and the `forecasting-tools`
package. See README.md for a plain-language description of how it works.

Usage:
    python main.py                      # forecast new questions in the tournaments
    python main.py --mode test_questions  # smoke test on the bot-testing-area
    python main.py --dry-run            # do everything except posting to Metaculus
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import logging
import sys
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Literal

import dotenv

from bot_helpers import (
    check_environment,
    clean_secret_env,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
    write_github_step_summary,
)

silence_noisy_dependencies()
dotenv.load_dotenv()
clean_secret_env()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DateQuestion,
    ForecastBot,
    ForecastReport,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption  # noqa: E402

import parsing  # noqa: E402
from config import BotConfig, load_config  # noqa: E402
from llm_pool import AllModelsExhausted, LlmPool  # noqa: E402
from research import Researcher  # noqa: E402

logger = logging.getLogger(__name__)

TEST_TOURNAMENT = "bot-testing-area"

# Which ensemble member the current forecast coroutine belongs to.
_member_index: ContextVar[int | None] = ContextVar("member_index", default=None)

# Each ensemble member looks at the question from a different angle, so the
# members make different mistakes and the median is more robust.
PERSPECTIVES = [
    (
        "outside view",
        "Start from the outside view: name one or two reference classes and their base "
        "rates (how often do things like this happen in a window this long?). Only then "
        "adjust, modestly, for the specifics of this case.",
    ),
    (
        "inside view",
        "Start from the inside view: what is the current state of play according to the "
        "most recent news, which actors or scheduled events could move the outcome before "
        "the question closes, and how fast are things actually moving?",
    ),
    (
        "red team",
        "Act as a careful skeptic: first write down the answer most people would give, then "
        "look for reasons it could be wrong, including technicalities in the resolution "
        "criteria and fine print, data-source quirks and timing. Then settle on a calibrated "
        "estimate.",
    ),
]

SYSTEM_PROMPT = (
    "You are a superforecaster with an excellent calibration record. You reason "
    "carefully and concisely, respect the exact resolution criteria, and give "
    "well-calibrated probabilities rather than overconfident ones."
)


class EnsembleForecaster(ForecastBot):
    """
    One research pass per question, then an ensemble of independent forecasts
    (one per configured model, each with its own perspective). The final answer
    is the median (binary), the averaged option probabilities (multiple choice)
    or the combined distribution (numeric/date) computed by forecasting-tools.
    """

    _binary_floor = 0.02
    _binary_ceiling = 0.98

    def __init__(self, *, config: BotConfig, pool: LlmPool, **kwargs) -> None:
        self.config = config
        self.pool = pool
        self.researcher = Researcher(config, pool)
        self._member_counters: dict[int, itertools.count] = {}
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=config.ensemble_size,
            use_research_summary_to_forecast=False,
            enable_summarize_research=False,
            # One good forecast is better than none when free models are flaky.
            required_successful_predictions=0.3,
            llms={
                "default": config.forecaster_models[0],
                "summarizer": None,
                "researcher": config.research_model or "news-feeds",
                "parser": config.parser_models[0],
            },
            **kwargs,
        )

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | None]:
        return {
            "default": "configured-in-config.py",
            "summarizer": None,
            "researcher": "news-feeds",
            "parser": "configured-in-config.py",
        }

    ############################ ensemble plumbing ############################

    async def _make_prediction(
        self, question: MetaculusQuestion, research: str
    ) -> ReasonedPrediction[PredictionTypes]:
        if _member_index.get() is not None:
            # Nested call (conditional questions): keep the member's identity.
            return await super()._make_prediction(question, research)
        counter = self._member_counters.setdefault(id(question), itertools.count())
        token = _member_index.set(next(counter))
        try:
            return await super()._make_prediction(question, research)
        finally:
            _member_index.reset(token)

    def _member(self) -> int:
        return _member_index.get() or 0

    def _models_for_member(self, member: int) -> list[str]:
        forecasters = self.config.forecaster_models
        own = forecasters[member % len(forecasters)]
        others = [m for m in forecasters if m != own]
        chain = [own] + [m for m in self.config.fallback_models if m != own] + others
        return list(dict.fromkeys(chain))

    def _perspective(self, member: int) -> tuple[str, str]:
        return PERSPECTIVES[member % len(PERSPECTIVES)]

    async def _ask_ensemble_member(self, prompt: str, parse, format_hint: str):
        member = self._member()
        name, instruction = self._perspective(member)
        full_prompt = prompt.replace("{perspective}", instruction)
        result = await self.pool.complete(
            full_prompt, self._models_for_member(member), system_prompt=SYSTEM_PROMPT
        )
        parsed = parse(result.text)
        if parsed is None:
            logger.info("Local parser could not read the answer; asking the parser model")
            fix_prompt = clean_indents(
                f"""
                Below is a forecaster's write-up. Extract ONLY their final answer and restate it
                exactly in this format, with nothing else:
                {format_hint}
                If the write-up gives several drafts, use the last, final one.

                Write-up:
                """
            ) + "\n" + result.text[-6000:]
            fixed = await self.pool.complete(fix_prompt, self.config.parser_models)
            parsed = parse(fixed.text)
        if parsed is None:
            raise ValueError(f"Could not parse a final answer from {result.model}")
        model_name = result.model.split("/")[-1]
        reasoning = f"*Model: {model_name} | perspective: {name}*\n\n{result.text}"
        return parsed, reasoning

    ################################ research ################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        research = await self.researcher.research(question)
        logger.info(f"Research for {question.page_url}:\n{research[:3000]}")
        return research

    ############################ shared prompt bits ###########################

    @staticmethod
    def _timing_block(question: MetaculusQuestion) -> str:
        def fmt(value: datetime | None) -> str:
            return value.strftime("%Y-%m-%d") if value else "unknown"

        return (
            f"Today is {datetime.now(timezone.utc).strftime('%Y-%m-%d')}. "
            f"Forecasting closes {fmt(question.close_time)}; the question is scheduled to "
            f"resolve {fmt(question.scheduled_resolution_time)}."
        )

    def _question_block(self, question: MetaculusQuestion, research: str) -> str:
        return clean_indents(
            f"""
            Question:
            {question.question_text}

            Background:
            {question.background_info or "None given."}

            Resolution criteria (these have not yet been satisfied):
            {question.resolution_criteria or "None given."}

            Fine print:
            {question.fine_print or "None given."}

            Research gathered for you (headlines may be partial or off-topic):
            {research}

            {self._timing_block(question)}
            """
        )

    ################################ binary ##################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            {self._question_block(question, research)}

            Approach: {{perspective}}

            Before answering, write briefly:
            (a) The time left until the outcome is known.
            (b) The status quo outcome if nothing changed.
            (c) A short scenario that results in No.
            (d) A short scenario that results in Yes.
            (e) Your probability, checked against the base rate and the status quo.

            Good forecasters put extra weight on the status quo because the world usually
            changes slowly, and they avoid extreme probabilities unless the evidence is
            overwhelming.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last line of your answer must be: "Probability: ZZ%" (0-100).
            """
        )
        value, reasoning = await self._ask_ensemble_member(
            prompt, parsing.parse_binary, 'Probability: ZZ%'
        )
        value = max(self._binary_floor, min(self._binary_ceiling, value))
        logger.info(f"{question.page_url}: member forecast {value:.3f}")
        return ReasonedPrediction(prediction_value=value, reasoning=reasoning)

    ############################ multiple choice #############################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        options = list(question.options)
        option_lines = "\n".join(f"{o}: XX%" for o in options)
        prompt = clean_indents(
            f"""
            {self._question_block(question, research)}

            The options are: {options}

            Approach: {{perspective}}

            Before answering, write briefly:
            (a) The time left until the outcome is known.
            (b) The status quo outcome if nothing changed.
            (c) A scenario that results in an unexpected outcome.
            {self._get_conditional_disclaimer_if_necessary(question)}
            Good forecasters put extra weight on the status quo and leave some probability
            on most options to account for surprises.

            Finish with exactly one line per option, using the option text verbatim, in this
            order, with percentages summing to 100:
            {option_lines}
            """
        )
        probabilities, reasoning = await self._ask_ensemble_member(
            prompt,
            lambda text: parsing.parse_multiple_choice(text, options),
            option_lines,
        )
        prediction = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=o, probability=p)
                for o, p in zip(options, probabilities)
            ]
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ############################ numeric and date ############################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_message, lower_message = self._create_upper_and_lower_bound_messages(question)
        unit = question.unit_of_measure or "not stated (infer it from the question)"
        prompt = clean_indents(
            f"""
            {self._question_block(question, research)}

            Units for the answer: {unit}
            {lower_message}
            {upper_message}

            Approach: {{perspective}}

            Before answering, write briefly:
            (a) The time left until the outcome is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) What experts or markets expect, if known.
            (e) An unexpected scenario giving a low outcome, and one giving a high outcome.
            {self._get_conditional_disclaimer_if_necessary(question)}
            Good forecasters are humble and set wide 10%-90% ranges to allow for surprises.

            Formatting rules: give plain numbers in the requested units (no scientific
            notation, no words like "million"), strictly increasing from Percentile 10 to 90.
            Finish with exactly:
            Percentile 10: X
            Percentile 20: X
            Percentile 40: X
            Percentile 60: X
            Percentile 80: X
            Percentile 90: X
            """
        )
        hint = "\n".join(f"Percentile {p}: X" for p in parsing.PERCENTILES) + (
            f"\n(X is a plain number in units of {unit}; no scale words, no scientific notation)"
        )
        pairs, reasoning = await self._ask_ensemble_member(
            prompt, parsing.parse_numeric_percentiles, hint
        )
        percentiles = [Percentile(percentile=p, value=v) for p, v in pairs]
        prediction = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_message, lower_message = self._create_upper_and_lower_bound_messages(question)
        prompt = clean_indents(
            f"""
            {self._question_block(question, research)}

            {lower_message}
            {upper_message}

            Approach: {{perspective}}

            Before answering, write briefly:
            (a) The time left until the outcome is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) What experts or markets expect, if known.
            (e) An unexpected scenario giving an early date, and one giving a late date.
            {self._get_conditional_disclaimer_if_necessary(question)}
            Good forecasters are humble and set wide 10%-90% ranges to allow for surprises.

            Give dates as YYYY-MM-DD, in chronological order from Percentile 10 to 90.
            Finish with exactly:
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            """
        )
        hint = "\n".join(f"Percentile {p}: YYYY-MM-DD" for p in parsing.PERCENTILES)
        pairs, reasoning = await self._ask_ensemble_member(
            prompt, parsing.parse_date_percentiles, hint
        )
        percentiles = [Percentile(percentile=p, value=d.timestamp()) for p, d in pairs]
        prediction = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            upper = (
                question.nominal_upper_bound
                if question.nominal_upper_bound is not None
                else question.upper_bound
            )
            lower = (
                question.nominal_lower_bound
                if question.nominal_lower_bound is not None
                else question.lower_bound
            )
            unit = question.unit_of_measure or ""
        elif isinstance(question, DateQuestion):
            upper = question.upper_bound.date().isoformat()
            lower = question.lower_bound.date().isoformat()
            unit = ""
        else:
            raise ValueError("Bounds only exist for numeric and date questions")

        if question.open_upper_bound:
            upper_message = f"The question creator thinks the outcome is likely not higher than {upper} {unit}."
        else:
            upper_message = f"The outcome cannot be higher than {upper} {unit}."
        if question.open_lower_bound:
            lower_message = f"The question creator thinks the outcome is likely not lower than {lower} {unit}."
        else:
            lower_message = f"The outcome cannot be lower than {lower} {unit}."
        return upper_message, lower_message

    ############################## conditional ###############################
    # Same approach as the official template: forecast parent and child (or
    # re-affirm an existing forecast), then the two conditional branches, each
    # with the earlier reasoning added to the research.

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
            """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(reasoning=full_reasoning, prediction_value=full_prediction)

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            now = datetime.now(timezone.utc)
            if previous_forecast.timestamp_end is None or previous_forecast.timestamp_end > now:
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self, research: str, reasoning: ReasonedPrediction[PredictionTypes], question_type: str
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast.
            The reasoning for the {question_type} Question was:
            ```
            {reasoning.reasoning}
            ```
            Do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(self, question: MetaculusQuestion) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            This is a conditional question with a parent and a child: forecast only the CHILD
            question, given the stated resolution of the parent. Never re-forecast the parent.
            """
        )


############################# question selection ##############################


def _question_key(question: MetaculusQuestion) -> tuple:
    return (question.id_of_post, question.id_of_question, question.conditional_type)


def _close_time_sort_key(question: MetaculusQuestion) -> float:
    return question.close_time.timestamp() if question.close_time else float("inf")


def select_tournament_questions(
    client: MetaculusClient, config: BotConfig
) -> list[MetaculusQuestion]:
    selected: list[MetaculusQuestion] = []
    seen: set[tuple] = set()
    for tournament in config.tournaments:
        tournament_id: int | str = int(tournament) if tournament.isdigit() else tournament
        try:
            questions = client.get_all_open_questions_from_tournament(tournament_id)
        except Exception as error:  # noqa: BLE001
            logger.info(f"Skipping tournament {tournament!r} (not available: {str(error)[:200]})")
            continue
        fresh = [q for q in questions if not q.already_forecasted]
        fresh.sort(key=_close_time_sort_key)
        logger.info(
            f"Tournament {tournament!r}: {len(questions)} open, {len(fresh)} not yet forecast"
        )
        for question in fresh:
            key = _question_key(question)
            if key in seen:
                continue
            seen.add(key)
            selected.append(question)
    if len(selected) > config.max_questions_per_run:
        logger.info(
            f"{len(selected)} questions waiting; doing {config.max_questions_per_run} this run, "
            "the rest on the next runs"
        )
    return selected[: config.max_questions_per_run]


def select_test_questions(client: MetaculusClient, config: BotConfig) -> list[MetaculusQuestion]:
    questions = client.get_all_open_questions_from_tournament(TEST_TOURNAMENT)
    chosen: list[MetaculusQuestion] = []
    for question_type in (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion):
        match = next((q for q in questions if type(q) is question_type), None)
        if match is not None:
            chosen.append(match)
    for question in questions:  # top up with anything else if there is room
        if len(chosen) >= config.test_max_questions:
            break
        if question not in chosen:
            chosen.append(question)
    return chosen[: config.test_max_questions]


################################### runner #####################################


async def forecast_sequentially(
    bot: EnsembleForecaster, questions: list[MetaculusQuestion], config: BotConfig
) -> tuple[list[ForecastReport | BaseException], str | None]:
    """Forecast one question at a time so free-tier limits are respected."""
    results: list[ForecastReport | BaseException] = []
    stop_reason: str | None = None
    all_models = list(
        dict.fromkeys(config.forecaster_models + config.fallback_models)
    )
    deadline = time.monotonic() + config.run_time_budget_minutes * 60
    for index, question in enumerate(questions, start=1):
        if time.monotonic() > deadline:
            stop_reason = "time budget for this run used up; the rest wait for the next run"
            break
        if bot.pool.fatal_error:
            stop_reason = f"fatal LLM error: {bot.pool.fatal_error}"
            break
        if bot.pool.all_spent(all_models):
            stop_reason = "all models are out of free quota for today"
            break
        logger.info(f"[{index}/{len(questions)}] {question.page_url}")
        try:
            report = await bot._run_individual_question_with_error_propagation(question)
            results.append(report)
        except AllModelsExhausted as error:
            results.append(error)
            stop_reason = "all models are out of free quota for today"
            break
        except Exception as error:  # noqa: BLE001
            logger.error(f"Failed on {question.page_url}: {str(error)[:500]}")
            results.append(error)
    return results, stop_reason


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run the forecast bot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "test_questions"],
        default="tournament",
        help="tournament: new questions in MiniBench/FutureEval; test_questions: bot-testing-area",
    )
    parser.add_argument("--dry-run", action="store_true", help="do not post to Metaculus")
    args = parser.parse_args()
    run_mode: Literal["tournament", "test_questions"] = args.mode

    clean_secret_env()
    config = load_config()
    check_environment(config, strict=True)
    publish = not args.dry_run
    print_startup_banner(run_mode, publish, config)

    pool = LlmPool(
        min_seconds_between_calls=config.min_seconds_between_calls,
        temperature=config.temperature,
        timeout_seconds=config.llm_timeout_seconds,
        max_retries_per_call=config.max_retries_per_call,
        max_backoff_seconds=config.max_backoff_seconds,
    )
    bot = EnsembleForecaster(
        config=config,
        pool=pool,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=(run_mode == "tournament"),
        extra_metadata_in_explanation=True,
    )

    client = MetaculusClient()
    if run_mode == "tournament":
        questions = select_tournament_questions(client, config)
        url = "https://www.metaculus.com/tournament/minibench/"
    else:
        questions = select_test_questions(client, config)
        url = f"https://www.metaculus.com/tournament/{TEST_TOURNAMENT}/"
    logger.info(f"Questions to forecast this run: {len(questions)}")

    results, stop_reason = asyncio.run(forecast_sequentially(bot, questions, config))

    successes = [r for r in results if isinstance(r, ForecastReport)]
    if successes:
        bot.log_report_summary(results)  # type: ignore[arg-type]
    print_run_summary_banner(results, publish, url)
    logger.info(pool.usage_summary())
    if stop_reason:
        logger.warning(f"Stopped early: {stop_reason}")
    write_github_step_summary(run_mode, questions, results, stop_reason, pool.usage_summary())

    if pool.fatal_error:
        return 1
    if run_mode == "test_questions":
        return 0 if questions and len(successes) == len(questions) else 1
    if results and not successes and stop_reason != "all models are out of free quota for today":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
