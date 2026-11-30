"""The judge of an explanation of a wrongly answered practice question, and the call to the judge model that every
judge of this package makes.

The judge model gets what the app's model got - the question, the correct options, the learner's choice and the
passages - plus the explanation, and answers every check of the rubric with its reasoning first and a yes or no.
Its calls go through the LLM proxy, so they are logged, recorded and replayed like the app's own calls.
"""

from typing import Any, cast

from langchain_anthropic import ChatAnthropic
from openevals.llm import create_llm_as_judge
from openevals.types import ChatCompletionMessage
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from evalharness.judge.rubric import Rubric
from evalharness.transport import REQUEST_ID_HEADER

_PROVIDER = "anthropic"
# The judge runs with a placeholder: the proxy holds the real key.
_PLACEHOLDER_KEY = "key-held-by-the-proxy"
# Room for the model's thinking and three short reasonings; a reply cut off at the limit cannot be read.
_MAX_TOKENS = 8192
# Longest wait for one reply of the judge model, in seconds; a call that hangs must end as "not judged".
_TIMEOUT_S = 120.0


class JudgeCase(BaseModel):
    """One explanation with everything it has to be checked against."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    stem: str
    # The text of every option by its id, in the order the learner saw them.
    options: dict[str, str]
    keys: tuple[str, ...]
    selected: tuple[str, ...]
    # The texts of the passages the app's model was shown, in the order shown.
    passages: tuple[str, ...]
    explanation: str


class Verdict(BaseModel):
    """The judge's answer to one check."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    reasoning: str
    verdict: bool


class JudgeFailed(Exception):
    """The judge gave no usable answer for a case; the case is then not judged, which is never a verdict.

    The request id finds the calls in the proxy's ledger, which names a provider's refusal by its code.
    """

    def __init__(self, request_id: str, cause: str) -> None:
        """Keep the request id of the failed call and a short name of what went wrong."""
        super().__init__(f"the judge gave no usable answer for {request_id}: {cause}")
        self.request_id = request_id
        self.cause = cause


def _block(name: str, text: str) -> str:
    """Wrap ``text`` in a named block, so the judge can tell the parts of a case apart."""
    return f"<{name}>\n{text}\n</{name}>"


def judge_messages(rubric: Rubric, case: JudgeCase) -> list[ChatCompletionMessage]:
    """Return the two messages of a judge call: the rubric as instructions, then the case as blocks of material.

    The correct options and the learner's choice are separate blocks, each listing ids only; the option texts
    stand once, in the question block.
    """
    checks = "\n\n".join(
        f"Check {dimension.id}: {dimension.question}\nYes: {dimension.yes}\nNo: {dimension.no}"
        for dimension in rubric.dimensions
    )
    options = "\n".join(f"{option_id}) {text}" for option_id, text in case.options.items())
    passages = "\n\n".join(f"[{number}] {text}" for number, text in enumerate(case.passages, start=1))
    material = "\n\n".join(
        [
            _block("question", f"{case.stem}\n{options}"),
            _block("correct_options", ", ".join(case.keys)),
            _block("learner_chose", ", ".join(case.selected)),
            _block("passages", passages),
            _block("explanation", case.explanation),
        ]
    )
    return [
        {"role": "system", "content": f"{rubric.instructions.strip()}\n\n{checks}"},
        {"role": "user", "content": material},
    ]


def reply_schema(rubric: Rubric) -> dict[str, Any]:
    """Return the JSON schema of a judge reply: for every check its reasoning, then its verdict, all required.

    The reasoning stands before the verdict, so the model writes down what it found before it decides.
    """
    check = {
        "type": "object",
        "properties": {"reasoning": {"type": "string"}, "verdict": {"type": "boolean"}},
        "required": ["reasoning", "verdict"],
        "additionalProperties": False,
    }
    ids = [dimension.id for dimension in rubric.dimensions]
    return {
        "title": rubric.version,
        "description": "The answer to every check of the rubric.",
        "type": "object",
        "properties": dict.fromkeys(ids, check),
        "required": ids,
        "additionalProperties": False,
    }


def judge_explanation(
    rubric: Rubric, case: JudgeCase, *, model: str, proxy_url: str, request_id: str
) -> dict[str, Verdict]:
    """Ask the judge model for its verdict on every check of ``rubric`` for ``case``, by the id of the check.

    See ``ask_judge`` for the model, the request id and what a failure raises.
    """
    return ask_judge(rubric, judge_messages(rubric, case), model=model, proxy_url=proxy_url, request_id=request_id)


def ask_judge(
    rubric: Rubric, messages: list[ChatCompletionMessage], *, model: str, proxy_url: str, request_id: str
) -> dict[str, Verdict]:
    """Send ``messages`` to the judge model and return its verdict on every check of ``rubric``, by the id of the
    check.

    ``model`` is "provider/model"; ``request_id`` goes to the proxy with the call, where its marks choose a
    repetition or a provider failure. Any failure of the call and any reply that does not answer every check
    raises ``JudgeFailed``: a missing answer must never be read as a "no".
    """
    provider, _, name = model.partition("/")
    if provider != _PROVIDER:
        raise ValueError(f"the judge speaks to {_PROVIDER} only, got the model {model!r}")
    judge = ChatAnthropic(
        model_name=name,
        base_url=proxy_url,
        api_key=SecretStr(_PLACEHOLDER_KEY),
        max_tokens_to_sample=_MAX_TOKENS,
        timeout=_TIMEOUT_S,
        stop=None,
        default_headers={REQUEST_ID_HEADER: request_id},
    )
    evaluator = create_llm_as_judge(
        prompt=lambda **_: messages,
        judge=judge,
        output_schema=reply_schema(rubric),
        # The default, a forced tool call, is refused by the provider's newer models.
        structured_output_kwargs={"method": "json_schema"},
    )
    try:
        # The text is in the messages already; the argument only has to be there.
        reply = cast(dict[str, object], evaluator(outputs=str(messages[-1]["content"])))
        return {dimension.id: Verdict.model_validate(reply[dimension.id]) for dimension in rubric.dimensions}
    except (ValidationError, KeyError, TypeError) as error:
        raise JudgeFailed(request_id, "unreadable_reply") from error
    except Exception as error:  # noqa: BLE001 - whatever the client raises, the case is not judged
        raise JudgeFailed(request_id, type(error).__name__) from error
