"""LLM-as-judge scoring for generated answers.

Three separate, narrow questions instead of one "rate this answer 1-10":
narrow questions with JSON output are easier for a small local model to
answer consistently, and each maps to a failure mode we care about.

- faithfulness: share of the answer's claims that the retrieved context supports
  (catches hallucination, independent of whether retrieval was right)
- correctness: 0/1/2 agreement with the reference answer
- refusal: did the answer say the knowledge base lacks the information
"""

import json
import re
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

FAITHFULNESS_PROMPT = """You are grading whether an answer is grounded in the context.

Split the ANSWER into short, atomic factual claims. Skip statements that only
say information is missing or unknown. For every claim, decide whether the
CONTEXT directly supports it. Use only the CONTEXT, not your own knowledge.

Return JSON only:
{{"claims": [{{"claim": "...", "supported": true}}]}}

CONTEXT:
{context}

ANSWER:
{answer}
"""

CORRECTNESS_PROMPT = """You are grading an answer against a reference answer.

Score 2 if the ANSWER contains the key points of the REFERENCE and does not
contradict it, 1 if it is partially correct or misses key points, 0 if it is
wrong, contradicts the reference, or does not answer.

Return JSON only: {{"score": 0, "reason": "one sentence"}}

QUESTION: {question}

REFERENCE: {reference}

ANSWER: {answer}
"""

REFUSAL_PROMPT = """Does the ANSWER state that the knowledge base or context does
not contain enough information to answer the QUESTION? Answer true if it
declines or says it does not know, even if it adds a general remark.

Return JSON only: {{"refused": true}}

QUESTION: {question}

ANSWER: {answer}
"""


def strip_thinking(text: str) -> str:
    return _THINK.sub("", text).strip()


def parse_json(text: str) -> dict | None:
    match = _JSON_OBJECT.search(strip_thinking(text))
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


@dataclass(slots=True)
class Judgement:
    faithfulness: float | None
    claims_total: int | None
    correctness: float | None
    refused: bool | None
    parse_failures: int


class AnswerJudge:
    def __init__(self, model: BaseChatModel) -> None:
        self.model = model

    def _ask(self, prompt: str) -> dict | None:
        response = self.model.invoke(prompt)
        content = response.content if isinstance(response.content, str) else ""
        return parse_json(content)

    def judge(
        self,
        *,
        question: str,
        context: str,
        answer: str,
        reference: str,
        answerable: bool,
    ) -> Judgement:
        failures = 0

        faithfulness: float | None = None
        claims_total: int | None = None
        parsed = self._ask(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
        claims = parsed.get("claims") if parsed else None
        if isinstance(claims, list):
            claims_total = len(claims)
            if claims:
                supported = sum(
                    1 for c in claims if isinstance(c, dict) and c.get("supported")
                )
                faithfulness = supported / len(claims)
        else:
            failures += 1

        correctness: float | None = None
        if answerable:
            parsed = self._ask(
                CORRECTNESS_PROMPT.format(
                    question=question, reference=reference, answer=answer
                )
            )
            score = parsed.get("score") if parsed else None
            if isinstance(score, int | float) and 0 <= score <= 2:
                correctness = score / 2
            else:
                failures += 1

        refused: bool | None = None
        parsed = self._ask(REFUSAL_PROMPT.format(question=question, answer=answer))
        value = parsed.get("refused") if parsed else None
        if isinstance(value, bool):
            refused = value
        else:
            failures += 1

        return Judgement(
            faithfulness=faithfulness,
            claims_total=claims_total,
            correctness=correctness,
            refused=refused,
            parse_failures=failures,
        )
