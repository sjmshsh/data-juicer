"""Bounded, whole-token answer verification. No extraction from generated prose."""

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Optional

POLICY_VERSION = "rollout_audit.v1"
SCHEMA_VERSION = "1.0.0"
DEFAULT_MAX_INPUT_LENGTH = 1024
DEFAULT_MAX_SIGNIFICANT_DIGITS = 128

_RATIONAL = re.compile(r"([+-]?)(?:([0-9]+)(?:/([0-9]+))?|([0-9]*)\.([0-9]+))")


@dataclass(frozen=True)
class AnswerVerifierConfig:
    answer_mode: Literal["rational", "choice"] = "rational"
    choices: tuple[str, ...] = ()
    choice_case_sensitive: bool = True
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH
    max_significant_digits: int = DEFAULT_MAX_SIGNIFICANT_DIGITS

    def __post_init__(self):
        if self.answer_mode not in ("rational", "choice"):
            raise ValueError("answer_mode must be rational or choice")
        if type(self.max_input_length) is not int or not 1 <= self.max_input_length <= 65536:
            raise ValueError("max_input_length must be an integer in [1, 65536]")
        if type(self.max_significant_digits) is not int or self.max_significant_digits < 1:
            raise ValueError("max_significant_digits must be a positive integer")
        if type(self.choice_case_sensitive) is not bool:
            raise ValueError("choice_case_sensitive must be a boolean")
        if not isinstance(self.choices, (tuple, list)) or (self.answer_mode == "choice" and not self.choices):
            raise ValueError("choice mode requires a nonempty sequence of choices")
        object.__setattr__(self, "choices", tuple(self.choices))
        for token in self.choices:
            if (
                type(token) is not str
                or not token
                or len(token) > self.max_input_length
                or not token.isascii()
                or any(c.isspace() for c in token)
            ):
                raise ValueError("choices must be bounded, nonempty ASCII tokens without whitespace")
        if len({self.choice_key(t) for t in self.choices}) != len(self.choices):
            raise ValueError("choices must be unique under the configured case policy")

    def choice_key(self, token: str) -> str:
        return token if self.choice_case_sensitive else token.lower()


@dataclass(frozen=True)
class AnswerParseResult:
    ok: bool
    canonical: Optional[str] = None
    error: Optional[str] = None


class ExactAnswerVerifier:
    def __init__(self, config: AnswerVerifierConfig = AnswerVerifierConfig()):
        self.config = config
        self._choices = {config.choice_key(t): t for t in config.choices}

    def parse(self, raw: object) -> AnswerParseResult:
        if type(raw) is not str or len(raw) > self.config.max_input_length or not raw.isascii():
            return AnswerParseResult(False, error="invalid_input")
        token = raw.strip(" \t\r\n")
        if self.config.answer_mode == "choice":
            canonical = self._choices.get(self.config.choice_key(token))
            if canonical is None:
                return AnswerParseResult(False, error="unknown_choice")
            return AnswerParseResult(True, canonical)

        match = _RATIONAL.fullmatch(token)
        if not match:
            return AnswerParseResult(False, error="syntax")
        sign, integer, denominator, whole, digits = match.groups()
        limit = self.config.max_significant_digits
        if digits is not None:
            digits = digits.rstrip("0")
            numerator = (whole.lstrip("0") + digits).lstrip("0")
            if len(digits) > limit or len(numerator) > limit:
                return AnswerParseResult(False, error="digit_limit")
        else:
            numerator = integer.lstrip("0")
            denominator = (denominator or "1").lstrip("0")
            if not denominator:
                return AnswerParseResult(False, error="zero_denominator")
            if len(numerator) > limit or len(denominator) > limit:
                return AnswerParseResult(False, error="digit_limit")
        try:
            q = 10 ** len(digits) if digits is not None else int(denominator)
            p = int(numerator or "0")
            value = Fraction(-p if sign == "-" else p, q)
            return AnswerParseResult(True, f"{value.numerator}/{value.denominator}")
        except ValueError:
            # A custom digit budget may exceed Python's own integer conversion guard.
            return AnswerParseResult(False, error="digit_limit")
