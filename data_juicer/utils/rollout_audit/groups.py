"""Order-independent reduction of rollout attempts, including corrupt groups."""

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Optional

from .answers import POLICY_VERSION, SCHEMA_VERSION, ExactAnswerVerifier

MIN_GROUP_SIZE = 2
MAX_GROUP_SIZE = 256
REASON_NONE = 0
REASON_MISSING_ATTEMPT = 1 << 0
REASON_DUPLICATE_SLOT = 1 << 1
REASON_INDEX_OUT_OF_RANGE = 1 << 2
REASON_INVALID_GOLD = 1 << 3
REASON_GOLD_CONFLICT = 1 << 4
REASON_INVALID_ANSWER = 1 << 5

_REASONS = {
    REASON_MISSING_ATTEMPT: "missing_attempt",
    REASON_DUPLICATE_SLOT: "duplicate_slot",
    REASON_INDEX_OUT_OF_RANGE: "index_out_of_range",
    REASON_INVALID_GOLD: "invalid_gold",
    REASON_GOLD_CONFLICT: "gold_conflict",
    REASON_INVALID_ANSWER: "invalid_answer",
}


def decode_reason_flags(flags: int) -> list[str]:
    return [code for bit, code in _REASONS.items() if flags & bit]


def mask_byte_width(group_size: int) -> int:
    if type(group_size) is not int or not MIN_GROUP_SIZE <= group_size <= MAX_GROUP_SIZE:
        raise ValueError("group_size must be an integer in [2, 256]")
    return (group_size + 7) // 8


def encode_mask_bytes(mask: int, group_size: int) -> bytes:
    width = mask_byte_width(group_size)
    if type(mask) is not int or mask < 0 or mask.bit_length() > group_size:
        raise ValueError("mask exceeds group width")
    return mask.to_bytes(width, "little")


def decode_mask_bytes(data: bytes, group_size: int) -> int:
    if type(data) is not bytes or len(data) != mask_byte_width(group_size):
        raise ValueError("wrong mask byte width")
    mask = int.from_bytes(data, "little")
    if mask.bit_length() > group_size:
        raise ValueError("nonzero mask padding")
    return mask


def encode_mask_hex(mask: int, group_size: int) -> str:
    return encode_mask_bytes(mask, group_size).hex()


def decode_mask_hex(text: str, group_size: int) -> int:
    if type(text) is not str or len(text) != 2 * mask_byte_width(group_size) or text != text.lower():
        raise ValueError("expected fixed-width lowercase hex")
    return decode_mask_bytes(bytes.fromhex(text), group_size)


GroupKey = tuple[str, str, str, str]


@dataclass(slots=True)
class GroupPartial:
    seen_mask: int = 0
    correct_mask: int = 0
    invalid_mask: int = 0
    attempt_count: int = 0
    reason_flags: int = REASON_NONE
    min_canonical_gold: Optional[str] = None
    max_canonical_gold: Optional[str] = None


def make_row_partial(attempt_index, gold, final_answer, group_size: int, verifier: ExactAnswerVerifier) -> GroupPartial:
    mask_byte_width(group_size)
    valid_index = type(attempt_index) is int and 0 <= attempt_index < group_size
    bit = 1 << attempt_index if valid_index else 0
    flags = REASON_NONE if valid_index else REASON_INDEX_OUT_OF_RANGE
    reference = verifier.parse(gold)
    answer = verifier.parse(final_answer)
    if not reference.ok:
        flags |= REASON_INVALID_GOLD
    if not answer.ok:
        flags |= REASON_INVALID_ANSWER
    return GroupPartial(
        seen_mask=bit,
        correct_mask=bit if reference.ok and answer.ok and reference.canonical == answer.canonical else 0,
        invalid_mask=0 if answer.ok else bit,
        attempt_count=1,
        reason_flags=flags,
        min_canonical_gold=reference.canonical,
        max_canonical_gold=reference.canonical,
    )


def merge_partial_into(dst: GroupPartial, src: GroupPartial) -> None:
    """Append a disjoint set of rows. Seen *slots* may overlap."""
    count = dst.attempt_count + src.attempt_count
    if count > (1 << 63) - 1:
        raise OverflowError("attempt_count exceeds int64")
    dst.attempt_count = count
    dst.reason_flags |= src.reason_flags
    if dst.seen_mask & src.seen_mask:
        dst.reason_flags |= REASON_DUPLICATE_SLOT
    dst.seen_mask |= src.seen_mask
    dst.correct_mask |= src.correct_mask
    dst.invalid_mask |= src.invalid_mask
    if src.min_canonical_gold is not None:
        if dst.min_canonical_gold is None or src.min_canonical_gold < dst.min_canonical_gold:
            dst.min_canonical_gold = src.min_canonical_gold
        if dst.max_canonical_gold is None or src.max_canonical_gold > dst.max_canonical_gold:
            dst.max_canonical_gold = src.max_canonical_gold
        if dst.min_canonical_gold != dst.max_canonical_gold:
            dst.reason_flags |= REASON_GOLD_CONFLICT


def merge_partials(a: GroupPartial, b: GroupPartial) -> GroupPartial:
    result = replace(a)
    merge_partial_into(result, b)
    return result


def finalize_group(key: GroupKey, partial: GroupPartial, group_size: int, *, mask_encoding: str = "hex") -> dict:
    mask_byte_width(group_size)
    if mask_encoding not in ("hex", "bytes"):
        raise ValueError("mask_encoding must be hex or bytes")
    encode = encode_mask_hex if mask_encoding == "hex" else encode_mask_bytes
    flags = partial.reason_flags
    if partial.seen_mask != (1 << group_size) - 1:
        flags |= REASON_MISSING_ATTEMPT
    gold = partial.min_canonical_gold
    if flags & REASON_INVALID_GOLD or gold != partial.max_canonical_gold:
        gold = None

    k = partial.correct_mask.bit_count()
    status, variance = "quarantine", None
    if flags == REASON_NONE:
        status = "all_pass" if k == group_size else ("all_fail" if k == 0 else "mixed")
        variance = Fraction(k * (group_size - k), group_size * group_size)
    return {
        "task_id": key[0],
        "prompt_id": key[1],
        "policy_revision": key[2],
        "rollout_batch": key[3],
        "group_size": group_size,
        "attempt_count": partial.attempt_count,
        "seen_count": partial.seen_mask.bit_count(),
        "correct_count": k,
        "invalid_count": partial.invalid_mask.bit_count(),
        "seen_mask": encode(partial.seen_mask, group_size),
        "correct_mask": encode(partial.correct_mask, group_size),
        "invalid_mask": encode(partial.invalid_mask, group_size),
        "reason_flags": flags,
        "reason_codes": decode_reason_flags(flags),
        "canonical_gold": gold,
        "status": status,
        "reward_variance_num": variance.numerator if variance is not None else None,
        "reward_variance_den": variance.denominator if variance is not None else None,
        "policy_version": POLICY_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
