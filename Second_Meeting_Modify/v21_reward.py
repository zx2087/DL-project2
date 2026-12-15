"""Score relevant arithmetic prefixes for GRPO without changing the FINAL parser."""

import re
from dataclasses import dataclass
from functools import lru_cache

from reward import INVALID, parse_answer

MUL_SUB = re.compile(r"(\d+)\s*\*\s*(\d+)\s*-\s*(\d+)")
ADD_MUL = re.compile(r"(\d+)\s*\+\s*(\d+)\s*\*\s*(\d+)")
NUMBER = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))"
LINE = re.compile(
    rf"(?:[A-Za-z][A-Za-z ]*:\s*|\d+[.)]\s*)?"
    rf"{NUMBER}\s*([*+-])\s*{NUMBER}\s*=\s*{NUMBER}"
)


def normalize(text):
    return text.strip().replace("×", "*").replace("−", "-")


def as_text(completion):
    return completion[0]["content"] if isinstance(completion, list) else completion


def family(expression):
    expr = normalize(expression)
    if MUL_SUB.fullmatch(expr):
        return "mul_sub"
    if ADD_MUL.fullmatch(expr):
        return "add_mul"
    return "other"


def step(x, op, y, result):
    # Subtraction must retain its original operand order.
    if op in ("*", "+") and x > y:
        x, y = y, x
    return x, op, y, result


def parse_line(line):
    match = LINE.fullmatch(normalize(line))
    if not match:
        return None
    x, op, y, z = match.groups()
    return step(int(x.replace(",", "")), op, int(y.replace(",", "")),
                int(z.replace(",", "")))


@lru_cache(maxsize=4096)
def paths(expression, gold):
    """Build legal prefixes only for the two targeted training families."""
    expr = normalize(expression)
    if match := MUL_SUB.fullmatch(expr):
        a, b, c = map(int, match.groups())
        product = gold + c
        finish = step(product, "-", c, gold)
    elif match := ADD_MUL.fullmatch(expr):
        c, a, b = map(int, match.groups())
        product = gold - c
        finish = step(product, "+", c, gold)
    else:
        return ()
    if a * b != product:
        raise ValueError(f"Inconsistent training label for {expression}")

    options = [((step(a, "*", b, product), "product"), (finish, "linked"))]
    for whole, factor in ((a, b), (b, a)):
        tens, units = divmod(factor, 10)
        if not (1 <= tens <= 9 and units):
            continue
        high, low = whole * tens * 10, whole * units
        left = step(whole, "*", tens * 10, high)
        right = step(whole, "*", units, low)
        combine = step(high, "+", low, product)
        for first, second in ((left, right), (right, left)):
            options.append(((first, "partial"), (second, "both"),
                            (combine, "product"), (finish, "linked")))
    return tuple(options)


@dataclass(frozen=True)
class Outcome:
    exact: bool
    valid: bool
    stage: str
    score: float


def assess(text, expression, gold):
    """An incorrect completion cannot outrank any exact completion."""
    gold = int(gold)
    prediction = parse_answer(text)
    if prediction == INVALID:
        return Outcome(False, False, "invalid", 0.0)
    exact = prediction == gold
    stage = "none"
    options = paths(expression, gold)
    if options:
        work = [s for s in text.strip().splitlines() if s.strip()][:-1]
        # A wrong product or unrelated equation cannot be repaired by appending guesses.
        for i, line in enumerate(work):
            eq = parse_line(line)
            options = [p for p in options if i < len(p) and p[i][0] == eq]
            if not options:
                # Keep a verified product if the following arithmetic step failed.
                # Never award a complete chain with extra or contradictory steps.
                if stage == "linked" or (eq is not None and eq[1] == "*"):
                    stage = "none"
                break
            stage = options[0][i][1]
    if stage == "linked" and not exact:
        stage = "product"
    bonus = {"none": 0.0, "partial": 0.03, "both": 0.06,
             "product": 0.10, "linked": 0.15}[stage]
    return Outcome(exact, True, stage, (1.0 if exact else 0.02) + bonus)


def chain_reward(completions, answer, expression, **kwargs):
    return [assess(as_text(c), expr, y).score
            for c, y, expr in zip(completions, answer, expression, strict=True)]


def exact_reward(completions, answer, **kwargs):
    return [float((p := parse_answer(as_text(c))) != INVALID and p == int(y))
            for c, y in zip(completions, answer, strict=True)]
