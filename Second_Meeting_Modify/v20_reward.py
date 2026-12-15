"""Preserved V20 scoring logic for controlled reward comparisons only."""

import re

from reward import INVALID, parse_answer

def format_reward(completions, answer, **kwargs):
    import re

    equation = r"[-+0-9()*×− =]+?=\s*([+-]?\d+)"
    scores = []
    for text, label in zip(completions, answer):
        target = int(label)
        pred = parse_answer(text)
        right_sides = []
        for line in text.splitlines():
            line = re.sub(r"^(?:[A-Za-z][A-Za-z ]*:\s*|[0-9]+[.)]\s*)", "", line.strip())
            match = re.fullmatch(equation, line)
            if match:
                right_sides.append(int(match.group(1)))
        if pred == target:
            scores.append(1.05 if right_sides else 1.0)
        elif pred == INVALID and right_sides and right_sides[-1] == target:
            scores.append(0.35)
        else:
            scores.append(0.0)
    return scores


TARGET = re.compile(r"(\d+)\s*\+\s*(\d+)\s*\*\s*(\d+)")


PRODUCT_SUB = re.compile(r"(\d+)\s*\*\s*(\d+)\s*-\s*(\d+)")


EQUATION = re.compile(
    r"(?:[A-Za-z][A-Za-z ]*:\s*|\d+[.)]\s*)?"
    r"([+-]?\d+)\s*([*×+])\s*([+-]?\d+)\s*=\s*([+-]?\d+)"
)


def ordered_reward(completions, answer, expression, **kwargs):
    scores = format_reward(completions, answer)
    for i, (text, gold, expr) in enumerate(zip(completions, answer, expression)):
        target = TARGET.fullmatch(expr)
        if target is None or scores[i] == 0:
            continue

        a, b, c = map(int, target.groups())
        products = set()
        linked = False
        for line in text.splitlines():
            match = EQUATION.fullmatch(line.strip())
            if match is None:
                continue
            left, op, right, result = match.groups()
            left, right, result = int(left), int(right), int(result)
            if op in ("*", "×") and (left, right) in ((b, c), (c, b)):
                products.add(result)
            elif op == "+" and result == int(gold):
                linked |= (left == a and right in products) or (right == a and left in products)

        if linked:
            scores[i] += 0.20 if scores[i] >= 1 else 0.10
        elif products and scores[i] >= 1:
            scores[i] += 0.10
    return scores


def strict_finish_reward(completions, answer, expression, **kwargs):
    scores = ordered_reward(completions, answer, expression, **kwargs)
    for i, (text, gold) in enumerate(zip(completions, answer)):
        prediction = parse_answer(text)
        if prediction == INVALID:
            scores[i] = 0.0
        elif prediction != int(gold):
            scores[i] = 0.05
    return scores


def product_reward(completions, answer, expression, **kwargs):
    scores = strict_finish_reward(completions, answer, expression, **kwargs)
    for i, (text, gold, expr) in enumerate(zip(completions, answer, expression)):
        match = PRODUCT_SUB.fullmatch(expr)
        pred = parse_answer(text)
        if match is None or pred == INVALID:
            continue
        a, b, sub = map(int, match.groups())
        gold = int(gold)
        products = {}
        for line in text.splitlines():
            eq = EQUATION.fullmatch(line.strip())
            if eq and eq[2] in ("*", "×"):
                x, y, z = int(eq[1]), int(eq[3]), int(eq[4])
                products.setdefault(tuple(sorted((x, y))), set()).add(z)

        direct = any(p - sub == gold for p in products.get(tuple(sorted((a, b))), ()))
        partial = 0
        for whole, factor in ((a, b), (b, a)):
            tens, ones = divmod(factor, 10)
            if not tens or not ones:
                continue
            hits = 0
            for part in (tens * 10, ones):
                candidates = products.get(tuple(sorted((whole, part))), ())
                hits += any(p * factor == (gold + sub) * part for p in candidates)
            partial = max(partial, hits)

        if pred == gold and partial == 2:
            scores[i] += 0.15
        elif pred != gold:
            if direct or partial == 2:
                scores[i] = max(scores[i], 0.25)
            elif partial == 1:
                scores[i] = max(scores[i], 0.12)
    return scores
