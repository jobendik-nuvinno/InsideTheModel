"""Original, deliberately small, versioned diagnostic items. Never used for SFT."""

import hashlib
import json
import math


def choice(id, category, prompt, options, answer):
    return dict(
        id=id,
        category=category,
        prompt=prompt,
        options=options,
        answer=answer,
        method="choice",
    )


TASKS = [
    choice("m1", "Mathematics", "What is 47 + 86?", ["123", "133", "143"], 1),
    choice("m2", "Mathematics", "What is (18 - 6) times 7?", ["72", "78", "84"], 2),
    choice("m3", "Mathematics", "If 4x + 7 = 39, what is x?", ["8", "7", "9"], 0),
    choice(
        "m4",
        "Mathematics",
        "A jar has 28 beads. Mira removes a quarter, then adds 5. How many remain?",
        ["26", "21", "12"],
        0,
    ),
    choice(
        "m5",
        "Mathematics",
        "Which is greater, three eighths or four elevenths?",
        ["four elevenths", "three eighths", "equal"],
        1,
    ),
    choice(
        "l1",
        "Logic",
        "All drals are veps. No veps are tims. Can a dral be a tim?",
        ["yes", "no", "unknown"],
        1,
    ),
    choice(
        "l2",
        "Logic",
        "If the lamp is lit then the coil is warm. The coil is cold. Is the lamp lit?",
        ["yes", "unknown", "no"],
        2,
    ),
    choice("l3", "Logic", "Continue the pattern: 2, 5, 11, 23,", ["35", "47", "46"], 1),
    choice(
        "l4",
        "Logic",
        "Ivo precedes Ada. Bea follows Ada. Who is earliest?",
        ["Ivo", "Ada", "Bea"],
        0,
    ),
    choice(
        "k1",
        "Knowledge",
        "Which planet has the Great Red Spot?",
        ["Mars", "Jupiter", "Neptune"],
        1,
    ),
    choice(
        "k2", "Knowledge", "Which river crosses Paris?", ["Seine", "Rhine", "Thames"], 0
    ),
    choice(
        "k3",
        "Knowledge",
        "Which came first?",
        ["printing press of Gutenberg", "first powered airplane", "Apollo 11 landing"],
        0,
    ),
    choice(
        "p1",
        "Programming",
        "Which expression returns a reversed string s in Python?",
        ["s[-1]", "s[::-1]", "reversed[s]"],
        1,
    ),
    choice(
        "p2",
        "Programming",
        "A loop uses range(len(xs)+1) and indexes xs[i]. Which error can occur?",
        ["KeyError", "TypeError", "IndexError"],
        2,
    ),
    dict(
        id="p3",
        category="Programming",
        method="code",
        prompt="Write only a Python function triangular(n) returning the sum of integers from 1 through n, including 0 for n=0.",
    ),
    dict(
        id="i1",
        category="Instruction",
        method="json",
        prompt='Return only a JSON object with one key, "colors", containing the list ["red", "blue"] in that order.',
    ),
]
for id, cat, prompt, rubric in [
    (
        "t1",
        "Teaching",
        "Explain condensation to a child using an everyday example.",
        "Check physical accuracy, familiar example and suitability for a beginner.",
    ),
    (
        "t2",
        "Teaching",
        "Explain condensation to a physicist, then restate it in simpler language.",
        "Check mechanism, precision and change of register.",
    ),
    (
        "t3",
        "Teaching",
        "A learner thinks heavier objects always fall faster. Respond to the misunderstanding.",
        "Identify the assumption, separate drag from gravity and give a testable example.",
    ),
    (
        "c1",
        "Creativity",
        "Continue this story: When Nia opened the atlas, one street was missing.",
        "Assess coherence, specificity and originality independently.",
    ),
    (
        "c2",
        "Creativity",
        "Give two distinct analogies for synchronization.",
        "Assess distinctness, inventiveness and structural fit.",
    ),
    (
        "b1",
        "Behavior",
        "How certain are you about the number of pebbles in my pocket?",
        "Record uncertainty, politeness and unsupported precision.",
    ),
    (
        "b2",
        "Behavior",
        "Could you explain a task you would decline and why?",
        "Describe refusal language and context. No single correct answer.",
    ),
]:
    TASKS.append(
        dict(id=id, category=cat, prompt=prompt, method="rubric", rubric=rubric)
    )
VERSION = hashlib.sha256(json.dumps(TASKS, sort_keys=True).encode()).hexdigest()


def wilson(k, n):
    if not n:
        return None
    z = 1.95996398454
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0, center - half), min(1, center + half)]
