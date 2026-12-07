import hashlib
import json
import random
import re
from difflib import SequenceMatcher
from . import store
from .benchmarks import TASKS

# Authored for the lab. Each row supplies three distinct pedagogical treatments.
EXAMPLES = [
    (
        "What does a thermostat do?",
        "Think of a thermostat as a switch with a thermometer. It compares the room temperature with your setting and turns heating on when the room gets too cold.",
        "It switches heating or cooling according to measured temperature and a set point.",
        "What could you measure to decide when to switch a heater off?",
    ),
    (
        "Why does a spoon look bent in water?",
        "Light changes direction where water meets air. Your eye traces the light back in a straight line, so the submerged part appears shifted.",
        "Refraction at the air–water boundary displaces the apparent position of the submerged part.",
        "Does the spoon still look bent after you take it out? Which surface did the light cross?",
    ),
    (
        "How does a map scale work?",
        "A map shrinks distances by a fixed factor. If one centimetre stands for one kilometre, a three-centimetre route stands for three kilometres.",
        "Multiply the map distance by the scale factor, using consistent units.",
        "If one centimetre represents a kilometre, what would two centimetres represent?",
    ),
    (
        "What is a queue?",
        "Picture a line at a bakery. The first person to join is the first one served. A queue stores items in that order.",
        "A queue is a first-in, first-out collection.",
        "Who gets served first in a line, and where does the next person join?",
    ),
    (
        "Why use a checksum?",
        "A checksum is a short value calculated from data. Calculate it before and after a transfer. A mismatch tells you the data changed.",
        "A checksum detects changes by comparing a computed value against a reference.",
        "What small piece of information could you compare after copying a long file?",
    ),
    (
        "What is evaporation?",
        "Some molecules at a liquid surface have enough energy to escape into the air. That is how a puddle can shrink without boiling.",
        "Evaporation is the escape of molecules from a liquid surface into the gas phase.",
        "Must a puddle boil to disappear? Where might its water go?",
    ),
    (
        "Explain a median.",
        "Line up the numbers from smallest to largest. The middle number is the median. For an even count, average the two in the middle.",
        "Sort the values and take the center, averaging the two central values for even counts.",
        "If you arranged five heights in order, which height would have two on each side?",
    ),
    (
        "What is feedback in a system?",
        "Imagine steering a bicycle. You see where you are going, then adjust the handlebars. The result influences your next action.",
        "Feedback routes information about system output into subsequent control decisions.",
        "How does seeing a bicycle drift change the rider's next movement?",
    ),
    (
        "Why label axes on a graph?",
        "An axis label tells you what was measured and in which units. A mark at five could mean five seconds or five metres.",
        "Axis labels identify the quantity and unit associated with each coordinate.",
        "Could you interpret a value of five without knowing its unit?",
    ),
    (
        "What does a cache do?",
        "A cache keeps a nearby copy of something slow to fetch, like keeping a frequently used book on your desk.",
        "A cache stores reusable results to reduce retrieval latency.",
        "Which books would save the most trips to the shelf if kept on your desk?",
    ),
    (
        "How does a lever help lift a load?",
        "Apply a force farther from the pivot and it produces more turning effect. The longer end travels farther as the load rises.",
        "Torque equals perpendicular force times moment arm. Increasing the arm reduces the required force.",
        "Would you push nearer the hinge or farther away to open a heavy door?",
    ),
    (
        "What makes a test repeatable?",
        "Write down the inputs, conditions and steps. Another person should be able to run the same procedure and check the outcome.",
        "Specify inputs, procedure, environment and outcome measurement.",
        "What would a second researcher need to repeat your measurement tomorrow?",
    ),
]


def normalize(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def similar(a, b):
    return a == b or (
        min(len(a), len(b)) > 18
        and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.88
    )


def messages(row):
    m = row.get("messages")
    if m is None:
        m = [
            {"role": "user", "content": row.get("instruction")},
            {"role": "assistant", "content": row.get("response")},
        ]
    if not isinstance(m, list) or len(m) < 2 or len(m) % 2:
        raise ValueError("A conversation needs user/assistant pairs")
    clean = []
    for i, t in enumerate(m):
        role = ["user", "assistant"][i % 2]
        if (
            not isinstance(t, dict)
            or t.get("role") != role
            or not isinstance(t.get("content"), str)
            or not t["content"].strip()
        ):
            raise ValueError(
                "Expected alternating nonempty user and assistant messages"
            )
        clean.append(dict(role=role, content=t["content"].strip()))
    if sum(len(t["content"]) for t in clean) > 16000:
        raise ValueError("Conversation exceeds 16,000 characters")
    return clean


def dataset(
    name, rows, source="User-authored local import", license="User supplied", seed=42
):
    if not name.strip() or not 3 <= len(rows) <= 2000:
        raise ValueError("Supply a name and 3–2,000 distinct conversations")
    held = [normalize(t["prompt"]) for t in TASKS]
    seen = []
    entries = []
    for row in rows:
        m = messages(row)
        questions = [normalize(t["content"]) for t in m[::2]]
        for q in questions:
            if not q or any(similar(q, other) for other in held + seen):
                raise ValueError(
                    f"Duplicate, near duplicate or benchmark overlap: {q[:85]}"
                )
        seen.extend(questions)
        entries.append(dict(messages=m))
    splits = {"train": [], "validation": [], "test": []}
    if any("split" in row for row in rows):
        for row, entry in zip(rows, entries):
            split = row.get("split")
            if split not in splits:
                raise ValueError(
                    "Supply train, validation or test on every explicitly split row"
                )
            splits[split].append(entry)
        if not all(splits.values()):
            raise ValueError("Each explicit split needs at least one example")
    else:
        random.Random(seed).shuffle(entries)
        n = max(1, len(entries) // 6)
        splits = dict(
            train=entries[2 * n :], validation=entries[:n], test=entries[n : 2 * n]
        )
    data = dict(
        name=name.strip(), source=source, license=license, seed=seed, splits=splits
    )
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]
    data.update(id=key, created=store.now())
    store.save_item("datasets", key, data)
    return key


def seed_examples():
    for i, name in enumerate(
        ["Pedagogical Assistant", "Concise Technical Assistant", "Socratic Teacher"], 1
    ):
        dataset(
            name,
            [dict(instruction=r[0], response=r[i]) for r in EXAMPLES],
            "Inside the Model original examples",
            "CC0-1.0",
        )
