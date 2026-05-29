# ══════════════════════════════════════════════════════════════
# app/core/translator.py
# Dictionary-based gloss-to-English translation
# ══════════════════════════════════════════════════════════════

import time
from app.config import SENTENCE_PAUSE_SEC, MAX_GLOSS_BUFFER


GLOSS_DICTIONARY = {
    ('HELLO',):                   "Hello!",
    ('BYE',):                     "Goodbye!",
    ('YES',):                     "Yes.",
    ('NO',):                      "No.",
    ('PLEASE',):                  "Please.",
    ('THANKYOU',):                "Thank you!",
    ('HELLO', 'THANKYOU'):        "Hello, thank you!",
    ('WATER', 'PLEASE'):          "Can I have water please?",
    ('DRINK', 'WATER'):           "I want to drink water.",
    ('HUNGRY',):                  "I am hungry.",
    ('THIRSTY',):                 "I am thirsty.",
    ('HAPPY',):                   "I am happy.",
    ('SAD',):                     "I am sad.",
    ('SICK',):                    "I am sick.",
    ('WHERE', 'MOM'):             "Where is mom?",
    ('WHERE', 'DAD'):             "Where is dad?",
    ('WHO',):                     "Who?",
    ('WHERE',):                   "Where?",
    ('WHY',):                     "Why?",
    ('NOW',):                     "Right now.",
    ('LATER',):                   "Later.",
    ('TOMORROW',):                "Tomorrow.",
    ('YESTERDAY',):               "Yesterday.",
    ('MORNING',):                 "Good morning.",
    ('NIGHT',):                   "Good night.",
    ('MILK', 'PLEASE'):           "Can I have milk please?",
    ('APPLE', 'PLEASE'):          "Can I have an apple please?",
    ('FISH', 'PLEASE'):           "Can I have fish please?",
    ('OPEN', 'PLEASE'):           "Can you open it please?",
    ('CLOSE', 'PLEASE'):          "Can you close it please?",
    ('HELLO', 'HAPPY'):           "Hello! I am happy.",
    ('BOY', 'HAPPY'):             "The boy is happy.",
    ('GIRL', 'HAPPY'):            "The girl is happy.",
    ('BOY', 'SAD'):               "The boy is sad.",
    ('GIRL', 'SAD'):              "The girl is sad.",
    ('MOM', 'HAPPY'):             "Mom is happy.",
    ('DAD', 'HAPPY'):             "Dad is happy.",
    ('DRINK', 'MILK'):            "I want to drink milk.",
    ('EAT', 'APPLE'):             "I want to eat an apple.",
    ('GO', 'NOW'):                "Let's go now.",
    ('GO', 'LATER'):              "Let's go later.",
    ('THINK', 'YES'):             "I think yes.",
    ('THINK', 'NO'):              "I think no.",
    ('READ', 'PLEASE'):           "Can you read it please?",
    ('TALK', 'PLEASE'):           "Can we talk please?",
    ('LOOK',):                    "Look!",
    ('FIND',):                    "Find it!",
    ('DANCE',):                   "Let's dance!",
    ('JUMP',):                    "Jump!",
    ('CRY',):                     "I'm crying.",
    ('SMILE',):                   "Smile!",
    ('HOT',):                     "It's hot.",
    ('CLEAN',):                   "It's clean.",
    ('LOUD',):                    "It's loud.",
    ('QUIET',):                   "Be quiet.",
    ('FAST',):                    "That's fast!",
    ('CUTE',):                    "That's cute!",
    # Add these to GLOSS_DICTIONARY
    ('MOM', 'SICK'):              "Mom is sick.",
    ('DAD', 'SICK'):              "Dad is sick.",
    ('BOY', 'HUNGRY'):            "The boy is hungry.",
    ('GIRL', 'THIRSTY'):          "The girl is thirsty.",
    ('BIRD', 'FLY'):              "The bird is flying.",
    ('HORSE', 'FAST'):            "The horse is fast!",
    ('ELEPHANT', 'BIG'):          "The elephant is big!",
    ('TIGER', 'FAST'):            "The tiger is fast!",
    ('TOMORROW', 'MORNING'):      "Tomorrow morning.",
    ('YESTERDAY', 'NIGHT'):       "Last night.",
    ('WHO', 'YOU'):               "Who are you?",
    ('WHY', 'SAD'):               "Why are you sad?",
    ('WHY', 'CRY'):               "Why are you crying?",
    ('WHY', 'MAD'):               "Why are you mad?",
    ('PLEASE', 'HELP'):           "Please help me.",
    ('BROTHER', 'WHERE'):         "Where is my brother?",
    ('UNCLE', 'HELLO'):           "Hello uncle!",
    ('GRANDMA', 'HAPPY'):         "Grandma is happy.",
    ('MILK', 'HOT'):              "The milk is hot.",
    ('WATER', 'CLEAN'):           "The water is clean.",
    ('FISH', 'EAT'):              "I want to eat fish.",
    ('CEREAL', 'PLEASE'):         "Can I have cereal please?",
    ('NOW', 'GO'):                "Let's go now.",
    ('LATER', 'TALK'):            "Let's talk later.",
    ('BOY', 'DANCE', 'HAPPY'):    "The boy is dancing happily.",
    ('GIRL', 'CRY', 'SAD'):       "The girl is crying sadly.",
    ('MOM', 'DAD', 'HAPPY'):      "Mom and dad are happy.",
    ('HELLO', 'MOM'):             "Hello mom!",
    ('HELLO', 'DAD'):             "Hello dad!",
    ('BYE', 'THANKYOU'):          "Goodbye, thank you!",
    ('MORNING', 'HAPPY'):         "Good morning! I'm happy.",
    ('NIGHT', 'BYE'):             "Good night, goodbye!",
}


def translate_glosses(glosses: list) -> str:
    """
    Translate a list of gloss words to English.

    Strategy:
      1. Try exact match in dictionary
      2. Try sub-sequences (longest first)
      3. Fallback: capitalize and join
    """
    if not glosses:
        return ''

    key = tuple(g.upper() for g in glosses)

    # Exact match
    if key in GLOSS_DICTIONARY:
        return GLOSS_DICTIONARY[key]

    # Try longest sub-sequences
    for length in range(len(key), 0, -1):
        for start in range(len(key) - length + 1):
            sub = key[start:start + length]
            if sub in GLOSS_DICTIONARY:
                return GLOSS_DICTIONARY[sub]

    # Fallback: simple joining
    words = [g.lower() for g in glosses]
    return ' '.join(words).capitalize() + '.'


class GlossAccumulator:
    """Collects emitted glosses and detects sentence boundaries."""

    def __init__(self):
        self._buffer        = []
        self._last_add_time = None

    def add(self, gloss: str):
        self._buffer.append(gloss.upper())
        self._last_add_time = time.time()

    def is_boundary(self) -> bool:
        if not self._buffer or self._last_add_time is None:
            return False
        return (time.time() - self._last_add_time) >= SENTENCE_PAUSE_SEC

    def is_full(self) -> bool:
        return len(self._buffer) >= MAX_GLOSS_BUFFER

    def flush(self) -> list:
        glosses = list(self._buffer)
        self._buffer        = []
        self._last_add_time = None
        return glosses

    def get_buffer(self) -> list:
        return list(self._buffer)

    def clear(self):
        self._buffer        = []
        self._last_add_time = None