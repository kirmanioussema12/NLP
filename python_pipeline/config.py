"""Shared constants for syntax, semantic, and POS-tagging notebooks."""

from __future__ import annotations

GRAMMAR = """
S -> NP VP

PP -> P NP

NP -> Det N | Det N PP | 'I'

VP -> V NP | VP PP

Det -> 'an' | 'the'

N -> 'elephant' | 'park'

V -> 'see'

P -> 'in'
"""

SYNTAX_SENTENCE = ["I", "see", "an", "elephant", "in", "the", "park"]
POS_SAMPLE_SENTENCE = "ali goes to school"
DEFAULT_BERT_MODEL = "bert-base-multilingual-cased"

SEMANTIC_RULES = {
    "Le garçon mange un râteau": [("râteau", "gâteau")],
    "I put a nice cat on my head": [("cat", "hat")],
    "اصطاد الصياد سكة": [("سكة", "سمكة")],
}
SEMANTIC_SENTENCES = list(SEMANTIC_RULES.keys())

BROWN_NEWS_CATEGORY = "news"
TEST_SIZE = 0.1
RANDOM_STATE = 42
