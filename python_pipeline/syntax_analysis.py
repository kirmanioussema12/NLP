"""Context-free grammar parsing from ``Analyse-Syntaxique.ipynb``."""

from __future__ import annotations

from typing import Optional, Sequence

from .config import GRAMMAR, SYNTAX_SENTENCE


def _nltk():
    try:
        import nltk
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("NLTK is required for syntax analysis: pip install nltk") from exc
    return nltk


def build_grammar():
    """Build the notebook's CFG grammar."""
    nltk = _nltk()
    return nltk.CFG.fromstring(GRAMMAR)


def parse_sentence(
    sentence: Optional[Sequence[str]] = None,
    grammar=None,
) -> list:
    """Parse a tokenized sentence and return all compatible syntax trees."""
    nltk = _nltk()
    tokens = list(SYNTAX_SENTENCE if sentence is None else sentence)
    active_grammar = build_grammar() if grammar is None else grammar
    parser = nltk.ChartParser(active_grammar)
    return list(parser.parse(tokens))


def run_syntax_analysis(
    sentence: Optional[Sequence[str]] = None,
) -> dict[str, object]:
    """Run the notebook's parse loop, including ``pretty_print`` output."""
    tokens = list(SYNTAX_SENTENCE if sentence is None else sentence)
    trees = parse_sentence(tokens)
    rendered = [tree.pformat() for tree in trees]
    first_pretty = trees[0].pformat() if trees else ""
    return {
        "sentence": tokens,
        "num_trees": len(trees),
        "trees": rendered,
        "first_tree": first_pretty,
    }
