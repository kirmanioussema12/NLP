"""Modular Python translation of the three NLP notebooks.

Notebooks covered:
- ``Analyse-Syntaxique.ipynb`` -> :mod:`syntax_analysis`
- ``Analyse_sémantique.ipynb`` -> :mod:`semantic_analysis`
- ``Etiquettage_commented.ipynb`` -> :mod:`pos_tagging`

``pipeline`` connects the three tasks behind one command-line entry point.
"""

__all__ = [
    "config",
    "syntax_analysis",
    "semantic_analysis",
    "pos_tagging",
    "pipeline",
]
