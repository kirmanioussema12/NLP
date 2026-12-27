"""Command-line pipeline connecting the three NLP notebook workflows."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from python_pipeline.config import (
        DEFAULT_BERT_MODEL,
        RANDOM_STATE,
        TEST_SIZE,
    )
    from python_pipeline.pos_tagging import (
        brown_news_statistics,
        tokenize_and_tag,
        train_and_evaluate_taggers,
    )
    from python_pipeline.semantic_analysis import run_semantic_analysis
    from python_pipeline.syntax_analysis import run_syntax_analysis
else:
    from .config import DEFAULT_BERT_MODEL, RANDOM_STATE, TEST_SIZE
    from .pos_tagging import (
        brown_news_statistics,
        tokenize_and_tag,
        train_and_evaluate_taggers,
    )
    from .semantic_analysis import run_semantic_analysis
    from .syntax_analysis import run_syntax_analysis

ALL_TASKS = ("syntax", "semantic", "tagging")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the syntax parsing, semantic error detection, and POS-tagging "
            "notebooks from the NLP repository."
        )
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=[*ALL_TASKS, "all"],
        default=["all"],
        help="Notebook tasks to run (default: all).",
    )
    parser.add_argument(
        "--load-bert",
        action="store_true",
        help="Also download/load BERT and compute word embeddings during semantic analysis.",
    )
    parser.add_argument("--bert-model", default=DEFAULT_BERT_MODEL)
    parser.add_argument(
        "--skip-taggers",
        action="store_true",
        help="Run only tokenization/Brown statistics, skipping tagger training/evaluation.",
    )
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--skip-brill",
        action="store_true",
        help="Skip the optional (slower) Brill tagger.",
    )
    return parser


def _configure_console_errors() -> None:
    """Avoid UnicodeEncodeError on legacy Windows consoles with non-Latin text."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_console_errors()
    args = build_parser().parse_args(argv)
    selected = set(ALL_TASKS if "all" in args.tasks else args.tasks)

    if "syntax" in selected:
        print("=" * 70)
        print("SYNTAX ANALYSIS")
        print("=" * 70)
        syntax = run_syntax_analysis()
        print(f"Sentence: {syntax['sentence']}")
        print(f"Number of parses: {syntax['num_trees']}")
        for tree in syntax["trees"]:
            print(tree)
        print("\nFirst parse:\n" + str(syntax["first_tree"]))

    if "semantic" in selected:
        print("\n" + "=" * 70)
        print("SEMANTIC ERROR DETECTION")
        print("=" * 70)
        semantic = run_semantic_analysis(load_bert=args.load_bert, model_name=args.bert_model)
        for sentence, errors in semantic["results"].items():
            print(f"Sentence: '{sentence}'")
            if errors:
                for wrong_word, correct_word in errors:
                    print(f"Potential semantic error: '{wrong_word}' should be '{correct_word}'")
            else:
                print("No semantic errors detected.")

    if "tagging" in selected:
        print("\n" + "=" * 70)
        print("TOKENIZATION AND POS TAGGING")
        print("=" * 70)
        sample = tokenize_and_tag()
        print(f"Tokens: {sample['tokens']}")
        print(f"POS tags: {sample['pos_tags']}")

        brown_stats = brown_news_statistics()
        print(f"Brown news tagged words: {brown_stats['num_tagged_words']}")
        print(f"Number of verbs: {len(brown_stats['verbs'])}")
        print(f"First 20 verbs: {brown_stats['verbs'][:20]}")
        print(f"Top 10 nouns: {brown_stats['top_nouns']}")
        print(f"Sample word -> tags: {brown_stats['sample_word_tags']}")

        if not args.skip_taggers:
            results = train_and_evaluate_taggers(
                test_size=args.test_size,
                random_state=args.random_state,
                include_brill=not args.skip_brill,
            )
            print(f"Train sentences: {results['train_size']}, test sentences: {results['test_size']}")
            for name, accuracy in results["accuracies"].items():
                print(f"{name} Tagger Accuracy: {accuracy:.4f}")
            for name, error in results["errors"].items():
                print(f"{name} Tagger skipped: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
