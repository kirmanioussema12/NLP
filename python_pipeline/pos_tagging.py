"""Tokenization and POS-tagging experiments from ``Etiquettage_commented.ipynb``."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Optional

from .config import (
    BROWN_NEWS_CATEGORY,
    POS_SAMPLE_SENTENCE,
    RANDOM_STATE,
    TEST_SIZE,
)


def _nltk():
    try:
        import nltk
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("NLTK is required for POS tagging: pip install nltk") from exc
    return nltk


def ensure_nltk_data(*, quiet: bool = True) -> None:
    """Download the notebook's NLTK resources, including newer tokenizer names."""
    nltk = _nltk()
    resources = [
        "punkt",
        "punkt_tab",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
        "brown",
        "universal_tagset",
    ]
    for resource in resources:
        try:
            nltk.download(resource, quiet=quiet)
        except Exception:
            # Some NLTK versions do not know the '_tab'/'_eng' package names.
            pass


def tokenize_and_tag(sentence: str = POS_SAMPLE_SENTENCE) -> dict[str, Any]:
    """Word-tokenize and POS-tag a sample sentence."""
    nltk = _nltk()
    ensure_nltk_data()
    from nltk import pos_tag, word_tokenize

    words = word_tokenize(sentence)
    tagged = pos_tag(words)
    return {"sentence": sentence, "tokens": words, "pos_tags": tagged}


def brown_news_tagged_words():
    """Load Brown news words with Universal POS tags."""
    ensure_nltk_data()
    from nltk.corpus import brown

    return brown.tagged_words(categories=BROWN_NEWS_CATEGORY, tagset="universal")


def brown_news_statistics(top_n: int = 10) -> dict[str, Any]:
    """Extract verbs and most frequent nouns from the Brown news corpus."""
    tagged_words = brown_news_tagged_words()
    verbs = [word for word, tag in tagged_words if tag == "VERB"]
    nouns = [word for word, tag in tagged_words if tag == "NOUN"]
    freq_nouns = Counter(nouns)

    word_tags = defaultdict(set)
    for word, tag in tagged_words:
        word_tags[word].add(tag)
    sample_word_tags = {
        word: sorted(tags) for word, tags in list(word_tags.items())[:10]
    }
    return {
        "num_tagged_words": len(tagged_words),
        "verbs": verbs,
        "top_nouns": freq_nouns.most_common(top_n),
        "sample_word_tags": sample_word_tags,
        "all_tagged_words": tagged_words,
    }


def train_and_evaluate_taggers(
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    include_brill: bool = True,
) -> dict[str, Any]:
    """Train Unigram/Bigram/Trigram/HMM/Brill taggers on Brown and score them."""
    ensure_nltk_data()
    from nltk.tag import BigramTagger, TrigramTagger, UnigramTagger
    from nltk.tag.hmm import HiddenMarkovModelTagger
    from sklearn.model_selection import train_test_split

    from nltk.corpus import brown

    tagged_sentences = brown.tagged_sents(tagset="universal")
    train_sents, test_sents = train_test_split(
        tagged_sentences, test_size=test_size, random_state=random_state
    )

    taggers: dict[str, Any] = {}
    accuracies: dict[str, float] = {}
    errors: dict[str, str] = {}

    unigram_tagger = UnigramTagger(train_sents)
    taggers["Unigram"] = unigram_tagger
    accuracies["Unigram"] = float(unigram_tagger.evaluate(test_sents))

    bigram_tagger = BigramTagger(train_sents, backoff=unigram_tagger)
    taggers["Bigram"] = bigram_tagger
    accuracies["Bigram"] = float(bigram_tagger.evaluate(test_sents))

    trigram_tagger = TrigramTagger(train_sents, backoff=bigram_tagger)
    taggers["Trigram"] = trigram_tagger
    accuracies["Trigram"] = float(trigram_tagger.evaluate(test_sents))

    try:
        hmm_tagger = HiddenMarkovModelTagger.train(train_sents)
        taggers["HMM"] = hmm_tagger
        accuracies["HMM"] = float(hmm_tagger.evaluate(test_sents))
    except Exception as exc:  # pragma: no cover - NLTK version dependent
        errors["HMM"] = str(exc)

    if include_brill:
        try:
            try:
                from nltk.tag import brill
                from nltk.tag.brill_trainer import BrillTaggerTrainer
            except ImportError:
                from nltk.tag import brill

                BrillTaggerTrainer = None
            templates = brill.fntbl37()
            if BrillTaggerTrainer is None:
                from nltk.tag import brill_trainer

                trainer = brill_trainer.BrillTaggerTrainer(
                    initial_tagger=unigram_tagger, templates=templates
                )
            else:
                trainer = BrillTaggerTrainer(
                    initial_tagger=unigram_tagger, templates=templates
                )
            brill_tagger = trainer.train(train_sents)
            taggers["Brill"] = brill_tagger
            accuracies["Brill"] = float(brill_tagger.evaluate(test_sents))
        except Exception as exc:  # pragma: no cover - NLTK version dependent
            errors["Brill"] = str(exc)

    return {
        "accuracies": accuracies,
        "errors": errors,
        "taggers": taggers,
        "train_size": len(train_sents),
        "test_size": len(test_sents),
    }
