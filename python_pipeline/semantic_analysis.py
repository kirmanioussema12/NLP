"""Multilingual rule-based semantic error detection with optional BERT embeddings.

Translated from ``Analyse_sémantique.ipynb``.  The original notebook loads
spaCy, gensim, and a multilingual BERT model, but only BERT is needed for the
embedding helper; the semantic-error check itself iterates over the notebook's
``semantic_rules`` dictionary.  BERT loading is therefore optional so the
rule-based checker can run without downloading a large model.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from .config import DEFAULT_BERT_MODEL, SEMANTIC_RULES, SEMANTIC_SENTENCES


def load_bert_model(model_name: str = DEFAULT_BERT_MODEL):
    """Lazily load the BERT tokenizer and model used by the notebook."""
    try:
        import torch
        from transformers import BertModel, BertTokenizer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "torch and transformers are required for BERT embeddings."
        ) from exc

    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def get_word_embeddings(
    sentence: str,
    tokenizer: Any = None,
    model: Any = None,
    *,
    model_name: str = DEFAULT_BERT_MODEL,
):
    """Return last-hidden-state embeddings and input IDs, as in the notebook."""
    import torch

    if tokenizer is None or model is None:
        tokenizer, model = load_bert_model(model_name)
    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state
    return embeddings[0], inputs["input_ids"][0]


def detect_semantic_errors(
    sentence: str,
    tokenizer: Any = None,
    model: Any = None,
    *,
    use_embeddings: bool = False,
    model_name: str = DEFAULT_BERT_MODEL,
) -> list[tuple[str, str]]:
    """Return ``(wrong_word, correct_word)`` pairs defined for the sentence."""
    if use_embeddings:
        embeddings, input_ids = get_word_embeddings(
            sentence, tokenizer=tokenizer, model=model, model_name=model_name
        )
        # Keep the notebook's token conversion side effect/validation.
        if tokenizer is not None:
            _ = tokenizer.convert_ids_to_tokens(input_ids)
        _ = embeddings

    errors: list[tuple[str, str]] = []
    for key_sentence, replacements in SEMANTIC_RULES.items():
        if sentence == key_sentence:
            errors.extend(replacements)
    return errors


def run_semantic_analysis(
    sentences: Optional[Sequence[str]] = None,
    *,
    load_bert: bool = False,
    model_name: str = DEFAULT_BERT_MODEL,
) -> dict[str, object]:
    """Check all sentences and optionally validate the BERT embedding path."""
    sentence_list = list(SEMANTIC_SENTENCES if sentences is None else sentences)
    tokenizer = model = None
    embedding_shapes: dict[str, tuple[int, ...]] = {}

    if load_bert:
        tokenizer, model = load_bert_model(model_name)

    results: dict[str, list[tuple[str, str]]] = {}
    for sentence in sentence_list:
        results[sentence] = detect_semantic_errors(
            sentence,
            tokenizer=tokenizer,
            model=model,
            use_embeddings=load_bert,
            model_name=model_name,
        )
        if load_bert:
            embeddings, _ = get_word_embeddings(
                sentence, tokenizer=tokenizer, model=model
            )
            embedding_shapes[sentence] = tuple(embeddings.shape)

    return {
        "results": results,
        "embedding_shapes": embedding_shapes,
        "used_bert": load_bert,
    }
