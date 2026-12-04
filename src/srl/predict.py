import argparse
import logging
from dataclasses import dataclass

import torch
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          PreTrainedModel, PreTrainedTokenizerBase)

from .constants import (AUXILIARY_TAG, DEFAULT_SPACY_MODEL,
                        END_PREDICATE_TOKEN, MARKER_PREDICATE_MARKING,
                        NONFINITE_VERB_TAGS, NULL_SRL_TAG,
                        PREDICATE_MARKING_CONFIG_KEY,
                        SEGMENT_PREDICATE_MARKING, START_PREDICATE_TOKEN,
                        VERB_TAGS)
from .decode import viterbi_decode
from .paths import find_model

logger = logging.getLogger(__name__)

@dataclass
class SRLModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase

    @classmethod
    def from_pretrained(cls, model_path: str = None) -> "SRLModel":
        """Load a trained SRL model and its tokenizer.

        model_path: local model directory or Hugging Face Hub model ID. If None, the directory
            in the environment variable SRL_MODEL_DIR is used.
        """
        return load_pretrained_srl_model(find_model(model_path))

    @property
    def predicate_marking(self) -> str:
        """How the model was trained to have its predicate marked."""
        return getattr(self.model.config, PREDICATE_MARKING_CONFIG_KEY, MARKER_PREDICATE_MARKING)

    def predict_srl(self, tokens: list, pred_index: int) -> list:
        """Run SRL for one predicate.

        Returns a list of (token, label) pairs with exactly one entry for each input token, in order.
        The labels are the highest-scoring valid BIO sequence.
        Tokens that have no sub-word tokens in the model's input (blank tokens such as line breaks,
        or text beyond the maximum input length) cannot be labeled by the model and get the outside label.
        """
        model = self.model
        tokenizer = self.tokenizer
        model.eval()  # switch model to evaluation mode
        use_segments = self.predicate_marking == SEGMENT_PREDICATE_MARKING
        model_tokens = tokens if use_segments else mark_predicate(tokens, pred_index)
        # The words at these positions of the marked tokens are the predicate markers, not input tokens
        marker_positions = set() if use_segments else {pred_index, pred_index + 2}
        encoding = tokenizer(
            model_tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        word_ids = encoding.word_ids()
        if use_segments:
            encoding["token_type_ids"] = torch.tensor([predicate_segment_ids(word_ids, pred_index)])

        with torch.no_grad():
            outputs = model(**encoding)

        # Each word is labeled by the scores of its first sub-word token
        first_subwords = {}
        for i, word_id in enumerate(word_ids):
            if word_id is not None and word_id not in marker_positions:
                first_subwords.setdefault(word_id, i)
        logits = outputs.logits[0, list(first_subwords.values())].float().cpu().numpy()
        labels = dict(zip(first_subwords, viterbi_decode(logits, model.config.id2label)))

        return [
            (token, labels.get(word_id, NULL_SRL_TAG))
            for word_id, token in enumerate(model_tokens)
            if word_id not in marker_positions
        ]

    def annotate_srl(self,
                     token_texts: list,
                     pred_indices: list,
                     pretty_print: bool = False,
                     ) -> dict:
        srl_predictions = {}
        for pred_idx in pred_indices:
            predicate = token_texts[pred_idx]
            prediction = self.predict_srl(token_texts, pred_idx)
            srl_predictions[pred_idx] = prediction
            # Optionally pretty-print results
            if pretty_print:
                pretty_print_srl(predicate, prediction)
        return srl_predictions


def load_pretrained_srl_model(model_dir: str) -> SRLModel:
    logger.info(f"Loading SRL model from {model_dir} ...")
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return SRLModel(
        model=model,
        tokenizer=tokenizer,
    )


def get_predicate_indices(tokens: list, doc_offset: int = 0) -> list:
    """Return sentence-relative predicate indices from a sentence-level list of serialized token dicts.

    Each token dict has the keys "pos" (universal POS tag), "tag" (STTS tag), and "dep"
    (a dict with the dependency "tag" and, if the token has a head, the document-wide "head" index),
    e.g. as produced from a spaCy Doc by `token_dicts_from_spacy`.

    doc_offset: absolute token index of the first token in this sentence within the document,
    used to correctly map document-level head indices back to sentence-relative indices.

    Every verb or auxiliary (universal POS tag VERB or AUX) is considered a predicate, except an auxiliary
    or modal verb (AUX) heading a non-finite verb (a participle or infinitive), to avoid conditioning on it:
    e.g. in <er hat das Buch gelesen> only <gelesen> is considered a predicate, and in <muss das Buch haben> only <haben>.
    Lexical verbs heading a non-finite verb remain predicates, e.g. both <behauptet> and <sein> in
    <sie behauptet, krank zu sein>, as do copulas and auxiliaries without a non-finite dependent.
    """
    verbs_and_aux = [idx for idx, tok in enumerate(tokens) if tok["pos"] in VERB_TAGS]
    predicate_idx = []
    heads_to_skip = set()
    for idx in verbs_and_aux:
        token = tokens[idx]
        if token.get("tag") in NONFINITE_VERB_TAGS and "head" in token.get("dep", {}):
            head_sent_idx = token["dep"]["head"] - doc_offset
            if 0 <= head_sent_idx < len(tokens) and tokens[head_sent_idx]["pos"] == AUXILIARY_TAG:
                heads_to_skip.add(head_sent_idx)
        predicate_idx.append(idx)
    return [idx for idx in predicate_idx if idx not in heads_to_skip]


def mark_predicate(tokens, pred_index):
    """Insert [PRED] and [/PRED] around predicate"""
    marked = []
    for i, tok in enumerate(tokens):
        if i == pred_index:
            marked.extend([START_PREDICATE_TOKEN, tok, END_PREDICATE_TOKEN])
        else:
            marked.append(tok)
    return marked


def predicate_segment_ids(word_ids: list, pred_index: int) -> list[int]:
    """Segment (token type) ID of each sub-word token: 1 for all sub-word tokens of the predicate, otherwise 0.

    word_ids: word index of each sub-word token (None for the tokenizer's special tokens).
    """
    return [int(word_id == pred_index) for word_id in word_ids]


def pretty_print_srl(predicate, srl_prediction):
    """Nicely print SRL output"""
    print(f"\n=== Predicate: {predicate} ===")
    for tok, label in srl_prediction:
        print(f"{tok:20} {label}")


def token_dicts_from_spacy(doc) -> list[dict]:
    """Convert a parsed spaCy Doc to the serialized token dicts expected by `get_predicate_indices`."""
    return [
        {
            "text": t.text,
            "pos": t.pos_,
            "tag": t.tag_,
            "dep": {
                "tag": t.dep_,
                "head": t.head.i
            } if t.has_head() else {"tag": t.dep_}
        }
        for t in doc
    ]


def load_spacy_model(name: str = DEFAULT_SPACY_MODEL):
    """Load the spaCy model used by the command line, exiting with instructions if spaCy or the model is missing."""
    CLI_RUN_HINT = (
        "Install the command-line dependencies (spaCy and its German model) "
        "by syncing this repository's environment with `uv sync`."
    )
    try:
        import spacy
    except ImportError as exc:
        raise SystemExit(f"spaCy is not installed. {CLI_RUN_HINT}") from exc
    try:
        return spacy.load(name)
    except OSError as exc:
        if name == DEFAULT_SPACY_MODEL:
            raise SystemExit(f"spaCy model {name} is not installed. {CLI_RUN_HINT}") from exc
        raise SystemExit(f"spaCy model {name} could not be loaded: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser("Loads a pretrained semantic role labeling model and performs prediction on a given text.")
    parser.add_argument('--text', required=True, help='Input text to label with semantic roles')
    parser.add_argument('--srl_model', default=None, help='Path to pretrained semantic role labeling model (default: $SRL_MODEL_DIR)')
    parser.add_argument('--spacy_model', default=DEFAULT_SPACY_MODEL, help=f'Name or path of the spaCy model for preprocessing text (default: {DEFAULT_SPACY_MODEL})')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s: %(message)s')

    # Load models
    nlp_preproc = load_spacy_model(args.spacy_model)
    srl_model = SRLModel.from_pretrained(args.srl_model)

    # Annotate and pretty-print semantic role label predictions
    print(f"Text: {args.text}")
    token_dicts = token_dicts_from_spacy(nlp_preproc(args.text))
    token_texts = [t["text"] for t in token_dicts]
    pred_indices = get_predicate_indices(token_dicts, doc_offset=0)
    srl_model.annotate_srl(token_texts=token_texts, pred_indices=pred_indices, pretty_print=True)


if __name__ == "__main__":
    main()
