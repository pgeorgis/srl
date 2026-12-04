import argparse
import contextlib
import json
import logging
import os
import sys
import warnings

import matplotlib.pyplot as plt
import torch
import yaml
from datasets import Dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification,
                          EarlyStoppingCallback, Trainer, TrainingArguments)
from transformers.utils import logging as hf_logging

from .constants import (BEGINNING_TAG, DEFAULT_BASE_MODEL,
                        DEFAULT_PREDICATE_MARKING, DEFAULT_SPAN_MODE,
                        DEFAULT_TEST_DATA, DEFAULT_TRAIN_DATA,
                        DEFAULT_VALIDATION_DATA, END_PREDICATE_TOKEN,
                        INSIDE_TAG, MARKER_PREDICATE_MARKING, NULL_SRL_TAG,
                        PREDICATE_MARKING_CONFIG_KEY, PREDICATE_MARKINGS,
                        SEGMENT_PREDICATE_MARKING, SPAN_MODES,
                        START_PREDICATE_TOKEN, SUBTREE_SPAN_MODE)
from .decode import viterbi_decode
from .metrics import srl_metrics
from .paths import default_model_outdir
from .predict import predicate_segment_ids
from .spans import merge_multiword_tokens as merge_tokens
from .spans import subtree_spans

LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s: %(message)s"
logger = logging.getLogger(__name__)

SRL_BASE_MODEL = DEFAULT_BASE_MODEL
TRAIN_CONFIG_FILENAME = "train_config.yml"


class LineBufferedWriter:
    def __init__(self, stream):
        self.stream = stream

    def write(self, data):
        if not data:
            return 0
        written = self.stream.write(data)
        self.stream.flush()
        return written

    def flush(self):
        self.stream.flush()


def load_config(config_path: str) -> dict:
    import yaml
    with open(config_path, 'r') as f:
        return yaml.safe_load(f) or {}


def save_config(config: dict, config_path: str) -> None:
    with open(config_path, 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    logger.info(f"Training config saved to {config_path}")


def parse_arg_heads(argheads: str) -> list[dict]:
    """Gold arguments of a predicate from its UP:ARGHEADS value ("ROLE:id|..."), as role and 0-based word index."""
    if argheads == "_":
        return []
    arguments = []
    for arghead in argheads.split("|"):
        role, word_id = arghead.rsplit(":", 1)
        arguments.append({"role": role, "head": int(word_id) - 1})
    return arguments


def unmark_example(example: dict) -> tuple[list[str], int, list[str]]:
    """Remove the predicate markers from a training example.

    Returns the tokens, the index of the predicate, and one gold label per token.
    """
    markers = {START_PREDICATE_TOKEN, END_PREDICATE_TOKEN}
    pred_idx = example["tokens"].index(START_PREDICATE_TOKEN)
    tokens, labels = zip(*[
        (token, label) for token, label in zip(example["tokens"], example["labels"]) if token not in markers
    ])
    return list(tokens), pred_idx, list(labels)


class SemanticRoleDataset:
    """Predicate examples of a .conllup file (UD + Universal Propositions).

    span_mode: "original" (gold argument spans as annotated) or "subtree" (each argument span extended to its
        whole syntactic phrase).
    merge_multiword_tokens: replace the words of each multiword token (e.g. "zu" + "dem") by its surface form ("zum").
    """
    def __init__(self, data_filepath: str, span_mode: str = DEFAULT_SPAN_MODE, merge_multiword_tokens: bool = False):
        if span_mode not in SPAN_MODES:
            raise ValueError(f"Unknown span_mode '{span_mode}'; expected one of {SPAN_MODES}")
        self.filepath = os.path.abspath(data_filepath)
        self.span_mode = span_mode
        self.merge_multiword_tokens = merge_multiword_tokens
        self.examples = self.load_data()
        self.labels = self.get_labels()

    def load_data(self) -> list:
        logger.info(f"Loading data from {self.filepath} (span mode: {self.span_mode}, "
                    f"multiword tokens {'merged' if self.merge_multiword_tokens else 'split'})")
        sentences = self.read_conllup(self.filepath)
        examples = self.extract_predicate_examples(
            sentences=sentences,
            span_mode=self.span_mode,
            merge_multiword_tokens=self.merge_multiword_tokens,
        )
        return examples

    def get_labels(self) -> set:
        label_set = set()
        for ex in self.examples:
            label_set.update(ex["labels"])
        return label_set

    @staticmethod
    def read_conllup(path) -> list[dict]:
        """Sentences as {"words": [...], "multiword_tokens": [(first word, last word, surface form), ...]}."""
        sentences = []
        words, multiword_tokens = [], []

        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    if words:
                        sentences.append({"words": words, "multiword_tokens": multiword_tokens})
                        words, multiword_tokens = [], []
                    continue

                if line.startswith("#"):
                    continue

                cols = line.split("\t")

                # multiword tokens like "6-7 im": their words follow on lines of their own
                if "-" in cols[0]:
                    first, last = map(int, cols[0].split("-"))
                    multiword_tokens.append((first - 1, last - 1, cols[1]))
                    continue

                head = int(cols[6]) if cols[6] not in ("_", "0") else None
                words.append({
                    "token": cols[1],
                    "upos": cols[3],
                    "head": head - 1 if head is not None else None,
                    "deprel": cols[7],
                    "pred": cols[8],
                    "argheads": cols[9],
                    "argspans": cols[10],
                })

        if words:
            sentences.append({"words": words, "multiword_tokens": multiword_tokens})
        return sentences

    @staticmethod
    def extract_predicate_examples(sentences: list[dict],
                                   span_mode: str = DEFAULT_SPAN_MODE,
                                   merge_multiword_tokens: bool = False,
                                   ) -> list[dict]:
        """One example per predicate: predicate-marked tokens, one BIO label per token,
        and gold argument head indices."""
        examples = []

        for sent in sentences:
            words = sent["words"]
            tokens = [w["token"] for w in words]

            # find predicates
            for predicate_index, w in enumerate(words):
                if w["pred"] == "_":
                    continue
                arg_heads = parse_arg_heads(w["argheads"])

                spans = []
                if w["argspans"] != "_":
                    for span in w["argspans"].split("|"):
                        role, positions = span.rsplit(":", 1)
                        start, end = map(int, positions.split("-"))
                        # convert 1-based → 0-based
                        spans.append((role, start - 1, end - 1))
                if span_mode == SUBTREE_SPAN_MODE:
                    spans = subtree_spans(words, predicate_index, spans)

                labels = [NULL_SRL_TAG] * len(tokens)

                # mark predicate
                labels[predicate_index] = f"{BEGINNING_TAG}-V"

                for role, start, end in spans:
                    labels[start] = f"{BEGINNING_TAG}-{role}"
                    for j in range(start + 1, end + 1):
                        labels[j] = f"{INSIDE_TAG}-{role}"

                example_tokens, pred_idx = tokens, predicate_index
                if merge_multiword_tokens and sent["multiword_tokens"]:
                    example_tokens, labels, index_map = merge_tokens(tokens, labels, sent["multiword_tokens"])
                    pred_idx = index_map[predicate_index]
                    arg_heads = [{**arg, "head": index_map[arg["head"]]} for arg in arg_heads]

                # insert predicate markers
                marked_tokens = []
                marked_labels = []

                for idx, token in enumerate(example_tokens):
                    if idx == pred_idx:
                        marked_tokens.append(START_PREDICATE_TOKEN)
                        marked_labels.append(NULL_SRL_TAG)

                        marked_tokens.append(token)
                        marked_labels.append(labels[idx])

                        marked_tokens.append(END_PREDICATE_TOKEN)
                        marked_labels.append(NULL_SRL_TAG)
                    else:
                        marked_tokens.append(token)
                        marked_labels.append(labels[idx])

                examples.append({
                    "tokens": marked_tokens,
                    "labels": marked_labels,
                    "arg_heads": arg_heads,
                })

        return examples


class SemanticRoleLabeler:
    def __init__(self,
                 train_conllup: str,
                 validation_conllup: str,
                 test_conllup: str,
                 model_outdir: str = None,
                 base_model: str = SRL_BASE_MODEL,
                 label_all_subwords: bool = False,
                 span_mode: str = DEFAULT_SPAN_MODE,
                 merge_multiword_tokens: bool = False,
                 predicate_marking: str = DEFAULT_PREDICATE_MARKING,
                 early_stopping_patience: int = None,
                 ):
        if predicate_marking not in PREDICATE_MARKINGS:
            raise ValueError(f"Unknown predicate_marking '{predicate_marking}'; expected one of {PREDICATE_MARKINGS}")
        self.predicate_marking = predicate_marking
        self.early_stopping_patience = early_stopping_patience

        # Set model output directory (default: <DEFAULT_OUTDIR_ROOT>/<base model>)
        if model_outdir is None:
            model_outdir = default_model_outdir(base_model)
        self.outdir = self.check_outdir(model_outdir)

        # Initialize base model and tokenizer
        self.base_model_name = base_model
        logger.info("Initializing tokenizer...")
        self.tokenizer = self.init_tokenizer()
        self.labels = set()
        self.span_mode = span_mode
        self.merge_multiword_tokens = merge_multiword_tokens

        # Initialize semantic role datasets from input .conllup files
        # NB: Label set is built during this step, thus should not tokenize until after
        logger.info("Initializing input data...")
        train_set  = self.init_input_data(train_conllup)
        validation_set = self.init_input_data(validation_conllup)
        test_set = self.init_input_data(test_conllup)

        # Extract semantic role label <-> ID mappings
        logger.info(f"Semantic label set: {sorted(self.labels)}")
        self.label2id, self.id2label = self.get_label_maps()

        # Preprocess SemanticRoleDatasets: tokenization and alignment
        logger.info("Tokenizing data...")
        # Training examples are labeled per word (first sub-word token only)
        # unless label_all_subwords=True
        self.label_all_subwords = label_all_subwords
        logger.info(f"Training labels: {'all sub-word tokens' if label_all_subwords else 'first sub-word token of each word'}")
        self.train_set = self.preprocess_dataset(train_set, label_all_subwords=label_all_subwords)
        self.validation_set = self.preprocess_dataset(validation_set, label_all_subwords=False)
        self.test_set = self.preprocess_dataset(test_set, label_all_subwords=False)

        # Initialize model
        self.model = self.init_base_model()

        # Create output directory
        self.init_outdir(self.outdir)

    @staticmethod
    def check_outdir(outdir: str) -> str:
        """Return the absolute output directory; raise FileExistsError if it already exists."""
        outdir = os.path.abspath(outdir)
        if os.path.exists(outdir):
            raise FileExistsError(f"Output directory {outdir} already exists; model would be overwritten.")
        return outdir

    @staticmethod
    def init_outdir(outdir: str) -> str:
        """Create the output directory; raise FileExistsError if it already exists."""
        outdir = os.path.abspath(outdir)
        try:
            os.makedirs(outdir)
        except FileExistsError as exc:
            raise FileExistsError(f"Output directory {outdir} already exists; model would be overwritten.") from exc
        return outdir

    @ staticmethod
    def configure_logging(outdir):
        training_log = os.path.join(os.path.abspath(outdir), "train.log")
        logger.info(f"Training log: {training_log}")
        root_logger = logging.getLogger()

        # Avoid adding duplicate file handlers if train() is called multiple times
        for handler in root_logger.handlers:
            if isinstance(handler, logging.FileHandler) and handler.baseFilename == training_log:
                return

        # Remove console handlers so output is only written to the log file
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.StreamHandler):
                root_logger.removeHandler(handler)

        file_handler = logging.FileHandler(training_log, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root_logger.addHandler(file_handler)

        # Route transformers logs through the root logger (and disable its default console handler)
        hf_logging.disable_default_handler()
        hf_logging.enable_propagation()

        # Capture warnings (e.g., torch warnings) into the log file
        logging.captureWarnings(True)
        warnings.simplefilter("default")
        return training_log

    def init_tokenizer(self):
        tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        if self.predicate_marking == MARKER_PREDICATE_MARKING:
            special_tokens = {"additional_special_tokens": [START_PREDICATE_TOKEN, END_PREDICATE_TOKEN]}
            tokenizer.add_special_tokens(special_tokens)
        return tokenizer
    
    def init_input_data(self, data_filepath: str) -> SemanticRoleDataset:
        dataset = SemanticRoleDataset(
            data_filepath=data_filepath,
            span_mode=self.span_mode,
            merge_multiword_tokens=self.merge_multiword_tokens,
        )
        self.labels.update(dataset.labels)
        return dataset

    def preprocess_dataset(self, dataset: SemanticRoleDataset, label_all_subwords: bool = False) -> Dataset:
        filepath = dataset.filepath
        # Only the tokens and labels are model inputs (the gold argument heads are for evaluation)
        dataset = Dataset.from_list([
            {"tokens": example["tokens"], "labels": example["labels"]}
            for example in dataset.examples
        ])
        dataset = dataset.map(
            lambda x: self.tokenize_and_align(x, label_all_subwords=label_all_subwords),
            batched=False
        )
        n_truncated = sum(dataset["truncated"])
        if n_truncated:
            logger.warning(
                f"{n_truncated} of {len(dataset)} examples in {filepath} exceed the maximum input length "
                f"of {self.tokenizer.model_max_length} sub-word tokens and were truncated"
            )
        return dataset.remove_columns("truncated")

    def tokenize_and_align(self, example, label_all_subwords: bool = False):
        """Tokenize a (predicate-marked) example and align its word labels to the sub-word tokens.

        label_all_subwords: if False (default), only the first sub-word token of each word is labeled, and the
            other sub-word tokens and the predicate markers get -100, so that loss and metrics are per word.
            If True, every sub-word token gets the label of its word (including the predicate markers, labeled "O").

        With the segment predicate marking, the predicate markers are removed, and the predicate is marked by its
        segment (token type) IDs instead.

        The example is not padded: batches are padded to their longest example by the data collator
        (see `train`). Examples are only truncated at the tokenizer's maximum input length.
        """
        use_segments = self.predicate_marking == SEGMENT_PREDICATE_MARKING
        tokens, word_labels = example["tokens"], example["labels"]
        if use_segments:
            tokens, pred_idx, word_labels = unmark_example(example)
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
        )
        word_ids = encoding.word_ids()
        if use_segments:
            encoding["token_type_ids"] = predicate_segment_ids(word_ids, pred_idx)

        markers = {START_PREDICATE_TOKEN, END_PREDICATE_TOKEN}
        labels = []
        previous_word_id = None
        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            elif not label_all_subwords and (word_id == previous_word_id or tokens[word_id] in markers):
                labels.append(-100)
            else:
                labels.append(self.label2id[word_labels[word_id]])
            previous_word_id = word_id

        encoding["labels"] = labels

        # Truncated if the last non-blank word (blank words have no sub-word tokens) is not in the encoding
        nonblank_word_ids = [i for i, token in enumerate(tokens) if token.strip()]
        encoded_word_ids = [word_id for word_id in word_ids if word_id is not None]
        encoding["truncated"] = bool(nonblank_word_ids) and (
            not encoded_word_ids or max(encoded_word_ids) < nonblank_word_ids[-1]
        )
        return encoding

    def get_label_maps(self) -> tuple[dict, dict]:
        label_list = sorted(self.labels)
        label2id = {l: i for i, l in enumerate(label_list)}
        id2label = {i: l for l, i in label2id.items()}
        return label2id, id2label
    
    def init_base_model(self):
        logger.info(f"Loading base model <{self.base_model_name}> ...")
        model = AutoModelForTokenClassification.from_pretrained(
            self.base_model_name,
            num_labels=len(self.labels),
            id2label=self.id2label,
            label2id=self.label2id,
        )
        model.resize_token_embeddings(len(self.tokenizer))
        setattr(model.config, PREDICATE_MARKING_CONFIG_KEY, self.predicate_marking)
        if self.predicate_marking == SEGMENT_PREDICATE_MARKING:
            self.ensure_two_segments(model)
        return model

    @staticmethod
    def ensure_two_segments(model) -> None:
        """Add a second segment embedding to a model with only one, as a copy of the first."""
        embeddings = model.base_model.embeddings
        weight = embeddings.token_type_embeddings.weight.data
        if len(weight) >= 2:
            return
        embeddings.token_type_embeddings = torch.nn.Embedding.from_pretrained(weight[[0, 0]].clone(), freeze=False)
        model.config.type_vocab_size = 2

    def train(self, outdir: str = None, **kwargs):
        if outdir is None:
            outdir = self.outdir
        kwargs["disable_tqdm"] = not sys.stderr.isatty()
        training_log = self.configure_logging(outdir)
        trainer = self.init_trainer(outdir, **kwargs)
        with open(training_log, "a", encoding="utf-8", buffering=1) as logf, \
                contextlib.redirect_stdout(LineBufferedWriter(logf)), \
                contextlib.redirect_stderr(LineBufferedWriter(logf)):
            trainer.train()
            logger.info("Model training complete.")

            # Final evaluation on test set
            test_metrics = trainer.evaluate(self.test_set, metric_key_prefix="test")
            self.log_metrics(test_metrics, outdir=outdir)
            logger.info(f"Test metrics: {test_metrics}")

            # Plot training curves (loss + accuracy)
            self.plot_training_curves(trainer.state.log_history, outdir=outdir)

        # Save trained model
        trainer.save_model(outdir)
        self.tokenizer.save_pretrained(outdir)
        logger.info(f"Model saved to {outdir}")

    def init_trainer(self, outdir: str, **kwargs) -> Trainer:
        """Initialize the Hugging Face Trainer; kwargs are passed on to TrainingArguments."""
        training_args = TrainingArguments(
            output_dir=outdir,
            **kwargs
        )
        callbacks = []
        if self.early_stopping_patience is not None:
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=self.early_stopping_patience))
        return Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_set,
            eval_dataset=self.validation_set,
            # Pad each batch to its longest example
            data_collator=DataCollatorForTokenClassification(tokenizer=self.tokenizer),
            compute_metrics=self.compute_metrics,
            callbacks=callbacks,
        )

    def compute_metrics(self, eval_pred) -> dict[str, float]:
        predictions, labels = eval_pred

        true_labels = []
        true_preds = []
        for logits, label_ids in zip(predictions, labels):
            labeled = label_ids != -100
            true_labels.append([self.id2label[label_id] for label_id in label_ids[labeled]])
            true_preds.append(viterbi_decode(logits[labeled], self.id2label))

        return srl_metrics(true_labels, true_preds)

    def log_metrics(self, metrics: dict, outdir: str):
        logfile = os.path.join(outdir, "test_metrics.json")
        with open(logfile, "w") as f:
            json.dump(metrics, f, indent=4)

    def plot_training_curves(self, log_history: list[dict], outdir: str):
        train_loss = []
        train_x = []
        val_loss = []
        val_x = []
        val_acc = []
        val_acc_x = []
        train_acc = []
        train_acc_x = []

        for entry in log_history:
            if "epoch" in entry:
                x_val = entry["epoch"]
            elif "step" in entry:
                x_val = entry["step"]
            else:
                continue

            if "loss" in entry and "eval_loss" not in entry:
                train_loss.append(entry["loss"])
                train_x.append(x_val)

            if "eval_loss" in entry:
                val_loss.append(entry["eval_loss"])
                val_x.append(x_val)

            if "eval_accuracy" in entry:
                val_acc.append(entry["eval_accuracy"])
                val_acc_x.append(x_val)

            if "accuracy" in entry and "eval_accuracy" not in entry:
                train_acc.append(entry["accuracy"])
                train_acc_x.append(x_val)

        if not train_loss and not val_loss and not val_acc and not train_acc:
            logger.info("No training metrics found to plot.")
            return

        fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

        # Loss plot
        if train_loss:
            axes[0].plot(train_x, train_loss, label="train loss")
        if val_loss:
            axes[0].plot(val_x, val_loss, label="val loss")
        axes[0].set_title("Loss")
        axes[0].set_ylabel("loss")
        axes[0].legend()

        # Accuracy plot
        if train_acc:
            axes[1].plot(train_acc_x, train_acc, label="train accuracy")
        if val_acc:
            axes[1].plot(val_acc_x, val_acc, label="val accuracy")
        axes[1].set_title("Accuracy")
        axes[1].set_ylabel("accuracy")
        axes[1].set_xlabel("epoch")
        if train_acc or val_acc:
            axes[1].legend()

        fig.tight_layout()
        output_path = os.path.join(outdir, "training_curves.png")
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        logger.info(f"Plotted training curves to {output_path}")


def main(config_path: str = None, output_dir: str = None):
    # Load run config (if none is specified, defaults are used)
    config = {}
    if config_path:
        config = load_config(config_path=config_path)
        logger.info(f'Loaded model config from {config_path}')

    # Extract required arguments from run config or use defaults
    base_model_name = config.get("base_model", SRL_BASE_MODEL)
    logger.info(f"Base model: {base_model_name}")
    model_outdir = output_dir or config.get("model_outdir") or default_model_outdir(base_model_name)
    logger.info(f"Output directory: {model_outdir}")
    train_datafile = config.get("data", {}).get("train", DEFAULT_TRAIN_DATA)
    validation_datafile = config.get("data", {}).get("validation", DEFAULT_VALIDATION_DATA)
    test_datafile = config.get("data", {}).get("test", DEFAULT_TEST_DATA)
    logger.info(f"Training data: {train_datafile}")
    logger.info(f"Validation data: {validation_datafile}")
    logger.info(f"Test data: {test_datafile}")
    label_all_subwords = bool(config.get("label_all_subwords", False))
    span_mode = config.get("span_mode", DEFAULT_SPAN_MODE)
    merge_multiword_tokens = bool(config.get("merge_multiword_tokens", False))
    logger.info(f"Argument spans: {span_mode}; multiword tokens: {'merged' if merge_multiword_tokens else 'split'}")
    predicate_marking = config.get("predicate_marking", DEFAULT_PREDICATE_MARKING)
    logger.info(f"Predicate marking: {predicate_marking}")
    early_stopping_patience = config.get("early_stopping_patience")
    logger.info(f"Early stopping patience: {early_stopping_patience}")
    training_parameters = config.get("train", {})
    if training_parameters:
        logger.info(f"Loaded training parameters: {json.dumps(training_parameters, indent=4)}")

    # Initialize model with train/validation/test data
    srl_model = SemanticRoleLabeler(
        train_conllup=train_datafile,
        validation_conllup=validation_datafile,
        test_conllup=test_datafile,
        base_model=base_model_name,
        model_outdir=model_outdir,
        label_all_subwords=label_all_subwords,
        span_mode=span_mode,
        merge_multiword_tokens=merge_multiword_tokens,
        predicate_marking=predicate_marking,
        early_stopping_patience=early_stopping_patience,
    )

    # Save copy of effective training config with the model
    save_config({
        **config,
        "base_model": base_model_name,
        "data": {
            "train": train_datafile,
            "validation": validation_datafile,
            "test": test_datafile
        },
        "label_all_subwords": label_all_subwords,
        "span_mode": span_mode,
        "merge_multiword_tokens": merge_multiword_tokens,
        "predicate_marking": predicate_marking,
        "early_stopping_patience": early_stopping_patience,
        "model_outdir": model_outdir,
    }, os.path.join(srl_model.outdir, TRAIN_CONFIG_FILENAME))

    # Train model
    srl_model.train(outdir=model_outdir, **training_parameters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Fine-tunes a semantic role labeling model on CONLLU-formatted data with Universal Dependencies + Universal Propositions annotations.")
    parser.add_argument('--config', default=None, help='Path to config.yml file')
    parser.add_argument('--output-dir', default=None, help='Directory to save the trained model, tokenizer, logs, and metrics to (must not exist yet); overrides `model_outdir` in the config file (default: out/<base model>)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    main(args.config, output_dir=args.output_dir)
