# Semantic Role Labeling (SRL)

Predicate-conditioned semantic role labeling (SRL) of German text. Originally developed for a [German corpus study of pronouns](https://github.com/SFB1252/c07-dpron-korpus) within the [CRC 1252](https://sfb1252.uni-koeln.de/en/) at the University of Cologne (Universität zu Köln), Germany.

## Overview
This project fine-tunes a pretrained transformer for predicate-conditioned SRL on German data. Each predicate in a sentence becomes its own training example. The model predicts BIO semantic role labels (`A0`, `A1`, etc.) for arguments of the marked predicate.


## Installation
This library requires Python 3.11 or later and is best managed with [uv](https://docs.astral.sh/uv/).

As a development environment:
```bash
uv sync                                  # everything: inference, command-line interface, training, tests
uv sync --no-default-groups              # inference only
```

### Trained model
**No trained model is included in this repository**. Create a trained model directory (containing `config.json`, `model.safetensors`, `tokenizer.json`, ...) and either pass its path (or a Hugging Face Hub model ID) to `SRLModel.from_pretrained(model_path)`, or set the environment variable `SRL_MODEL_DIR` to its location, e.g.:
```bash
export SRL_MODEL_DIR=/path/to/your/pretrained/model
```
To reuse one copy of the model across several projects, keep it in a single central location, e.g. in the git-ignored `pretrained/` folder of one clone of this repository (or train it, see [Training](#training)), and point `SRL_MODEL_DIR` at it in each project.

The base model `liaad/srl-en_xlmr-base` is downloaded from the Hugging Face Hub on first use in training.

## Data
Input data consist of Universal Dependences (UD) German datasets augmented with Universal Propositions (UP) annotations in `.conllup` format. These files include sentences annotated with predicates and argument spans for each predicate.
- `PRED` column indicates whether a token is a predicate
- `ARGHEADS` column marks the head token of each argument of the predicate
- `ARGSPANS` column encodes argument spans for that predicate


For example:
```
# global.columns = ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL UP:PRED UP:ARGHEADS UP:ARGSPANS
# sent_id = train-s617
# text = Auch am nächsten Tag konnte ein anderer Mitarbeiter unsere Fragen nicht beantworten.
1	Auch	auch	ADV	ADV	_	13	advmod	_	_	_
2-3	am	_	_	_	_	_	_	_	_	_
2	an	an	ADP	APPR	_	5	case	_	_	_
3	dem	der	DET	ART	Case=Dat|Definite=Def|Gender=Masc|Number=Sing|PronType=Art	5	det	_	_	_
4	nächsten	nah	ADJ	ADJA	Case=Dat|Gender=Masc|Number=Sing	5	amod	_	_	_
5	Tag	Tag	NOUN	NN	Case=Dat|Gender=Masc|Number=Sing	13	obl	_	_	_
6	konnte	können	AUX	VMFIN	Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin	13	aux	_	_	_
7	ein	ein	DET	ART	Case=Nom|Definite=Ind|Gender=Masc|Number=Sing|PronType=Art	9	det	_	_	_
8	anderer	ander	ADJ	ADJA	Case=Nom|Gender=Masc|Number=Sing	9	amod	_	_	_
9	Mitarbeiter	Mitarbeiter	NOUN	NN	Case=Nom|Gender=Masc|Number=Sing	13	nsubj	_	_	_
10	unsere	unser	DET	PPOSAT	Case=Acc|Gender=Fem|Number=Plur|Number[psor]=Plur|Person=1|Poss=Yes|PronType=Prs	11	det:poss	_	_	_
11	Fragen	Frage	NOUN	NN	Case=Acc|Gender=Fem|Number=Plur	13	obj	_	_	_
12	nicht	nicht	PART	PTKNEG	Polarity=Neg	13	advmod	_	_	_
13	beantworten	beantworten	VERB	VVINF	VerbForm=Inf	0	root	answer.01	AM-TMP:5|AM-MOD:6|A0:9|A1:11|AM-NEG:12	AM-TMP:5-5|AM-MOD:6-6|A0:9-9|A1:10-11|AM-NEG:12-12
14	.	.	PUNCT	$.	_	13	punct	_	_	_
```

### Data Preparation
The prepared train, validation, and test datasets are saved in this repository under [`data/`](./data/): the merged UD+UP files under [`data/original/`](./data/original/), and the semi-automatically corrected files used for model training and evaluation (see [Data Correction](#data-correction)) directly under `data/`.

Source: https://github.com/UniversalPropositions/UP_German-GSD

Following instructions at the source repository, UP annotations are merged with UD datasets using:
```
python3 up2/merge_ud_up.py --input_ud=<ud_path_to_UD_German-GSD> --input_up=<up_path_to_UP_German-GSD> --output=<path_to_UD+UP_German-GSD>
```

The above command is to be run from within the cloned source repository after also cloning its dependencies and setting up the `up2` environment. See instructions in the source repository [`README`](https://github.com/UniversalPropositions/UP_German-GSD/blob/main/README.md) for details.

### Data Correction
The UP semantic labels of German-GSD are not hand-annotated: they are predictions of an SRL model trained on roles projected from English onto German translations of parallel corpora. This intermediate SRL model seems to have difficulty distinguishing agents/subjects (`A0`) and patients/objects (`A1`) in active transitive clauses where the object is fronted and appears before the subject and/or when the German nominative and accusative forms are identical (e.g. feminine, neuter, and plural NPs), e.g. *[Ihr Studium der Geschichte an der University of Florida]A1 schloss [sie]A0 1967 mit dem akademischen Grad Master of Arts ab.* In active transitive clauses of the training data, objects are labeled `A0` in 12.9% of clauses with the object first, but in only 0.4% of clauses with the subject first. Therefore, such incorrectly labeled roles of subjects and objects were semi-automatically corrected in the training/test/validation data before model training and evaluation.

## Model Inputs
Inputs are purely text tokens, with the predicate marked in one of two ways (`predicate_marking` in the training config; saved with the model):
- `markers`: special tokens `[PRED]` and `[/PRED]` immediately before and after the predicate.
- `segment`: segment embeddings (`token_type_ids`), 1 for the predicate and 0 for all other tokens, as in [Oliveira et al. (2021)](https://github.com/asofiaoliveira/srl_bert_pt), who trained the default base model this way.

No explicit UD parse features (head/deprel/pos/feats) are used as model inputs. Any syntactic information is learned implicitly by the base model from context.

### Training Examples
For each predicate in a sentence:
- Mark the predicate (see above).
- Build BIO labels from ARGSPANS (e.g., `A0`, `A1`, `AM-TMP`, etc.).
- Label the predicate token as `B-V`.

This yields one training instance per predicate with a token sequence and a BIO label sequence of the same length.

## Model
- Default base model: [`liaad/srl-en_xlmr-base`](https://huggingface.co/liaad/srl-en_xlmr-base)
- Task head: token classification with one label per token
- With `predicate_marking: markers`, special tokens are added to the tokenizer and embedding matrix is resized
- Viterbi decoding ([`decode.py`](./src/srl/decode.py)): the predicted labels are the highest-scoring valid BIO sequence, i.e. `I-A0` only follows `B-A0` or `I-A0`

### Training
- Training is performed with the [`train.py`](./src/srl/train.py) module together with an input config .yml file (e.g. [`srl_config.yml`](./configs/srl_config.yml)). Run from the repository root:
  ```bash
  uv run python -m srl.train --config configs/srl_config.yml
  ```
  The output directory is set by `model_outdir` in the config file, or on the command line with `--output-dir`. Otherwise, it defaults to `out/<base model>`. The output directory must not exist yet, so that no trained model is overwritten. Paths are relative to the working directory.
- Tokenization uses `is_split_into_words=True`. Each batch is padded to its longest example. Examples are only truncated at the tokenizer's maximum input length.
- Only the first sub-word token of each word is labeled and considered for evaluating model loss. Any subsequent sub-word tokens of a word, the predicate markers, the tokenizer's special tokens, and padding are labeled as `-100` and are ignored by the loss.
- Validation is performed after each epoch with `seqeval` metrics; with the example config, the checkpoint with the best validation F1 is kept.
- `early_stopping_patience` (config, optional): stops training once the validation F1 has not improved for this many epochs. Otherwise, all `num_train_epochs` are run.
- `span_mode` (config): `original` uses the gold argument spans as annotated; `subtree` extends each span to its whole syntactic phrase (e.g. *Position* → *in gebückter Position*), as the gold spans of the data are often partial.
- `merge_multiword_tokens` (config): merges contractions split in the data (*zu* + *dem*) back into their contracted surface form (*zum*), as spaCy tokenizes them at inference.
- The default config uses `span_mode: subtree`, `merge_multiword_tokens: true`, and `predicate_marking: segment`. The effective config is saved as `train_config.yml` in the output directory.

### Evaluation
- Exact-span metrics: accuracy, precision, recall, F1: each argument span is scored by the label of its first sub-word token. The predicate itself (`B-V`) is not counted as an argument, since it is marked in the input.
- Head-based metrics (`srl.evaluate`): a gold argument counts as found if the predicted span containing its head word has the gold role. Unlike exact spans, they don't depend on the span convention of the gold data, so they can compare models trained with different `span_mode`s.
- Test metrics are saved to `test_metrics.json` within the model output directory.
- A trained model can also be evaluated on its own, with metrics per role:
  ```bash
  uv run python -m srl.evaluate --model /path/to/model --data data/de_gsd-ud-up-test.conllup
  ```

Three base models were fine-tuned and tested on the German SRL datasets (test set; the metrics and configs of each are saved under [`results/`](./results/)):
- [`xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base): multilingual model (100 languages) pre-trained on 2.5TB of filtered CommonCrawl data.
- [`dbmdz/bert-base-german-cased`](https://huggingface.co/dbmdz/bert-base-german-cased): monolingual German BERT model pre-trained on a Wikipedia dump, the EU Bookshop corpus, Open Subtitles, CommonCrawl, ParaCrawl and News Crawl (16 GB, about 2.35 billion tokens).
- [`liaad/srl-en_xlmr-base`](https://huggingface.co/liaad/srl-en_xlmr-base): `xlm-roberta-base` model fine-tuned on the English CoNLL formatted OntoNotes v5.0 semantic role labeling data.

Trained with the default config (`span_mode: subtree`, `merge_multiword_tokens: true`, `predicate_marking: segment`; test data read the same way):

| Model                         | Accuracy   | Exact-span P | Exact-span R | Exact-span F1 | Head-based P | Head-based R | Head-based F1 |
|-------------------------------|------------|--------------|--------------|---------------|--------------|--------------|---------------|
| xlm-roberta-base              | 0.8437     | 0.7034       | 0.7866       | 0.7427        | 0.7706       | 0.8541       | 0.8102        |
| dbmdz/bert-base-german-cased  | 0.8486     | 0.7181       | 0.7854       | 0.7502        | 0.7862       | 0.8523       | 0.8179        |
| liaad/srl-en_xlmr-base        | **0.8526** | **0.7219**   | **0.7957**   | **0.7570**    | **0.7909**   | **0.8640**   | **0.8258**    |

`liaad/srl-en_xlmr-base` performs best in all test metrics and is the default base model.

### Outputs
- `train.log`: full training and evaluation logs
- `test_metrics.json`: final test evaluation metrics
- `training_curves.png`: plot of loss and accuracy curves during training
- model and tokenizer artifacts

## Inference
Trained models can annotate the semantic roles of arguments in novel input sentences.

Example usage:
```python
from srl import SRLModel

model = SRLModel.from_pretrained("/path/to/model")  # or set $SRL_MODEL_DIR
tokens = ["Der", "Hund", "jagt", "die", "Katze", "."]
model.annotate_srl(token_texts=tokens, pred_indices=[2], pretty_print=True)
```

Example output:
```
=== Predicate: jagt ===
Der                  B-A0
Hund                 I-A0
jagt                 B-V
die                  B-A1
Katze                I-A1
.                    O
```


Example usage of the command-line interface (requires a trained model, see [above](#trained-model)). Options: `--srl_model` (model directory or Hub ID; default `$SRL_MODEL_DIR`) and `--spacy_model` (default `de_core_news_lg`).

```
uv run python -m srl --text "Die Kirche, die die Dorfbewohner während des Krieges als Zufluchtsort benutzten, wurde von Mönchen im 14. Jahrhundert erbaut."

Text: Die Kirche, die die Dorfbewohner während des Krieges als Zufluchtsort benutzten, wurde von Mönchen im 14. Jahrhundert erbaut.

=== Predicate: benutzten ===
Die                  B-A1
Kirche               I-A1
,                    O
die                  B-R-A1
die                  B-A0
Dorfbewohner         I-A0
während              B-AM-TMP
des                  I-AM-TMP
Krieges              I-AM-TMP
als                  B-A2
Zufluchtsort         I-A2
benutzten            B-V
,                    O
wurde                O
von                  O
Mönchen              O
im                   O
14.                  O
Jahrhundert          O
erbaut               O
.                    O

=== Predicate: erbaut ===
Die                  B-A1
Kirche               I-A1
,                    I-A1
die                  I-A1
die                  I-A1
Dorfbewohner         O
während              O
des                  O
Krieges              O
als                  O
Zufluchtsort         O
benutzten            O
,                    O
wurde                O
von                  B-A0
Mönchen              I-A0
im                   B-AM-TMP
14.                  I-AM-TMP
Jahrhundert          I-AM-TMP
erbaut               B-V
.                    O
```

### Post-processing
The model outputs a BIO label per token for each predicate. [`postprocess.py`](./src/srl/postprocess.py) converts these into argument spans for a whole parsed document:
```python
from srl import SRLModel, postproc_srl, combine_postproc_srls

# tokens: token dicts for the whole document (keys "text", "pos", "tag", "dep"), e.g. from token_dicts_from_spacy(doc)
# sentences: {sentence index: [first token index, end token index (exclusive)]}
srls = postproc_srl(tokens, sentences, SRLModel.from_pretrained())
# {predicate token index: {"text": "jagt", "args": [{"span": [0, 1], "text": "Der Hund", "label": "A0"}, ...]}}
# "span": [first token index, last token index] (inclusive)

combined = combine_postproc_srls(srls)  # {token index: [{"pred_idx", "predicate", "srl"}, ...]} over all predicates
```

## Repository structure
* [`src/srl/`](./src/srl/)
    * [`predict.py`](./src/srl/predict.py): `SRLModel` and command-line interface.
    * [`postprocess.py`](./src/srl/postprocess.py): `postproc_srl` and `combine_postproc_srls` (BIO labels to argument spans).
    * [`train.py`](./src/srl/train.py): fine-tuning on `.conllup` data.
    * [`decode.py`](./src/srl/decode.py): Viterbi decoding of label scores into valid BIO sequences.
    * [`evaluate.py`](./src/srl/evaluate.py), [`metrics.py`](./src/srl/metrics.py): evaluation of a pre-trained model.
    * [`paths.py`](./src/srl/paths.py), [`constants.py`](./src/srl/constants.py): locating the trained model, special tokens, BIO tags, and defaults.
* [`configs/srl_config.yml`](./configs/srl_config.yml): example training configuration.
* [`data/`](./data/): combined UD+UP training, validation, and test data.
* [`results/`](./results/): configs and evaluation metrics of the trained models (without the weights).
* [`tests/`](./tests/): `pytest` test suite.
