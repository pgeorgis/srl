"""Constants and defaults for predicate-conditioned semantic role labeling (SRL)."""

# Special tokens inserted immediately before/after the predicate the model labels
START_PREDICATE_TOKEN = "[PRED]"
END_PREDICATE_TOKEN = "[/PRED]"

# Methods of marking the predicate in the model's input
MARKER_PREDICATE_MARKING = "markers"    # special tokens around the predicate
SEGMENT_PREDICATE_MARKING = "segment"   # segment (token type) ID 1 for the predicate, 0 for all other tokens
PREDICATE_MARKINGS = (
    MARKER_PREDICATE_MARKING,
    SEGMENT_PREDICATE_MARKING,
)
DEFAULT_PREDICATE_MARKING = MARKER_PREDICATE_MARKING
# Entry of a trained model's config.json with its predicate marking (models without it use the special tokens)
PREDICATE_MARKING_CONFIG_KEY = "srl_predicate_marking"

# BIO tagging scheme for argument spans, e.g. B-A0, I-A0, B-AM-TMP
BEGINNING_TAG = "B"
INSIDE_TAG = "I"
NULL_SRL_TAG = "O"  # O = outside any argument

# Core semantic arguments and labels
CORE_ARGS = ["A0", "A1", "A2"]
CORE_SR_LABELS = [
    NULL_SRL_TAG,
    f"{BEGINNING_TAG}-V",
] + [
    f"{BEGINNING_TAG}-{core_srl}" for core_srl in CORE_ARGS
] + [
    f"{INSIDE_TAG}-{core_srl}" for core_srl in CORE_ARGS
]

# Token spans
ORIGINAL_SPAN_MODE = "original"  # gold argument spans left as annotated
SUBTREE_SPAN_MODE = "subtree"  # each gold argument span extended to its whole syntactic phrase
SPAN_MODES = (
    ORIGINAL_SPAN_MODE,
    SUBTREE_SPAN_MODE,
)
DEFAULT_SPAN_MODE = ORIGINAL_SPAN_MODE

# Brackets and quotes kept at the edge of an extended span if their counterpart is inside it
BRACKET_PAIRS = (("(", ")"), ("[", "]"), ("``", "''"), ("„", "“"))

# Universal Dependencies (UD) relations of the training data used by more than one rule of the subtree span mode
SUBJECT_RELATION = "nsubj"  # nominal subject
AUXILIARY_RELATION = "aux"  # auxiliary or modal verb
COPULA_RELATION = "cop"  # copula
CONJUNCT_RELATION = "conj"  # conjunct, e.g. <Katze> in <Hund und Katze>
PARATAXIS_RELATION = "parataxis"  # clause placed side by side with another, without a conjunction
PUNCTUATION_RELATION = "punct"  # punctuation
# Relations that join a conjunct, or a clause placed side by side with another
CONJUNCT_RELATIONS = {CONJUNCT_RELATION, PARATAXIS_RELATION}

# Dependents of a clause's lexical head that belong to the clause rather than to the head's phrase (UD base relations)
CLAUSE_LEVEL_RELATIONS = {
    SUBJECT_RELATION,
    "csubj",  # clausal subject
    "expl",  # expletive, e.g. <es> in <es gibt>
    "obj",  # direct object
    "iobj",  # indirect object
    "obl",  # oblique nominal (adjunct or prepositional argument), e.g. <in Bonn>
    AUXILIARY_RELATION,
    COPULA_RELATION,
    "mark",  # subordinating conjunction, e.g. <dass>, <weil>
    CONJUNCT_RELATION,
    "cc",  # coordinating conjunction, e.g. <und>, <aber>
    PARATAXIS_RELATION,
    "ccomp",  # clausal complement, e.g. a <dass> clause as object
    "xcomp",  # clausal complement without a subject of its own, e.g. a <zu> infinitive
    "advcl",  # adverbial clause, e.g. a <weil> clause
    PUNCTUATION_RELATION,
    "discourse",  # discourse element, e.g. an interjection
    "vocative",  # vocative addressee
    "dislocated",  # dislocated element, e.g. a fronted topic taken up by a pronoun
}
# Subtypes that are clause-level although their base relation isn't
CLAUSE_LEVEL_SUBTYPES = {
    "compound:prt",  # separable verb particle, e.g. <an> in <kommt ... an>
}
# Relations of a clause's own subject, copula or auxiliary, which make a conjunct a clause of its own
CLAUSE_MARKER_RELATIONS = {SUBJECT_RELATION, COPULA_RELATION, AUXILIARY_RELATION}

# Universal POS tags of verbs, and STTS tags of participles, used to identify predicates
AUXILIARY_TAG = "AUX"  # auxiliary and modal verbs
VERB_TAGS = {
    "VERB",
    AUXILIARY_TAG,
}
# STTS tags of non-finite verbs whose auxiliary or modal head (but not a lexical verb head) is not a predicate of its own
NONFINITE_VERB_TAGS = {
    "VVPP",             # past participle, e.g. <hat ... gesehen>
    "VAPP",             # auxiliary past participle, e.g. <ist ... gewesen>
    "VMPP",             # modal past participle, e.g. <hat ... gekonnt>
    "VVINF",            # full infinitive, e.g. <würde ... sehen>
    "VAINF",            # auxiliary infinitive, e.g. <muss ... haben>, <kann ... sein>, <wird ... werden>
    "VMINF",            # modal infinitive, e.g. <hätte ... sehen können>
}

# Base model (HuggingFace Hub ID) fine-tuned for German SRL
DEFAULT_BASE_MODEL = "liaad/srl-en_xlmr-base"

# spaCy German model used by the command-line interface to preprocess text
DEFAULT_SPACY_MODEL = "de_core_news_lg"

# Training defaults (relative to the working directory the training script is run from)
DEFAULT_TRAIN_DATA = "data/de_gsd-ud-up-train.conllup"
DEFAULT_VALIDATION_DATA = "data/de_gsd-ud-up-dev.conllup"
DEFAULT_TEST_DATA = "data/de_gsd-ud-up-test.conllup"
# Parent directory of trained models if no output directory is given: <DEFAULT_OUTDIR_ROOT>/<base model>
DEFAULT_OUTDIR_ROOT = "out"

# Environment variable that may point to the directory of a trained SRL model
MODEL_DIR_ENV_VAR = "SRL_MODEL_DIR"
