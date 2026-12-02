"""Tests of the span conventions: subtree spans and merged multiword tokens."""
import pytest

from srl.spans import merge_multiword_tokens, subtree_spans


def parse(rows: str) -> list[dict]:
    """Words from lines "form UPOS head deprel" (heads 1-based, 0 for the root), as `read_conllup` returns them."""
    words = []
    for line in rows.strip().splitlines():
        form, upos, head, deprel = line.split()
        words.append({"token": form, "upos": upos, "head": int(head) - 1 if head != "0" else None, "deprel": deprel})
    return words


def text(words: list[dict], span: tuple) -> str:
    _, start, end = span
    return " ".join(word["token"] for word in words[start:end + 1])


def extend(words: list[dict], pred: str, spans: list[tuple[str, int, int]]) -> list[str]:
    """The extended spans as text, for 1-based (role, first, last) word IDs as in UP:ARGSPANS."""
    pred_idx = [word["token"] for word in words].index(pred)
    spans = [(role, start - 1, end - 1) for role, start, end in spans]
    return [text(words, span) for span in subtree_spans(words, pred_idx, spans)]


DUCHSEN = parse("""
Duchsen NOUN 7 nsubj:pass
war AUX 7 cop
nur ADV 7 advmod
in ADP 6 case
gebückter ADJ 6 amod
Position NOUN 7 nmod
möglich ADJ 0 root
. PUNCT 7 punct
""")

# "Hier sieht man wirklich was man für seine Wohnung haben muss ." (ARGHEADS of the A1 of "sieht" is "muss")
WOHNUNG = parse("""
Hier ADV 2 advmod
sieht VERB 0 root
man PRON 2 nsubj
wirklich ADV 2 advmod
was PRON 10 obj
man PRON 10 nsubj
für ADP 9 case
seine DET 9 det:poss
Wohnung NOUN 10 obl
haben VERB 2 acl
muss AUX 10 aux
. PUNCT 2 punct
""")

# "Der gute Geist in dem Restaurant ist Madame Nelly ." (ARGHEADS of the A0 is "Nelly")
NELLY = parse("""
Der DET 3 det
gute ADJ 3 amod
Geist NOUN 8 nsubj
in ADP 6 case
dem DET 6 det
Restaurant NOUN 3 nmod
ist AUX 8 cop
Madame PROPN 0 root
Nelly PROPN 8 flat
. PUNCT 8 punct
""")

# The AM-LOC "In Hamburg - Niendorf" is listed twice, with the heads "Hamburg" and "Niendorf"
NIENDORF = parse("""
In ADP 2 case
Hamburg PROPN 13 obl
- PUNCT 4 punct
Niendorf PROPN 2 flat
ist AUX 13 aux:pass
zudem ADV 13 advmod
seit ADP 8 case
1981 NUM 13 obl
eine DET 10 det
Straße NOUN 13 nsubj:pass
nach ADP 12 case
ihm PRON 13 obl
benannt VERB 0 root
. PUNCT 13 punct
""")

ANSTRENGEND = parse("""
Physiotherapie NOUN 6 nsubj
ist AUX 6 cop
zwar ADV 6 advmod
oftmals ADV 6 advmod
auch ADV 4 advmod
anstrengend ADJ 0 root
, PUNCT 12 punct
aber CCONJ 12 cc
in ADP 11 case
dieser PRON 11 det
Umgebeung NOUN 12 obl
freut VERB 6 conj
man PRON 12 nsubj
sich PRON 12 obj
auf ADP 17 case
jede PRON 17 det
Minute NOUN 12 obl
Behandlung NOUN 17 nmod
. PUNCT 6 punct
""")

EINZIGE = parse("""
der DET 2 det
Ausblick NOUN 9 nsubj
von ADP 5 case
der DET 5 det
Terrasse NOUN 2 nmod
ist AUX 9 cop
irgendwie ADV 9 advmod
der DET 9 det
einzige ADJ 0 root
der PRON 12 nsubj
wirklich ADV 12 advmod
schön ADJ 9 acl
ist AUX 12 cop
. PUNCT 9 punct
""")

# "1935" is attached to the verb, not to "1933"
EXISTIERTE = parse("""
Ein DET 3 det
nationalsozialistisches ADJ 3 amod
Arbeitsdienstlager NOUN 4 nsubj
existierte VERB 0 root
von ADP 6 case
1933 NUM 4 obl
bis ADP 8 case
1935 NUM 4 obl
in ADP 11 case
dem DET 11 det
Ort NOUN 4 obl
. PUNCT 4 punct
""")

BSG = parse("""
Das DET 2 det
Bundessozialgericht PROPN 14 nsubj
( PUNCT 4 punct
BSG PROPN 2 appos
) PUNCT 4 punct
hat AUX 14 aux
Zweifel NOUN 14 obj
an ADP 10 case
der DET 10 det
Rechtmäßigkeit NOUN 14 obl
einer DET 13 det
gesetzlichen ADJ 13 amod
Regelung NOUN 10 nmod
geäußert VERB 0 root
. PUNCT 14 punct
""")


def test_extends_pp_and_np():
    # gold: A1 "Duchsen", AM-ADV "nur", AM-LOC "Position" (predicate "war", a copula)
    assert extend(DUCHSEN, "war", [("A1", 1, 1), ("AM-ADV", 3, 3), ("AM-LOC", 6, 6)]) == [
        "Duchsen", "nur", "in gebückter Position",
    ]


def test_starts_from_root_of_span_not_argument_head():
    """Rule 1: the root of "haben muss" is "haben", whose phrase includes "was man für seine Wohnung"."""
    assert extend(WOHNUNG, "sieht", [("AM-ADV", 4, 4), ("A1", 10, 11)]) == [
        "wirklich", "was man für seine Wohnung haben muss",
    ]


def test_predicative_of_copula_keeps_only_its_phrase():
    """Rules 1 and 2: the A0 "Madame Nelly" doesn't get the subject of the copula "ist"; the A1 is extended."""
    assert extend(NELLY, "ist", [("A1", 3, 6), ("A0", 8, 9)]) == [
        "Der gute Geist in dem Restaurant", "Madame Nelly",
    ]


def test_overlapping_arguments_count_as_one():
    """Rule 2: an argument listed twice doesn't block itself."""
    spans = [("AM-LOC", 1, 4), ("AM-LOC", 1, 4), ("AM-DIS", 6, 6), ("AM-TMP", 7, 8), ("A1", 9, 10), ("A2", 11, 12)]
    assert extend(NIENDORF, "benannt", spans) == [
        "In Hamburg - Niendorf", "In Hamburg - Niendorf", "zudem", "seit 1981", "eine Straße", "nach ihm",
    ]


def test_clausal_conjunct_not_added():
    """Rule 2: "aber … freut man sich …" is a clause of its own, conjoined to "anstrengend"."""
    spans = [("A1", 1, 1), ("AM-TMP", 4, 4), ("A2", 6, 6)]
    assert extend(ANSTRENGEND, "ist", spans) == ["Physiotherapie", "oftmals auch", "anstrengend"]


def test_nominal_conjunct_added():
    words = parse("""
    Ich PRON 2 nsubj
    danke VERB 0 root
    für ADP 4 case
    Hilfe NOUN 2 obl
    und CCONJ 6 cc
    Worte NOUN 4 conj
    """)
    assert extend(words, "danke", [("A0", 1, 1), ("A2", 3, 4)]) == ["Ich", "für Hilfe und Worte"]


def test_copula_subject_not_added_to_predicative():
    """Rule 2: "der Ausblick von der Terrasse" is the subject of "ist", not part of the predicative "der einzige"."""
    # the adverb "irgendwie" depends on the predicative in UD, so it is added (a sentence adverb, but unannotated)
    assert extend(EINZIGE, "ist", [("A1", 9, 9)]) == ["irgendwie der einzige der wirklich schön ist"]
    # with the subject annotated as an argument too
    assert extend(EINZIGE, "ist", [("A1", 1, 5), ("A2", 9, 9)]) == [
        "der Ausblick von der Terrasse", "irgendwie der einzige der wirklich schön ist",
    ]


def test_relative_clause_antecedent_keeps_only_its_phrase():
    """Rule 2: "der einzige" is the A1 of "schön" in the relative clause. It is the predicative of the main clause,
    which isn't part of the argument; the relative clause itself is blocked by its predicate."""
    # (known limitation: "irgendwie" is an adverb of the predicative, which UD doesn't tell from a degree adverb)
    assert extend(EINZIGE, "schön", [("A1", 9, 9), ("AM-ADV", 11, 11)]) == ["irgendwie der einzige", "wirklich"]


def test_definition_with_relative_clause():
    """Rule 2: in "Ein Jagdbomber ist ein Kampfflugzeug , das eingesetzt wird", the A1 of "eingesetzt" is
    "ein Kampfflugzeug", without the main clause it is the predicative of."""
    words = parse("""
    Ein DET 2 det
    Jagdbomber NOUN 5 nsubj
    ist AUX 5 cop
    ein DET 5 det
    Kampfflugzeug NOUN 0 root
    , PUNCT 8 punct
    das PRON 8 nsubj:pass
    eingesetzt VERB 5 acl:relcl
    wird AUX 8 aux:pass
    """)
    assert extend(words, "eingesetzt", [("A1", 5, 5), ("R-A1", 7, 7)]) == ["ein Kampfflugzeug", "das"]


def test_modal_predicate_keeps_phrases_inside_its_argument():
    """Rule 2 doesn't apply to words already in the original span: in "Ich wollte einen Zahnriemen reparieren ,
    den ich nicht habe", the A1 of the modal "wollte" is "einen Zahnriemen reparieren" with its object's
    relative clause; the subject of "reparieren" isn't added."""
    words = parse("""
    Ich PRON 5 nsubj
    wollte AUX 5 aux
    einen DET 4 det
    Zahnriemen NOUN 5 obj
    reparieren VERB 0 root
    , PUNCT 7 punct
    den PRON 10 obj
    ich PRON 10 nsubj
    nicht PART 10 advmod
    habe VERB 4 acl:relcl
    """)
    assert extend(words, "wollte", [("A1", 4, 5)]) == ["einen Zahnriemen reparieren , den ich nicht habe"]
    assert extend(words, "wollte", [("A0", 1, 1), ("A1", 4, 5)]) == [
        "Ich", "einen Zahnriemen reparieren , den ich nicht habe",
    ]


def test_original_span_never_shrinks():
    """Rule 3: the gold span includes "bis 1935", which is attached to the verb."""
    spans = [("A1", 1, 3), ("AM-TMP", 5, 8), ("AM-LOC", 9, 11)]
    assert extend(EXISTIERTE, "existierte", spans) == [
        "Ein nationalsozialistisches Arbeitsdienstlager", "von 1933 bis 1935", "in dem Ort",
    ]


def test_span_stays_contiguous():
    """Rule 4: only the contiguous part around the original span is added."""
    words = parse("""
    Den DET 2 det
    Hund NOUN 3 obj
    sieht VERB 0 root
    er PRON 3 nsubj
    gestern ADV 3 advmod
    nicht PART 3 advmod
    , PUNCT 8 punct
    welchen DET 3 dep
    """)
    # "welchen" depends on "sieht", not on "Hund": not added
    assert extend(words, "sieht", [("A1", 2, 2)]) == ["Den Hund"]


def test_edge_punctuation_not_added_but_brackets_kept():
    """Rule 4: the closing bracket of "( BSG" is kept, the final full stop isn't added."""
    assert extend(BSG, "geäußert", [("A0", 1, 2), ("A1", 7, 7)]) == [
        "Das Bundessozialgericht ( BSG )", "Zweifel",
    ]
    words = parse("""
    Er PRON 2 nsubj
    kam VERB 0 root
    , PUNCT 5 punct
    als SCONJ 5 mark
    regnete VERB 2 advcl
    , PUNCT 5 punct
    """)
    assert extend(words, "kam", [("A0", 1, 1), ("AM-TMP", 5, 5)]) == ["Er", "als regnete"]


def test_arguments_stay_apart():
    """An argument is not extended into another argument, even if that one is in its subtree."""
    words = parse("""
    Hund NOUN 4 nsubj
    und CCONJ 3 cc
    Katze NOUN 1 conj
    jagen VERB 0 root
    """)
    # both conjuncts annotated as separate A0s
    assert extend(words, "jagen", [("A0", 1, 1), ("A0", 3, 3)]) == ["Hund", "und Katze"]


def test_no_arguments():
    assert subtree_spans(DUCHSEN, 1, []) == []


# Multiword tokens: "Er wechselte zu dem HSV in dem Sommer" -> "Er wechselte zum HSV im Sommer"
WECHSELTE_TOKENS = ["Er", "wechselte", "zu", "dem", "HSV", "in", "dem", "Sommer"]
WECHSELTE_MWT = [(2, 3, "zum"), (5, 6, "im")]


@pytest.mark.parametrize("labels, merged", [
    # B + I: the merged token starts the span
    (["B-A0", "B-V", "B-A2", "I-A2", "I-A2", "B-AM-TMP", "I-AM-TMP", "I-AM-TMP"],
     ["B-A0", "B-V", "B-A2", "I-A2", "B-AM-TMP", "I-AM-TMP"]),
    # O + B: the preposition was outside the gold span
    (["B-A0", "B-V", "O", "B-A2", "I-A2", "O", "B-AM-TMP", "I-AM-TMP"],
     ["B-A0", "B-V", "B-A2", "I-A2", "B-AM-TMP", "I-AM-TMP"]),
    # I + I inside a span
    (["B-A0", "B-V", "B-A2", "I-A2", "I-A2", "I-A2", "I-A2", "I-A2"],
     ["B-A0", "B-V", "B-A2", "I-A2", "I-A2", "I-A2"]),
    # I + O: the gold span ends inside the contraction
    (["B-A0", "B-V", "B-A2", "I-A2", "I-A2", "I-A2", "O", "O"],
     ["B-A0", "B-V", "B-A2", "I-A2", "I-A2", "O"]),
    # O + O
    (["B-A0", "B-V", "O", "O", "O", "O", "O", "O"],
     ["B-A0", "B-V", "O", "O", "O", "O"]),
    # O + I (a span starting with an I- label): starts the span
    (["B-A0", "B-V", "O", "I-A2", "I-A2", "O", "O", "O"],
     ["B-A0", "B-V", "B-A2", "I-A2", "O", "O"]),
])
def test_merge_multiword_tokens(labels, merged):
    tokens, merged_labels, index_map = merge_multiword_tokens(WECHSELTE_TOKENS, labels, WECHSELTE_MWT)
    assert tokens == ["Er", "wechselte", "zum", "HSV", "im", "Sommer"]
    assert merged_labels == merged
    assert index_map == [0, 1, 2, 2, 3, 4, 4, 5]


def test_merge_multiword_tokens_adjacent_spans_of_same_role():
    # "zum" starts a second A1 right after the first one: still a new span
    tokens = ["A", "B", "zu", "dem", "C"]
    labels = ["B-V", "B-A1", "O", "B-A1", "I-A1"]
    _, merged, _ = merge_multiword_tokens(tokens, labels, [(2, 3, "zum")])
    assert merged == ["B-V", "B-A1", "B-A1", "I-A1"]


def test_merge_multiword_tokens_predicate_after_contraction():
    """The predicate index moves left by one word per contraction before it."""
    tokens = ["in", "dem", "Sommer", "wechselte", "er"]
    labels = ["B-AM-TMP", "I-AM-TMP", "I-AM-TMP", "B-V", "B-A0"]
    merged_tokens, merged, index_map = merge_multiword_tokens(tokens, labels, [(0, 1, "Im")])
    assert merged_tokens == ["Im", "Sommer", "wechselte", "er"]
    assert merged == ["B-AM-TMP", "I-AM-TMP", "B-V", "B-A0"]
    assert index_map[3] == 2


def test_merge_without_multiword_tokens():
    tokens, labels = ["Er", "kam"], ["B-A0", "B-V"]
    assert merge_multiword_tokens(tokens, labels, []) == (tokens, labels, [0, 1])
