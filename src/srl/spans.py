"""Argument span conventions of the UD+UP input data."""

from .constants import (BEGINNING_TAG, BRACKET_PAIRS, CLAUSE_LEVEL_RELATIONS,
                        CLAUSE_LEVEL_SUBTYPES, CLAUSE_MARKER_RELATIONS,
                        CONJUNCT_RELATIONS, INSIDE_TAG, NULL_SRL_TAG,
                        PUNCTUATION_RELATION, VERB_TAGS)


def base_relation(deprel: str) -> str:
    return deprel.split(":")[0]


def is_clause_level(deprel: str) -> bool:
    return deprel in CLAUSE_LEVEL_SUBTYPES or base_relation(deprel) in CLAUSE_LEVEL_RELATIONS


def children_of(words: list[dict]) -> dict[int, list[int]]:
    children = {}
    for i, word in enumerate(words):
        if word["head"] is not None:
            children.setdefault(word["head"], []).append(i)
    return children


def is_ancestor(words: list[dict], ancestor: int, i: int) -> bool:
    """Whether word i is in the subtree of word `ancestor` (below it)."""
    seen = set()
    while words[i]["head"] is not None and i not in seen:
        seen.add(i)
        i = words[i]["head"]
        if i == ancestor:
            return True
    return False


def is_clausal(words: list[dict], children: dict[int, list[int]], i: int) -> bool:
    """Whether word i heads a clause of its own: a verb, or a word with its own subject, copula or auxiliary."""
    return words[i]["upos"] in VERB_TAGS or any(
        base_relation(words[k]["deprel"]) in CLAUSE_MARKER_RELATIONS for k in children.get(i, [])
    )


def extend_span(words: list[dict],
                children: dict[int, list[int]],
                pred_idx: int,
                span: tuple[int, int],
                blocked: set[int],
                ) -> tuple[int, int]:
    """Extend an argument span (first, last word) to the syntactic phrase of its root(s).

    1. Start from the roots of the span (its words whose head lies outside of the span).
    2. Add their UD subtrees, without the excluded words (predicate and words of other arguments),
       without clausal conjuncts (conj/parataxis heading a clause of their own),
       and, if the predicate is in the subtree of a root, without that root's clause-level dependents:
       the root then belongs to a clause that includes the predicate (as its lexical head, if the predicate is
       a copula or auxiliary of it, or as the head that the predicate's clause modifies, e.g. a relative clause),
       and only the root's own phrase is the argument.
    3. Never drop words of the original span.
    4. Keep the span contiguous around the original span, without punctuation added at its edges
       (except a bracket or quote closing or opening one inside the span).
    """
    start, end = span
    original = set(range(start, end + 1))
    roots = [i for i in sorted(original) if words[i]["head"] not in original]
    grown = set(original)
    for root in roots:
        if root in blocked:
            continue
        restricted = is_ancestor(words, root, pred_idx)
        subtree, stack = {root}, [root]
        while stack:
            word = stack.pop()
            for child in children.get(word, []):
                deprel = words[child]["deprel"]
                if child in subtree or child in blocked:
                    continue
                # words of the original span are always part of the argument, and so are their subtrees
                if child not in original:
                    if base_relation(deprel) in CONJUNCT_RELATIONS and is_clausal(words, children, child):
                        continue
                    if restricted and word == root and is_clause_level(deprel):
                        continue
                subtree.add(child)
                stack.append(child)
        grown |= subtree
    lo, hi = start, end
    while lo - 1 in grown:
        lo -= 1
    while hi + 1 in grown:
        hi += 1
    while lo < start and words[lo]["deprel"] == PUNCTUATION_RELATION:
        lo += 1
    while hi > end and words[hi]["deprel"] == PUNCTUATION_RELATION:
        hi -= 1
    return balance_brackets(words, grown, lo, hi)


def balance_brackets(words: list[dict], grown: set[int], lo: int, hi: int) -> tuple[int, int]:
    """Keep the bracket or quote at an edge of the span that closes (or opens) one inside it, if it was added."""
    tokens = [word["token"] for word in words[lo:hi + 1]]
    for opening, closing in BRACKET_PAIRS:
        n_open, n_close = tokens.count(opening), tokens.count(closing)
        if n_open > n_close and hi + 1 in grown and words[hi + 1]["token"] == closing:
            hi += 1
        elif n_close > n_open and lo - 1 in grown and words[lo - 1]["token"] == opening:
            lo -= 1
    return lo, hi


def subtree_spans(words: list[dict], pred_idx: int, spans: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Extend each argument span of a predicate to its whole syntactic phrase."""
    children = children_of(words)
    extended = []
    for j, (role, start, end) in enumerate(spans):
        blocked = {pred_idx}
        for k, (_, other_start, other_end) in enumerate(spans):
            if k != j and (other_end < start or other_start > end):
                blocked.update(range(other_start, other_end + 1))
        extended.append((role, *extend_span(words, children, pred_idx, (start, end), blocked)))
    return extended


def merge_multiword_tokens(tokens: list[str],
                           labels: list[str],
                           multiword_tokens: list[tuple[int, int, str]],
                           ) -> tuple[list[str], list[str], list[int]]:
    """Replace the words of each multiword token (e.g. "zu" + "dem") by its surface form ("zum").

    multiword_tokens: (first word, last word, surface form), 0-based word indices.
    The merged token gets the label of its first word with a role; it starts a span (B-)
    if any of its words does, or if it begins its role's span (i.e. if the label before it is not of the same role).
    Returns the merged tokens, their labels, and for each original word the index of its merged token.
    """
    starts = {first: (last, form) for first, last, form in multiword_tokens}
    merged_tokens, merged_labels, index_map = [], [], []
    i = 0
    while i < len(tokens):
        last, form = starts.get(i, (i, tokens[i]))
        word_labels = labels[i:last + 1]
        label = next((lab for lab in word_labels if lab != NULL_SRL_TAG), NULL_SRL_TAG)
        if label != NULL_SRL_TAG:
            role = label.split("-", 1)[1]
            previous = merged_labels[-1] if merged_labels else NULL_SRL_TAG
            begins = (any(lab == f"{BEGINNING_TAG}-{role}" for lab in word_labels)
                      or previous == NULL_SRL_TAG or previous.split("-", 1)[1] != role)
            label = f"{BEGINNING_TAG if begins else INSIDE_TAG}-{role}"
        index_map.extend([len(merged_tokens)] * (last + 1 - i))
        merged_tokens.append(form)
        merged_labels.append(label)
        i = last + 1
    return merged_tokens, merged_labels, index_map
