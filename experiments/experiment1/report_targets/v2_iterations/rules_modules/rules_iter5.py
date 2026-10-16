#!/usr/bin/env python3
"""Deterministic sentence rules for the candidate report target ``target_gilbert_v2``.

See experiments/experiment1/report_targets/TARGET_RULES_v2.md (RULES section) for
the specification. This module is pure text processing (no model calls); the
CheXbert label-preservation decision is ``choose_sentence`` given precomputed labels.

Rule 2 (phrase-level residual removal) = ``phrase_clean``: an ordered list of regex
templates (``PHRASE_RULES``) that delete temporal/comparative phrases with
grammar-safe edits, followed by ``tidy``. Rule 1 (fragment repair) uses
``is_verbless_fragment`` and ``choose_sentence``.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_I = re.IGNORECASE

# --------------------------------------------------------------- comparison objects
_DET = r"(?:(?:the|a|an|this|that|these|those)\s+)?"
_MOD = (r"(?:(?:most\s+)?(?:recent|prior|previous|preceding|earlier|last|outside|initial|"
        r"baseline|remote|older|available|multiple|serial|several|two|three|similar|same|"
        r"immediately|yesterday's|today's|morning|evening|portable|frontal|pa|ap|lateral|"
        r"chest|upright|supine|single|dated|recently\s+performed|recently\s+obtained)\s+)*")
_NOUN = (r"(?:radiographs?|films?|stud(?:y|ies)|exams?|examinations?|x-?rays?|cxrs?|"
         r"ct(?:\s+scans?)?|ctas?|images?|ones?|views?|scans?|___)")
_TAIL_ITEM = (r"(?:\s+(?:from|of|dated|on|obtained|performed|done|taken|at|in)\s+(?:___|\d[\d/:.\-]*)"
              r"|\s+___|\s+\d[\d/:.\-]*(?:\s*(?:am|pm|a\.m\.|p\.m\.))?"
              r"|\s+(?:earlier|today|yesterday|ago|before)\b"
              r"|\s+(?:earlier\s+)?(?:the\s+)?same\s+day"
              r"|\s+(?:this|yesterday)\s+(?:morning|evening|afternoon)"
              r"|\s+(?:\d+|one|two|three|four|several|a\s+few)\s+(?:hours?|days?|weeks?|months?|years?)"
              r"(?:\s+(?:ago|earlier|prior|before))?"
              r"|\s+(?:and|through|to|-)\s+___)")
OBJ = (r"(?:" + _DET + _MOD + _NOUN + r"|" + _DET + r"(?:prior|previous|before|earlier|preceding)\b)"
       + _TAIL_ITEM + r"*")

PHRASE_RULES: List[Tuple[str, re.Pattern, str]] = [
    # whole-sentence comparison statements ("Comparison is made to ___.")
    ("comparison_only_sentence", re.compile(
        r"^\W*(?:comparison|compared)\s+(?:is\s+|was\s+)?(?:made\s+)?(?:to|with)\s+" + OBJ + r"\W*$", _I), ""),
    # "compared to/with OBJ", "in comparison with OBJ", "relative to OBJ"
    ("compared_clause", re.compile(
        r"(?:,\s*)?\b(?:as\s+|when\s+|and\s+)?(?:in\s+)?(?:compared|comparison|comparing)\s+(?:to|with)\s+"
        + OBJ + r"(?:\s*,)?", _I), " "),
    ("relative_to_clause", re.compile(
        r"(?:,\s*)?\b(?:relative\s+to|versus|vs\.?)\s+" + OBJ + r"(?:\s*,)?", _I), " "),
    # "since OBJ" (since ___ / since the prior study)
    ("since_clause", re.compile(r"(?:,\s*)?\bsince\s+" + OBJ + r"(?:\s*,)?", _I), " "),
    # [iter4] "in/over the interval"
    ("in_the_interval", re.compile(r"(?:,\s*)?\b(?:in|over|during)\s+the\s+(?:intervening\s+)?interval\b", _I), " "),
    # "(as seen) on/in/from the prior OBJ"
    ("on_prior_clause", re.compile(
        r"(?:,\s*)?\b(?:as\s+(?:seen|noted|described|demonstrated)\s+)?(?:on|in|from)\s+(?:the\s+)?"
        r"(?:most\s+recent\s+)?(?:prior|previous|preceding|earlier)\s+" + _MOD + _NOUN + _TAIL_ITEM
        + r"*(?:\s*,)?", _I), " "),
    # "similar/identical to prior (OBJ)" -> ""
    ("similar_to_prior", re.compile(
        r"(?:,\s*)?\b(?:(?:is|are|which\s+is|which\s+are)\s+)?(?:similar|identical|comparable)\s+"
        r"(?:in\s+appearance\s+)?to\s+(?:" + OBJ + r"|before)", _I), ""),
    # [iter4] "no prior studies (available) for comparison"; "... limits comparison"
    ("no_comparison_available", re.compile(
        r"(?:,\s*)?\b(?:(?:there\s+(?:are|is)\s+)|with\s+)?no\s+(?:(?:prior|previous|old|older|recent|available|"
        r"comparison|other)\s+)*(?:stud(?:y|ies)|images?|exams?|examinations?|films?|radiographs?|x-?rays?|ones?)?"
        r"\s*(?:(?:is|are)\s+)?(?:currently\s+)?(?:available\s+)?for\s+comparison\b|(?:,\s*)?\bfor\s+comparison\b", _I), " "),
    ("limits_comparison_sentence", re.compile(
        r"^[^.;]{0,80}\blimit(?:s|ed|ing)?\s+(?:the\s+)?(?:direct\s+)?comparison\b[^.;]{0,40}\W*$", _I), ""),
    # [iter1] whole-sentence resolution statements -> current-state negation
    ("resolved_sentence", re.compile(
        r"^\W*(?:the\s+|a\s+|an\s+)?([a-z][a-z\-/ ]{2,80}?)\s+(?:(?:has|have|is|are)\s+)?(?:now\s+|since\s+|"
        r"completely\s+|entirely\s+|fully\s+)?resolved\W*$", _I), "__NO_NP__"),
    ("resolution_of_sentence", re.compile(
        r"^\W*(?:there\s+has\s+been\s+)?(?:(?:complete|interval|total)\s+)*resolution\s+of\s+"
        r"(?:the\s+|a\s+|an\s+)?([a-z][a-z\-/ ]{2,80}?)\W*$", _I), "__NO_NP__"),
    ("from_obj_after_change_word", re.compile(
        r"\b(unchanged|stable|changed|different)\s+from\s+" + OBJ, _I), r"\1"),
    # "no new X" -> "no X"; "without new X" -> "without X"
    ("no_new", re.compile(
        r"\b(no|without)\s+(?:new|interval|significant\s+interval|new\s+or\s+(?:worsening|increasing|"
        r"enlarging|increased))\s+(?!change)", _I), r"\1 "),
    # [iter1] "is no longer seen" -> "is not seen"; "there is no longer X" -> "there is no X"
    ("no_longer_participle", re.compile(
        r"\bno\s+longer\s+(?=(?:well\s+)?(?:seen|visualized|visible|present|evident|identified|apparent|"
        r"appreciated|demonstrated|noted|detected|appreciable|observed|definitely)\b)", _I), "not "),
    ("no_longer_np", re.compile(r"\b(there\s+(?:is|are)\s+)no\s+longer\s+(?:any\s+)?", _I), r"\1no "),
    # [iter4] sentence-final change participle on a named finding ("Atelectasis improved.")
    ("trailing_change_participle", re.compile(
        r"^(?P<np>[^,;:]{3,90}?)\s+(?:(?:has|have)\s+)?(?:(?:minimally|slightly|mildly|somewhat|substantially|"
        r"markedly|significantly|further|also|now)\s+)?(?:improved|increased|decreased|worsened|progressed|"
        r"diminished|regressed)(?:\s+(?:slightly|somewhat|mildly|minimally|further|in\s+(?:size|extent|"
        r"severity|conspicuity)))?(?P<end>\W*)$", _I), "__TRAILING_CHANGE__"),
    # [iter1] present-perfect change predicates -> current-state predicate
    ("change_predicate", re.compile(
        r"\b(has|have)\s+(?:(?:also|again|further|now|slightly|mildly|minimally|somewhat|substantially|"
        r"markedly|significantly|considerably|dramatically|definitely|probably|likely|perhaps)\s+){0,2}"
        r"(?:improved|decreased|increased|worsened|progressed|enlarged|grown|developed|diminished|regressed|"
        r"lessened)(?:\s+(?:slightly|somewhat|mildly|minimally|substantially|markedly|significantly|"
        r"considerably|further))?(?:\s+(?:in|of)\s+(?:size|extent|severity|conspicuity|prominence|density|"
        r"volume|amount|degree|magnitude|appearance))?\b", _I), "__CHANGE_PRED__"),
    ("change_is_predicate", re.compile(
        r"\b(is|are)\s+(?:(?:also|again|slightly|mildly|minimally|somewhat|markedly|substantially|now)\s+)?"
        r"(?:(?:new|worse|worsened|improved)\b|(?:improving|worsening|increasing|decreasing|resolving)\b"
        r"(?!\s+(?:of|in)\b))"
        r"(?:\s+(?:in|of)\s+(?:size|extent|severity|appearance))?", _I), "__CHANGE_PRED__"),
    # "(there is/has been) no (significant) (interval) change (in ...)"
    ("no_change_clause", re.compile(
        r"(?:,\s*)?\b(?:there\s+(?:is|has\s+been|have\s+been)\s+|with\s+|and\s+)?no\s+(?:significant\s+|"
        r"substantial\s+|appreciable\s+|definite\s+|other\s+|major\s+|relevant\s+|gross\s+)?(?:interval\s+)?"
        r"changes?\b(?:\s+(?:in|of)\s+[^.,;]*)?", _I), " "),
    # predicate "is/are/remains (essentially) stable/unchanged (in size)"
    ("stable_predicate", re.compile(
        r"(?:\s*,)?\s*\b(?:which\s+)?(?:is|are|was|were|remains?|remained|appears?|has\s+remained|"
        r"have\s+remained|looks?|has\s+been|have\s+been)\s+(?:essentially\s+|grossly\s+|overall\s+|"
        r"otherwise\s+|relatively\s+|largely\s+|roughly\s+|again\s+|also\s+|likely\s+|probably\s+)?"
        r"(?:stable|unchanged|similar(?!\s+to\b)|not\s+(?:significantly\s+|substantially\s+)?changed|"
        r"without\s+(?:significant\s+|substantial\s+)?(?:interval\s+)?change)"
        r"(?:\s+(?:in|of)\s+(?:size|appearance|position|positioning|configuration|extent|severity|"
        r"distribution|location|alignment|caliber|contour|course|placement|degree|magnitude)"
        r"(?:\s+and\s+(?:size|appearance|position|configuration|extent|severity|distribution))?)?"
        r"(?:\s+(?:to|from)\s+(?:before|prior))?", _I), ""),
    ("not_changed_predicate", re.compile(
        r"(?:\s*,)?\s*\b(?:has|have)\s+not\s+(?:significantly\s+|substantially\s+)?changed\b", _I), ""),
    # trailing ", unchanged." / "stable." / "as before."
    ("trailing_temporal", re.compile(
        r"(?:\s*,)?\s*\b(?:essentially\s+|grossly\s+|overall\s+)?(?:unchanged|stable|similar|as\s+before|"
        r"again|without\s+(?:significant\s+)?(?:interval\s+)?change|not\s+significantly\s+changed|"
        r"as\s+previously\s+(?:seen|noted|described|demonstrated))\s*(?=[.;,!?]|$)", _I), ""),
    # [iter4] clause-final ", worse/better/larger" comparatives
    ("trailing_comma_change", re.compile(
        r",\s*(?:(?:slightly|somewhat|mildly|minimally|markedly|now)\s+)?(?:worse|better|improved|worsened|"
        r"increased|decreased|larger|smaller|improving|worsening)\s*(?=[.;!?]|$)", _I), ""),
    # prenominal "stable/unchanged X" -> "X"
    ("prenominal_stable", re.compile(
        r"\b(?:essentially\s+|grossly\s+|overall\s+|otherwise\s+|largely\s+)?(?:stable|unchanged)\s+"
        r"(?:(?:and|or)\s+)?(?=[a-z_])", _I), ""),
    # [iter1] prenominal change-direction adjectives: "new/increasing/improving X" -> "X"
    ("change_adjective", re.compile(
        r"\b(?:newly\s+(?:placed|inserted|developed|appearing|apparent|seen|noted|demonstrated|visualized)\s+|"
        r"(?:new(?:ly)?|increasing|decreasing|worsening|improving|enlarging|resolving|progressing|"
        r"developing)\s+(?!(?:of|in|and|or|since|from|to|compared)\b)(?:(?:and|or)\s+)?)(?=[a-z])", _I), ""),
    # "as before" / "as previously seen" mid-sentence
    ("as_before", re.compile(
        r"(?:,\s*)?\bas\s+(?:before|previously(?:\s+(?:seen|noted|described|demonstrated|reported))?)\b(?:\s*,)?",
        _I), " "),
    # "again (seen/noted)" -> "(seen/noted)"
    ("again", re.compile(r"(?:,\s*)?\bagain\b(?:\s*,)?", _I), " "),
    # sentence-initial "Redemonstrated X" / "Redemonstration of X" -> "X"
    ("redemonstrated_initial", re.compile(r"^\W*re-?demonstrat(?:ed|ion\s+of|es)\s+(?:the\s+|a\s+|an\s+)?", _I), ""),
    # redemonstrated -> demonstrated
    ("redemonstrate", re.compile(r"\b([Rr])e-?(demonstrat\w*)", 0), "__REDEMO__"),
    # "the previously seen/described X" -> "the X"; other "previously"
    ("previously_participle", re.compile(
        r"\bpreviously\s+(?:seen|noted|described|demonstrated|identified|reported|mentioned|visualized|"
        r"present|evident|imaged)\s+", _I), ""),
    ("previously", re.compile(r"(?:,\s*)?\bpreviously\b(?:\s*,)?", _I), " "),
    # [iter1] "prior/previous" as adjective outside comparison objects (history:
    # "prior sternotomy", "sequelae of prior granulomatous disease") -> deleted
    ("prior_adjective", re.compile(r"\b(?:prior|previous)\s+(?!to\b)(?=[a-z])", _I), ""),
    # persistence verbs -> current-state predicate
    ("persists", re.compile(r"\b(?:persists|has\s+persisted|continues\s+to\s+be\s+present)\b", _I), "is present"),
    ("persist", re.compile(r"\b(?:persist|have\s+persisted)\b", _I), "are present"),
    ("persistent_adj", re.compile(r"\b(?:persistent(?:ly)?|persisting)\s+", _I), ""),
    # "interval increase/development/placement of X" -> "X" (finding/device present now)
    ("interval_presence", re.compile(
        r"\binterval\s+(?:development|increase|worsening|progression|appearance|enlargement|placement|"
        r"accumulation|insertion|advancement|repositioning)\s+(?:in|of)\s+(?:the\s+)?"
        r"(?:(?:size|extent|amount|degree|volume)\s+of\s+(?:the\s+)?)?", _I), ""),
    # [iter4] bare clause-final "(on/from/than) prior/previous/interval"
    ("trailing_bare_prior", re.compile(
        r"(?:\s*,)?(?:\s+(?:on|from|to|than|with|vs\.?|versus|since|in|over|compared\s+(?:to|with)))?"
        r"(?:\s+the)?\s+(?:prior|previous|interval)\s*(?=[.;!?]?\s*$)", _I), ""),
    ("interval_word", re.compile(r"\binterval(?:ly)?\s+", _I), ""),
]
_STOP = {"there", "is", "are", "was", "were", "the", "a", "an", "and", "or", "of", "in", "on",
         "to", "with", "has", "have", "been", "be", "it", "this", "that", "which", "again", "as",
         "at", "from", "seen", "noted", "also", "otherwise", "overall", "now", "still", "however",
         "but", "since", "than", "when", "then", "its", "their", "both", "each", "for", "by"}
_WORD = re.compile(r"[A-Za-z0-9]+")


def _redemo(match: re.Match) -> str:
    return match.group(2) if match.group(1).islower() else match.group(2).capitalize()


def _change_pred(match: re.Match) -> str:
    # [iter4] only when the subject (text before the predicate) names a finding
    if not FINDING_RE.search(match.string[:match.start()]):
        return match.group(0)
    return "is present" if match.group(1).lower() in ("has", "is") else "are present"


_SINGULAR_S = ("sis", "ss", "us", "xis", "thorax")


def _no_np(match: re.Match) -> str:
    np_ = match.group(1).strip()
    if has_predicate(np_):  # [iter4] the NP must be a verbless noun phrase
        return match.group(0)
    first = np_.split()[0]
    if not (len(first) > 1 and first.isupper()):
        np_ = np_[0].lower() + np_[1:]
    return f"No {np_}."


def _trailing_change(match: re.Match) -> str:
    np_ = match.group("np").strip()
    if not FINDING_RE.search(np_) or has_predicate(np_):
        return match.group(0)
    last = np_.split()[-1].lower()
    plural = last.endswith("s") and not last.endswith(_SINGULAR_S)
    return f"{np_} {'are' if plural else 'is'} present{match.group('end') or '.'}"


def _apply_rule(rx: re.Pattern, repl: str, s: str) -> str:
    if repl == "__REDEMO__":
        return rx.sub(_redemo, s)
    if repl == "__CHANGE_PRED__":
        return rx.sub(_change_pred, s)
    if repl == "__NO_NP__":
        return rx.sub(_no_np, s)
    if repl == "__TRAILING_CHANGE__":
        return rx.sub(_trailing_change, s)
    return rx.sub(repl, s)


def tidy(text: str, terminal: str = ".") -> str:
    """Whitespace/punctuation repair after deletions; '' when no content word is left."""
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\s+([,;:.!?])", r"\1", t)
    t = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t)
    t = re.sub(r"[,;:]\s*(?=[.!?]|$)", "", t)
    t = re.sub(r"\(\s*\)", "", t)
    # dangling conjunction/preposition at clause end
    for _ in range(3):
        t = re.sub(r"\s*(?:,\s*)?\b(?:and|or|with|but|which|that|to|from|of|in|on|at|as|than)\s*(?=[.;!?]|$)",
                   "", t, flags=_I)
    t = re.sub(r"^\W+", "", t)
    t = re.sub(r"^(?:and|or|but|with|however)\b[,\s]*", "", t, flags=_I)
    t = re.sub(r"\s+", " ", t).strip()
    words = [w.lower() for w in _WORD.findall(t)]
    if not [w for w in words if w not in _STOP]:
        return ""
    t = t[0].upper() + t[1:]
    t = re.sub(r"[.;:,]+$", "", t)
    if t and t[-1] not in ".!?":
        t += terminal
    return t


# Rules that only delete comparison objects / temporal adverbs and never touch a
# stability predicate ("is unchanged") -- used for the conservative fallback candidate.
SAFE_RULES = {"comparison_only_sentence", "compared_clause", "relative_to_clause", "since_clause",
              "on_prior_clause", "from_obj_after_change_word", "similar_to_prior", "as_before",
              "again", "redemonstrated_initial", "redemonstrate", "previously_participle",
              "previously", "no_new", "prior_adjective", "no_longer_participle", "no_longer_np",
              "no_comparison_available", "in_the_interval", "trailing_bare_prior"}


def phrase_clean(sentence: str, only: Optional[set] = None) -> Tuple[str, List[str]]:
    """Rule 2: delete residual temporal phrases. Returns (text, names of rules applied).
    ``only`` restricts to a subset of PHRASE_RULES (e.g. SAFE_RULES)."""
    s = str(sentence or "")
    if not s.strip():
        return "", []
    terminal = "." if not s.rstrip().endswith(("?", "!")) else s.rstrip()[-1]
    applied = []
    for name, rx, repl in PHRASE_RULES:
        if only is not None and name not in only:
            continue
        new = _apply_rule(rx, repl, s)
        if new != s:
            applied.append(name)
            s = new
    if not applied:
        return sentence, []
    return tidy(s, terminal), applied


def rule_singletons(sentence: str) -> List[Tuple[str, str]]:
    """[iter1] Each PHRASE_RULE that fires on ``sentence`` applied alone (then tidy):
    candidates for the per-rule fallback of sentences whose full phrase-clean changed
    their CheXbert labels."""
    s = str(sentence or "")
    if not s.strip():
        return []
    terminal = "." if not s.rstrip().endswith(("?", "!")) else s.rstrip()[-1]
    out = []
    for name, rx, repl in PHRASE_RULES:
        new = _apply_rule(rx, repl, s)
        if new != s:
            text = tidy(new, terminal)
            if text and text != sentence:
                out.append((name, text))
    return out


# ------------------------------------------------------------------- verb test
_AUX = {"is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had", "does",
        "do", "did", "may", "might", "can", "could", "would", "should", "will", "must", "shall",
        "cannot", "isn't", "aren't"}
_NEG = {"no", "not", "without", "nor", "none", "negative", "absent"}
_PRED_ADJ = {"normal", "clear", "unremarkable", "intact", "present", "absent", "visible",
             "patent", "midline", "satisfactory", "appropriate", "adequate", "stable",
             "unchanged", "similar", "likely", "possible", "probable", "suspected", "consistent",
             "compatible", "noted", "seen", "evident", "apparent", "identified", "within",
             "limited", "suboptimal", "concerning", "suspicious", "worrisome", "excluded"}
# Unambiguous verbs only (all inflections count). Noun/verb-ambiguous words (tip, end,
# course, loop, coil, project, increase, collapse, layer, silhouette, ...) count only via
# the non-initial -ed/-ing rule in has_predicate.
_VERB_BASES = (
    "appear show demonstrate reveal suggest represent reflect indicate terminate extend overlie "
    "lie measure contain obscure abut remain persist seem occupy involve displace compress "
    "surround traverse reach resolve improve worsen develop require recommend correlate exclude "
    "consider favor identify see visualize appreciate confirm evaluate suspect obliterate deviate "
    "opacify accumulate mimic resemble protrude efface straighten preclude explain").split()
_IRREGULAR = {"seen", "shown", "lies", "lay", "lying", "lain", "made", "taken", "given", "known",
              "found", "left_verb"}
_NOMINAL_ING = {"thickening", "widening", "narrowing", "blunting", "scarring", "tethering",
                "bowing", "layering", "clouding", "crowding", "markings", "marking", "lining",
                "finding", "findings", "bleeding", "opening", "ring", "string", "thing",
                "something", "anything", "nothing", "breathing", "filling", "bulging",
                "beaking", "tenting", "ballooning", "rounding", "wiring", "kinking", "coiling",
                "looping", "pacing", "imaging", "positioning", "underlying", "overlying",
                "surrounding", "remaining", "increasing", "decreasing", "worsening", "improving",
                "enlarging", "following", "existing", "adjoining", "bridging", "airspace"}
_ADJ_PARTICIPLE = {"enlarged", "elevated", "widened", "calcified", "blunted", "dilated",
                   "increased", "decreased", "elongated", "unfolded", "rounded", "healed",
                   "collapsed", "loculated", "ill-defined", "well-defined", "defined",
                   "associated", "related", "displaced", "fixed", "flattened", "hyperinflated",
                   "hyperexpanded", "tortuous", "accentuated", "exaggerated", "elevated",
                   "attenuated", "diminished", "reduced", "improved", "worsened", "advanced",
                   "limited", "mixed", "combined", "detailed", "rotated", "named", "aerated",
                   "partially", "expanded", "inflated", "coarsened", "crowded", "engorged",
                   "distended", "herniated", "unchanged", "unremarkable", "centered", "located"}


def _verb_forms():
    forms = set()
    for b in _VERB_BASES:
        stem = b[:-1] if b.endswith("e") else b
        forms.update({b, b + "s", b + "es", b + "d", b + "ed", stem + "ed", stem + "ing", b + "ing"})
        if b.endswith("y"):
            forms.update({b[:-1] + "ies", b[:-1] + "ied"})
    return forms


_VERB_FORMS = _verb_forms()
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def has_predicate(sentence: str) -> bool:
    """Small POS lexicon: auxiliaries, negators, predicate adjectives, irregular
    participles, radiology verb inflections (not sentence-initial), and non-initial
    -ed/-ing words that are not known adjectival/nominal forms."""
    tokens = [t.lower() for t in _TOKEN.findall(str(sentence or ""))]
    for i, tok in enumerate(tokens):
        if tok in _AUX or tok in _NEG or tok in _PRED_ADJ or tok in _IRREGULAR:
            return True
        if i == 0 or tok in _NOMINAL_ING or tok in _ADJ_PARTICIPLE:
            continue
        if tok in _VERB_FORMS:
            return True
        if (len(tok) > 4 and tok.endswith("ed")) or (len(tok) > 5 and tok.endswith("ing")):
            return True
    return False


def word_count(sentence: str) -> int:
    return len(_WORD.findall(str(sentence or "")))


def is_verbless_fragment(sentence: str, max_words: int = 6) -> bool:
    return bool(sentence) and word_count(sentence) <= max_words and not has_predicate(sentence)


# --------------------------------------------------------------- label decision
POS, UNC, NEG, BLANK = 1, 3, 2, 0


# Label-specific finding vocabulary (CheXbert label order, 13 labels). An uncertain ->
# positive upgrade for label j, and an uncertain-only label counting as a current
# finding, both require LABEL_LEXICON[j] to match the text.
_ENL = r"(?:enlarg\w*|widen\w*|prominen\w*|increased\s+in\s+size)"
LABEL_LEXICON = [re.compile(p, _I) for p in [
    r"(?:mediastin\w*|cardiomediastinal|hil(?:a|ar|um))\W+(?:\w+\W+){0,4}?" + _ENL + r"|" + _ENL
    + r"\W+(?:\w+\W+){0,4}?(?:mediastin\w*|cardiomediastinal)|\bmediastinal\s+(?:mass|lymphadenopathy)",
    r"\bcardiomegaly|(?:heart|cardiac)\W+(?:\w+\W+){0,4}?" + _ENL + r"|" + _ENL
    + r"\W+(?:\w+\W+){0,3}?(?:heart|cardiac)|\bcardiomyopathy",
    r"\b(?:opacit\w*|opacific\w*|densit\w*|infiltrat\w*|haz(?:e|y|iness)|airspace|consolidat\w*|"
    r"scar\w*|fibros\w*|reticular|interstitial|markings)",
    r"\b(?:nodul\w*|mass(?:es)?|lesions?|tumou?rs?|neoplas\w*|metasta\w*|cancer|carcinoma)",
    r"\b(?:edema|congesti\w*|engorge\w*|cephaliz\w*|redistribut\w*|kerley|overload)",
    r"\bconsolidat\w*",
    r"\b(?:pneumonia|infect\w*|consolidat\w*|aspiration)",
    r"\b(?:atelecta\w*|collapse)",
    r"\b(?:pneumothora\w*|hydropneumothora\w*)",
    r"\beffusions?\b",
    r"\b(?:thicken\w*|plaques?|fibrothorax|pleural\s+(?:scar\w*|calcif\w*|disease))",
    r"\bfractur\w*",
    r"\b(?:tubes?|catheters?|lines?|wires?|leads?|pacemaker|pacer|icd|aicd|devices?|drains?|stents?|"
    r"clips?|ports?|picc|ett?|tracheostomy|valves?|hardware|sternotomy|prosthe\w*|electrodes?|"
    r"swan|cannula\w*|coils?|balloon|pump|lvad|iabp|filter)",
]]
FINDING_RE = re.compile("|".join(rx.pattern for rx in LABEL_LEXICON), _I)


def labels_ok(ref: np.ndarray, cand: np.ndarray, cand_text: str = "") -> bool:
    """Candidate keeps every non-blank status of ``ref`` (13 labels) and adds no
    positive/uncertain label that ``ref`` lacks. Exception: uncertain -> positive for
    label j is accepted when the candidate text matches LABEL_LEXICON[j] (stability
    hedge removed from an explicitly named finding)."""
    ref, cand = ref[:13], cand[:13]
    for j in range(13):
        if ref[j] == BLANK or cand[j] == ref[j]:
            if cand[j] in (POS, UNC) and ref[j] not in (POS, UNC):
                return False
            continue
        if ref[j] == UNC and cand[j] == POS and LABEL_LEXICON[j].search(cand_text or ""):
            continue
        return False
    return True


def has_finding_label(ref: np.ndarray) -> bool:
    return bool(np.any(ref[:13] != BLANK))


def _kind(ref: np.ndarray) -> str:
    pos = [j for j in range(13) if ref[j] == POS]
    unc = [j for j in range(13) if ref[j] == UNC]
    return ":pos" if pos else (":unc_only" + ("_EC" if unc == [0] else "") if unc else ":neg_only")


def adds_nothing(ref: np.ndarray, cand: np.ndarray, cand_text: str = "") -> bool:
    """Candidate only weakens statuses: every label is blank/negative, unchanged, or an
    uncertain -> positive upgrade allowed by LABEL_LEXICON (13 labels)."""
    for j in range(13):
        if cand[j] in (BLANK, NEG) or cand[j] == ref[j]:
            continue
        if ref[j] == UNC and cand[j] == POS and LABEL_LEXICON[j].search(cand_text or ""):
            continue
        return False
    return True


def has_current_finding(ref: np.ndarray, text: str = "") -> bool:
    """A current finding: positive for any of the 13 labels, or uncertain when the
    sentence names a finding (FINDING_RE). Uncertain-only labels of sentences without
    finding vocabulary ("The cardiomediastinal silhouette is unchanged.") are CheXbert's
    coding of a stability statement, not a current finding."""
    if np.any(ref[:13] == POS):
        return True
    return any(ref[j] == UNC and LABEL_LEXICON[j].search(text or "") for j in range(13))


def choose_sentence(original: str, gilbert: str, cleaned: str, template: str,
                    lab: Dict[str, np.ndarray], temporal_re: re.Pattern,
                    safe: str = "", policy: str = "conservative") -> Tuple[str, str]:
    """Rule 1 decision for one original sentence (see TARGET_RULES_v2.md).

    ``gilbert`` = GILBERT output, ``cleaned`` = phrase_clean(gilbert),
    ``template`` = phrase_clean(original), ``safe`` = phrase_clean(original, SAFE_RULES);
    ``lab`` maps text -> CheXbert sentence labels. Every kept sentence is
    label-preserving at sentence level; a sentence whose original carries a current
    finding is never lost. Returns (text or '', action).
    """
    if cleaned == original:
        return original, "unchanged"
    ref = lab[original]
    finding = has_finding_label(ref)
    current = has_current_finding(ref, original)
    n_orig = len(temporal_re.findall(original))

    def ok(text: str) -> bool:
        return bool(text) and text != original and labels_ok(ref, lab[text], text)

    def fewer_temporal(text: str) -> bool:
        return len(temporal_re.findall(text)) < n_orig

    template_ok = ok(template) and not temporal_re.search(template)

    def fallback(kind: str) -> Tuple[str, str]:
        # conservative ladder before keeping the original sentence verbatim
        for text, name in ((template, "partial_template"), (safe, "partial_safe_rules")):
            if ok(text) and fewer_temporal(text) and not is_verbless_fragment(text):
                return text, name + kind + _kind(ref)
        return original, "reverted_to_original" + kind + _kind(ref)

    if not cleaned:
        if finding and template_ok:
            return template, "restored_from_original"
        if current:
            return fallback(":dropped")
        return "", "dropped_temporal_only"
    if is_verbless_fragment(cleaned):
        if finding and template_ok and not is_verbless_fragment(template):
            return template, "fragment_repaired_from_original"
        if finding and ok(cleaned):
            return cleaned, "fragment_kept_label_preserved"
        if finding and template_ok:
            return template, "fragment_repaired_from_original"
        if current:
            return fallback(":fragment")
        return "", "fragment_dropped"
    if ok(cleaned):
        return cleaned, "edited_label_preserved"
    if template_ok:
        return template, "label_changed_repaired_from_original"
    if gilbert and gilbert != cleaned and ok(gilbert) and not is_verbless_fragment(gilbert):
        return gilbert, "gilbert_without_phrase_rules"
    if policy == "positive_only" and not np.any(ref[:13] == POS) and adds_nothing(ref, lab[cleaned], cleaned):
        # no positive finding at stake and the edit adds no positive/uncertain label:
        # accept the edit (only negative/uncertain statuses changed)
        return cleaned, "edited_nonpositive_label_change"
    return fallback(":edit")
