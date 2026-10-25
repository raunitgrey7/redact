"""CRF sequence model over tokens with lexical, shape, gazetteer and context features.

The CRF complements the rules: it learns context ("Under the care of X",
"his daughter Y") that no dictionary covers, which is how it finds the
held-out names in the test split. Features are plain string keys so the
model stays small and training on the full corpus fits in a few minutes on a
laptop CPU.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import sklearn_crfsuite

from redact.lexicon import Lexicon, get_lexicon
from redact.schema import Category, Note, Span
from redact.text import Token, line_starts, shape, tokenize

LABEL_WORDS = frozenset(
    [
        "mrn",
        "uhid",
        "dob",
        "phone",
        "ph",
        "tel",
        "mobile",
        "mob",
        "email",
        "address",
        "aadhaar",
        "aadhar",
        "ssn",
        "policy",
        "member",
        "account",
        "bill",
        "reg",
        "npi",
        "dea",
        "serial",
        "sn",
        "udi",
        "vin",
        "ip",
        "url",
        "name",
        "patient",
        "pt",
        "dr",
        "age",
        "sex",
        "dated",
        "date",
        "admission",
        "admitted",
        "discharge",
        "fax",
        "contact",
        "insurance",
        "id",
        "no",
        "number",
        "hosp",
        "cr",
        "plate",
        "licence",
        "license",
        "dl",
        "portal",
        "from",
        "at",
        "by",
        "with",
        "on",
        "of",
        "in",
        "to",
        "re",
        "dear",
        "signed",
        "reported",
        "dictated",
        "transcribed",
        "referred",
        "attending",
        "consultant",
        "radiologist",
        "care",
        "under",
        "daughter",
        "son",
        "wife",
        "husband",
        "mother",
        "father",
        "brother",
        "sister",
        "kin",
        "emergency",
        "informant",
        "guardian",
        "cc",
        "exam",
        "birth",
    ]
)
MODEL_VERSION = "1"


def _base_features(tok: Token, text: str, starts: set[int], lex: Lexicon) -> dict[str, str | bool]:
    w = tok.text
    low = w.lower()
    f: dict[str, str | bool] = {
        "w": low,
        "sh": shape(w),
        "len": str(min(len(w), 12)),
        "p2": low[:2],
        "s2": low[-2:],
        "s3": low[-3:],
    }
    if len(w) > 1 and w.isupper():
        f["upper"] = True
    if w.istitle():
        f["title"] = True
    if w.isdigit():
        f["digit"] = True
        f["nd"] = str(min(len(w), 12))
        if len(w) == 4 and 1900 <= int(w) <= 2099:
            f["year"] = True
    elif not w.isalpha():
        f["punct"] = True
    if tok.start in starts:
        f["bol"] = True
    prev = text[tok.start - 1] if tok.start > 0 else "\n"
    if prev == "\n":
        f["after_nl"] = True
    elif prev in " \t":
        f["after_sp"] = True
    else:
        f["glued"] = True
    for name, words in (
        ("first", lex.known_first),
        ("last", lex.known_last),
        ("city", lex.city_names),
        ("region", lex.region_names),
        ("street", lex.street_suffixes),
        ("eponym", lex.eponym_set),
        ("drug", lex.drug_set),
        ("clin", lex.clinical_set),
        ("honor", lex.honorifics),
        ("month", lex.months),
        ("label", LABEL_WORDS),
    ):
        if low in words:
            f[name] = True
    return f


_CONTEXT_FLAGS = ("first", "last", "city", "label", "month", "honor", "street", "digit", "title", "upper")
_IDENTITY_KEYS = ("w", "p2", "s2", "s3", "first", "last", "city", "eponym", "drug", "clin")


def _anonymise(base: dict[str, str | bool]) -> dict[str, str | bool]:
    """Strip identity features so only shape and context remain (imitates an unseen name)."""
    out = {k: v for k, v in base.items() if k not in _IDENTITY_KEYS}
    out["w"] = "<unk>"
    return out


def token_features(
    tokens: list[Token], text: str, lex: Lexicon, anonymise: set[int] | None = None
) -> list[dict[str, str | bool]]:
    """Per-token feature dicts with a window of two tokens on each side.

    ``anonymise`` lists token indices whose identity features are replaced by a
    placeholder; training uses it on half of the NAME spans so the model learns
    the context of a name rather than the names in the lexicon.
    """
    starts = line_starts(text)
    base = [_base_features(t, text, starts, lex) for t in tokens]
    if anonymise:
        base = [_anonymise(b) if i in anonymise else b for i, b in enumerate(base)]
    n = len(tokens)
    out: list[dict[str, str | bool]] = []
    for i in range(n):
        f = dict(base[i])
        prev_sh = base[i - 1]["sh"] if i > 0 else "<s>"
        next_sh = base[i + 1]["sh"] if i + 1 < n else "</s>"
        f["sh3"] = f"{prev_sh}|{base[i]['sh']}|{next_sh}"
        if tokens[i].start > 0 and text[tokens[i].start - 1] == "(":
            f["paren"] = True
        for off in (-2, -1, 1, 2):
            j = i + off
            if 0 <= j < n:
                b = base[j]
                f[f"{off}:w"] = b["w"]
                f[f"{off}:sh"] = b["sh"]
                for k in _CONTEXT_FLAGS:
                    if k in b:
                        f[f"{off}:{k}"] = True
            else:
                f[f"{off}:w"] = "<pad>"
        if i > 0:
            f["bg-"] = f"{base[i - 1]['w']}|{base[i]['w']}"
        if i + 1 < n:
            f["bg+"] = f"{base[i]['w']}|{base[i + 1]['w']}"
        out.append(f)
    return out


def bio_labels(tokens: list[Token], spans: list[Span]) -> list[str]:
    """Project character spans onto tokens as B-/I-/O labels."""
    labels = ["O"] * len(tokens)
    ordered = sorted(spans)
    si = 0
    for i, tok in enumerate(tokens):
        while si < len(ordered) and ordered[si].end <= tok.start:
            si += 1
        if si < len(ordered) and ordered[si].start < tok.end and tok.start < ordered[si].end:
            prefix = "B" if tok.start <= ordered[si].start or (i > 0 and labels[i - 1] == "O") else "I"
            labels[i] = f"{prefix}-{ordered[si].category}"
    return labels


def spans_from_labels(
    tokens: list[Token], labels: list[str], marginals: list[dict[str, float]] | None, source: str
) -> list[Span]:
    """Merge B/I runs into character spans; confidence is the mean marginal of the chosen tags."""
    out: list[Span] = []
    run: list[int] = []
    cat: str | None = None
    confs: list[float] = []

    def flush() -> None:
        if run and cat is not None:
            out.append(
                Span(
                    tokens[run[0]].start, tokens[run[-1]].end, Category(cat), sum(confs) / len(confs), source
                )
            )

    for i, lab in enumerate(labels):
        if lab == "O":
            flush()
            run, cat, confs = [], None, []
            continue
        prefix, this_cat = lab.split("-", 1)
        if prefix == "B" or this_cat != cat:
            flush()
            run, cat, confs = [], this_cat, []
        run.append(i)
        confs.append(marginals[i][lab] if marginals is not None else 1.0)
    flush()
    return out


def candidates_from_marginals(
    tokens: list[Token], marginals: list[dict[str, float]], floor: float, source: str
) -> list[Span]:
    """Runs of tokens whose PHI mass (1 - P(O)) reaches ``floor``; used by strict mode."""
    out: list[Span] = []
    run: list[int] = []
    mass: dict[str, float] = {}
    phi: list[float] = []

    def flush() -> None:
        if run:
            cat = max(mass, key=mass.get)  # type: ignore[arg-type]
            out.append(
                Span(tokens[run[0]].start, tokens[run[-1]].end, Category(cat), sum(phi) / len(phi), source)
            )

    for i, m in enumerate(marginals):
        p_phi = 1.0 - m.get("O", 0.0)
        if p_phi >= floor:
            run.append(i)
            phi.append(p_phi)
            for lab, p in m.items():
                if lab != "O":
                    cat = lab.split("-", 1)[1]
                    mass[cat] = mass.get(cat, 0.0) + p
        else:
            flush()
            run, mass, phi = [], {}, []
    flush()
    return out


@dataclass(slots=True)
class TrainingInfo:
    """What the model was trained on; stored next to the weights."""

    n_notes: int
    n_tokens: int
    seconds: float
    max_iterations: int
    c1: float
    c2: float
    version: str = MODEL_VERSION


class CRFDetector:
    """Linear-chain CRF wrapper with span extraction and marginal-based candidates."""

    name = "crf"

    def __init__(
        self, model: sklearn_crfsuite.CRF, info: TrainingInfo, lexicon: Lexicon | None = None
    ) -> None:
        self.model = model
        self.info = info
        self.lex = lexicon or get_lexicon()

    def _features(self, text: str) -> tuple[list[Token], list[dict[str, str | bool]]]:
        tokens = tokenize(text)
        return tokens, token_features(tokens, text, self.lex)

    def detect(self, text: str) -> list[Span]:
        tokens, feats = self._features(text)
        if not tokens:
            return []
        labels = self.model.predict_single(feats)
        marginals = self.model.predict_marginals_single(feats)
        return spans_from_labels(tokens, labels, marginals, "crf")

    def detect_with_candidates(self, text: str, floor: float) -> list[Span]:
        """Viterbi spans plus low-confidence marginal candidates (strict mode)."""
        tokens, feats = self._features(text)
        if not tokens:
            return []
        labels = self.model.predict_single(feats)
        marginals = self.model.predict_marginals_single(feats)
        return spans_from_labels(tokens, labels, marginals, "crf") + candidates_from_marginals(
            tokens, marginals, floor, "crf:marginal"
        )

    @classmethod
    def train(
        cls,
        notes: list[Note],
        max_iterations: int = 100,
        c1: float = 0.1,
        c2: float = 0.1,
        lexicon: Lexicon | None = None,
        anonymise_fraction: float = 0.5,
        seed: int = 7,
    ) -> CRFDetector:
        """Fit on ``notes``; in ``anonymise_fraction`` of them the NAME tokens lose their identity features."""
        lex = lexicon or get_lexicon()
        rng = random.Random(seed)
        started = time.perf_counter()
        xs: list[list[dict[str, str | bool]]] = []
        ys: list[list[str]] = []
        n_tokens = 0
        for note in notes:
            tokens = tokenize(note.text)
            if not tokens:
                continue
            labels = bio_labels(tokens, note.spans)
            hide = (
                {i for i, lab in enumerate(labels) if lab.endswith("-NAME")}
                if rng.random() < anonymise_fraction
                else set()
            )
            xs.append(token_features(tokens, note.text, lex, hide))
            ys.append(labels)
            n_tokens += len(tokens)
        model = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations, all_possible_transitions=True
        )
        model.fit(xs, ys)
        info = TrainingInfo(
            len(xs), n_tokens, round(time.perf_counter() - started, 2), max_iterations, c1, c2
        )
        return cls(model, info, lex)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "info": self.info}, path, compress=3)

    @classmethod
    def load(cls, path: Path, lexicon: Lexicon | None = None) -> CRFDetector:
        payload = joblib.load(path)
        return cls(payload["model"], payload["info"], lexicon)
