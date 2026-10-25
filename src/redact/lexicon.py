"""Word lists for the generator, the rules and the CRF features.

Names are partitioned into train, dev and test pools by a stable hash of the
name itself. Test notes only use test-pool names, and the detectors only see
train-pool names in their dictionaries, so the benchmark measures how the
system behaves on names it has never seen rather than how well it memorises
a list. Cities, streets, eponyms and drugs are shared across splits because
a production gazetteer would cover them too.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

SPLITS: tuple[str, ...] = ("train", "dev", "test")
ORIGINS: tuple[str, ...] = ("indian", "western")

HONORIFICS: tuple[str, ...] = (
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Miss",
    "Shri",
    "Smt",
    "Prof",
    "Kumari",
    "Master",
    "Sri",
)
MONTHS: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
MONTH_ABBREVIATIONS: tuple[str, ...] = tuple(m[:3] for m in MONTHS) + ("Sept",)
AMBIGUOUS_WORDS: frozenset[str] = frozenset(
    [
        "ward",
        "grant",
        "young",
        "long",
        "little",
        "hill",
        "park",
        "day",
        "stone",
        "bell",
        "wells",
        "price",
        "rose",
        "fox",
        "rice",
        "mason",
        "banks",
        "fields",
        "lane",
        "knight",
        "dean",
        "hunt",
        "hart",
        "west",
        "ford",
        "burns",
        "cook",
        "reed",
        "fisher",
        "carpenter",
        "marshall",
        "bishop",
        "gray",
        "grey",
        "green",
        "white",
        "black",
        "brown",
        "wood",
        "woods",
        "marsh",
        "bush",
        "hale",
        "sharp",
        "swift",
        "bright",
        "strong",
        "wise",
        "frost",
        "snow",
        "may",
        "march",
        "summers",
        "winters",
        "cole",
        "cross",
        "hall",
        "house",
        "street",
        "castle",
        "barber",
        "cook",
        "baker",
        "butler",
        "carter",
        "cooper",
        "mills",
        "miller",
        "taylor",
        "turner",
        "walker",
        "weaver",
        "wright",
        "hunter",
        "porter",
        "page",
        "bolt",
        "bond",
        "chance",
    ]
)
STREET_SUFFIXES: tuple[str, ...] = (
    "Street",
    "St",
    "Road",
    "Rd",
    "Avenue",
    "Ave",
    "Lane",
    "Ln",
    "Drive",
    "Dr",
    "Boulevard",
    "Blvd",
    "Court",
    "Ct",
    "Way",
    "Place",
    "Pl",
    "Terrace",
    "Circle",
    "Marg",
    "Nagar",
    "Vihar",
    "Enclave",
    "Colony",
    "Sector",
    "Phase",
    "Block",
    "Layout",
    "Puram",
    "Bagh",
    "Garden",
    "Extension",
    "Apartments",
    "Apartment",
    "Apt",
    "Flat",
    "Floor",
    "Tower",
    "Towers",
    "Heights",
    "Residency",
    "Society",
    "Chowk",
    "Park",
    "Hills",
    "City",
    "Farms",
)


def split_of(value: str, salt: str = "redact-v1") -> str:
    """Deterministic 60/20/20 assignment of a name to train, dev or test."""
    digest = hashlib.sha256(f"{salt}:{value.lower()}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 60:
        return "train"
    return "dev" if bucket < 80 else "test"


def _load(name: str) -> list[str]:
    text = resources.files("redact.resources").joinpath(name).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


@dataclass(frozen=True, slots=True)
class City:
    """A city with its region and the leading digits of its postal codes."""

    name: str
    region: str
    postal_prefix: str


def _load_cities(name: str) -> list[City]:
    out: list[City] = []
    for line in _load(name):
        city, region, prefix = line.split("|")
        out.append(City(city, region, prefix))
    return out


class Lexicon:
    """All word lists, plus the split-aware name pools and detector dictionaries."""

    def __init__(self) -> None:
        self.first_names: dict[str, list[str]] = {o: _load(f"first_names_{o}.txt") for o in ORIGINS}
        self.last_names: dict[str, list[str]] = {o: _load(f"last_names_{o}.txt") for o in ORIGINS}
        self.cities: dict[str, list[City]] = {o: _load_cities(f"cities_{o}.txt") for o in ORIGINS}
        self.streets: dict[str, list[str]] = {o: _load(f"streets_{o}.txt") for o in ORIGINS}
        self.eponyms: list[str] = _load("eponyms.txt")
        self.drugs: list[str] = _load("drugs.txt")
        self.hospitals: list[str] = _load("hospitals.txt")
        self.clinical_words: list[str] = _load("clinical_words.txt")
        self._first_pool = {
            s: {o: [n for n in self.first_names[o] if split_of(n) == s] for o in ORIGINS} for s in SPLITS
        }
        self._last_pool = {
            s: {o: [n for n in self.last_names[o] if split_of(n) == s] for o in ORIGINS} for s in SPLITS
        }
        # Detector dictionaries: training pool only.
        self.known_first: frozenset[str] = frozenset(
            n.lower() for o in ORIGINS for n in self._first_pool["train"][o]
        )
        self.known_last: frozenset[str] = frozenset(
            n.lower() for o in ORIGINS for n in self._last_pool["train"][o]
        )
        self.city_names: frozenset[str] = frozenset(c.name.lower() for o in ORIGINS for c in self.cities[o])
        self.region_names: frozenset[str] = frozenset(
            c.region.lower() for o in ORIGINS for c in self.cities[o]
        )
        self.street_suffixes: frozenset[str] = frozenset(s.lower() for s in STREET_SUFFIXES)
        self.eponym_set: frozenset[str] = frozenset(e.lower() for e in self.eponyms)
        self.drug_set: frozenset[str] = frozenset(d.lower() for d in self.drugs)
        self.hospital_words: frozenset[str] = frozenset(
            w.lower() for h in self.hospitals for w in h.replace("-", " ").split()
        )
        self.clinical_set: frozenset[str] = frozenset(w.lower() for w in self.clinical_words)
        self.honorifics: frozenset[str] = frozenset(h.lower() for h in HONORIFICS)
        self.months: frozenset[str] = frozenset(m.lower() for m in MONTHS + MONTH_ABBREVIATIONS)
        # Surnames that are also ordinary words in a clinical note (Ward, Grant, Young, Stone, Burns).
        self.ambiguous_surnames: frozenset[str] = frozenset(n.lower() for n in self.last_names["western"]) & (
            self.clinical_set | AMBIGUOUS_WORDS
        )

    def first_pool(self, split: str, origin: str) -> list[str]:
        return self._first_pool[split][origin]

    def last_pool(self, split: str, origin: str) -> list[str]:
        return self._last_pool[split][origin]

    def pool_sizes(self) -> dict[str, dict[str, int]]:
        return {
            s: {f"first_{o}": len(self._first_pool[s][o]) for o in ORIGINS}
            | {f"last_{o}": len(self._last_pool[s][o]) for o in ORIGINS}
            for s in SPLITS
        }


@lru_cache(maxsize=1)
def get_lexicon() -> Lexicon:
    return Lexicon()
