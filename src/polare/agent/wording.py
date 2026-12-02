"""Plain wording shared by the reliability profile and the reading-time assist.

Every message to the radiologist has two parts:

  line   one sentence of at most MAX_WORDS words with no statistics: the single fact behind
         a verdict ("Many false hot spots with implants.")
  why    a few labeled rows with the counts, shown only when the radiologist opens them

Words such as "rarely" or "often misses" come from the fixed scales below, so the same rate
always reads the same way. Rules write both parts; the LLM never changes a line.
"""

from __future__ import annotations

from polare.contracts import WhyRow

MAX_WORDS = 9
# share of marks that were on a cancer -> the word used for it
FREQUENCY = [(0.85, "nearly always"), (0.60, "usually"), (0.40, "about half the time"), (0.20, "often"),
             (0.05, "sometimes"), (0.01, "rarely"), (0.0, "almost never")]
# share of cancers a model marked -> how that reads, as a strength and as a weakness
FINDS = [(0.95, "finds nearly all"), (0.85, "finds most"), (0.0, "finds more")]
MISSES = [(0.75, "misses most"), (0.55, "often misses"), (0.40, "misses about half of"), (0.0, "misses more")]


def fit(*candidates: str) -> str:
    """The first candidate short enough to be a line. The last one is the fallback: keep it short."""
    return next((c for c in candidates if len(c.split()) <= MAX_WORDS), candidates[-1])


def frequency(rate: float) -> str:
    return next(word for floor, word in FREQUENCY if rate >= floor)


def are_cancer(rate: float) -> str:
    """'are rarely cancer', 'are cancer about half the time'."""
    word = frequency(rate)
    return f"are cancer {word}" if word.startswith("about") else f"are {word} cancer"


def finds(rate: float) -> str:
    return next(word for floor, word in FINDS if rate >= floor)


def misses(rate: float) -> str:
    """`rate` is the share found, so the share missed is 1 - rate."""
    return next(word for floor, word in MISSES if 1 - rate >= floor)


def _two_figures(x: float) -> int:
    digits = len(str(int(round(x))))
    return int(round(x, 2 - digits)) if digits > 2 else int(round(x))


def one_in(k: float, n: int) -> str:
    """A count as a natural frequency: 'about 1 in 160', 'about 3 in 4'. Empty when there is nothing to say."""
    if n == 0 or k == 0:
        return ""
    rate = k / n
    if rate < 0.225:
        return f"about 1 in {_two_figures(1 / rate):,}"
    a, b = min(((a, b) for b in (2, 3, 4, 10) for a in range(1, b + 1)), key=lambda f: (abs(f[0] / f[1] - rate), f[1]))
    if a == b:
        return "all of them" if k == n else "nearly all"
    return "about half" if (a, b) == (1, 2) else f"about {a} in {b}"


def tally(k: float, n: int, what: str = "") -> str:
    """'6 of 972 were on a cancer, about 1 in 160': the count first, then the same thing in plain terms."""
    plain = one_in(k, n)
    return f"{int(k)} of {n:,}{' ' + what if what else ''}" + (f", {plain}" if plain else "")


def sentence(text: str) -> str:
    return text[0].upper() + text[1:] + ("" if text.endswith(".") else ".")


def rows(*pairs: tuple[str, str]) -> list[WhyRow]:
    return [WhyRow(label=label, text=text) for label, text in pairs if text]
