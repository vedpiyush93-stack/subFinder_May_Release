"""PUL tokenizers.

A PUL sequence is a comma/pipe-separated string of CAZy family tokens
(e.g. ``GH13_4``), CAZy modules (``CBM6``), Transporter Classification IDs
(``1.B.14.6.1``), transcription-factor types and ``null`` padding.

- ``tok_comma_pipe`` is the original paper's split: ``,`` and ``|`` only.
  Keeps ``GH5_4`` as one token.
- ``tok_cpu`` also splits on ``_``, so ``GH5_4`` becomes ``GH5`` + ``4`` and
  every GH5 subfamily shares the family token ``GH5``. Transporter
  identifiers are kept whole, at all five TC levels. The December 2026 model
  (``artifacts/final_model_v3.pkl``) uses it.
- ``tok_cpu_v2`` and ``tok_cpu_tc2`` date from the May 2026 release.
  ``tok_cpu_v2`` is the tokenizer of the May 2026 model
  (``artifacts/final_model_v2.pkl``), kept so that model loads and its numbers
  reproduce. The December 2026 release uses neither.
"""
import re

_COMMA_PIPE = re.compile(r"[,|]")
_COMMA_PIPE_UNDERSCORE = re.compile(r"[,|_]")
_CAZY = re.compile(r"^(GH|PL|CE|CBM|GT|AA)[0-9]+$")


def tok_comma_pipe(s: str) -> list[str]:
    """Paper's original tokenizer — split on ',' and '|' only."""
    return [t for t in _COMMA_PIPE.split(str(s)) if t]


def tok_cpu(s: str) -> list[str]:
    """Tokenizer of the December 2026 model (``artifacts/final_model_v3.pkl``).

    Splits on ',', '|' and '_', so CAZy subfamilies share a family token.
    Transporter identifiers are kept whole, at all five TC levels.

    Example:
        "GH5_4,CBM6|null" -> ["GH5", "4", "CBM6", "null"]
    """
    return [t for t in _COMMA_PIPE_UNDERSCORE.split(str(s)) if t]


def is_cazy(tok: str) -> bool:
    """Return True iff *tok* is a CAZy family identifier (GH/PL/CE/CBM/GT/AA + digits)."""
    return bool(_CAZY.match(str(tok)))


# --- May 2026 model ------------------------------------------------------
# The two tokenizers below date from the May 2026 release. The May 2026 model
# (final_model_v2.pkl) refers to tok_cpu_v2 by name, so it must stay
# importable. The December 2026 release uses tok_cpu.
_TC_HEAD = re.compile(r"^[0-9]+\.[A-Z]\.?")


def tok_cpu_tc2(s: str) -> list[str]:
    """Tokenizer of a May 2026 experiment. Kept for provenance; no shipped
    model and no script in this repository calls it.
    """
    out = []
    for t in _COMMA_PIPE_UNDERSCORE.split(str(s)):
        if not t: continue
        if _TC_HEAD.match(t):
            parts = t.split(".")
            out.append(".".join(parts[:2]) if len(parts) >= 2 else t)
        else:
            out.append(t)
    return out


def tok_cpu_v2(s: str) -> list[str]:
    """Tokenizer of the May 2026 model, ``artifacts/final_model_v2.pkl``.

    That model refers to this function by name, so it is kept to let the model
    load and its numbers reproduce. The December 2026 model uses ``tok_cpu``.
    """
    out = []
    for t in _COMMA_PIPE_UNDERSCORE.split(str(s)):
        if not t: continue
        if _TC_HEAD.match(t):
            parts = t.split(".")
            out.append(".".join(parts[:3]) if len(parts) >= 3 else t)
            continue
        if t.isdigit():          # bare subfamily index left by the "_" split
            continue
        out.append(t)
    return out
