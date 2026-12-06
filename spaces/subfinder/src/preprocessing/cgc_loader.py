"""Parse a dbCAN-style ``cgc_standard.out`` TSV → per-CGC PUL token strings
that match the format the inference pipeline expects.

Input format
------------
Standard dbCAN ``cgc_standard.out``: 8 tab-separated columns ::

    CGC#  Gene Type  Contig ID  Protein ID  Gene Start  Gene Stop  Direction  Protein Family

One line per gene. Genes are grouped by ``(Contig ID, CGC#)``. Output is
a comma-joined annotation string per CGC, ready to feed to ``tok_cpu`` /
``CountVectorizer``.

Per-gene rules
--------------
============  ============================================================
gene_type     transformation on the ``Protein Family`` column
============  ============================================================
``null``      always emit literal ``"null"``
``TF``        replace ``+`` (multi-domain separator) with ``|`` so that
``STP``       ``tok_cpu`` later splits the domains into separate tokens
``CAZyme``    keep as-is, just strip whitespace
``TC``        keep the identifier as written, e.g. ``1.B.14.12.1``
*(other)*     keep as-is
============  ============================================================

Transporters
------------
The reader passes TC identifiers through unchanged (``tc_mode="full"``, the
default), so a locus gives the same tokens, and the same predictions, whether
it arrives as a CGC table or as a token string.
``tests/verify_input_formats_agree.py`` checks this.

``tc_mode`` also keeps two input conventions of the May 2026 model's scripts,
``"truncate"`` and ``"both"``. Nothing in the December 2026 release uses them.
``"both"`` writes every transporter twice, and a counting featurizer then
counts it twice: when it was the default, it moved predictions by up to 0.251.

Featurizer gotcha to know
-------------------------
``tok_cpu`` splits on ``,``, ``|`` and ``_``, so a subfamily index like
``GH43_34`` becomes ``[GH43, 34]``. That applies equally to the token-string
input and the CGC-parsed input, and the model learnt the convention at training
time. What matters is that the *multiset* of tokens matches: because the
featurizer counts occurrences, emitting a token twice is not harmless.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from typing import Iterable

REQUIRED_COLS = 8


def _format_tc(ann: str, tc_mode: str) -> str:
    parts = ann.split(".")
    if tc_mode == "full" or len(parts) <= 3:
        return ann
    if tc_mode == "truncate":
        return ".".join(parts[:3])
    if tc_mode == "both":
        return f"{ann}|{'.'.join(parts[:3])}"
    raise ValueError(f"tc_mode must be 'both' | 'full' | 'truncate', got {tc_mode!r}")


def _parse_line(parts: list[str], tc_mode: str) -> tuple[str, str]:
    cgc_id     = f"{parts[2]}|{parts[0]}"
    gene_type  = parts[1]
    annotation = parts[7].replace(" ", "")
    if gene_type == "null":
        annotation = "null"
    elif gene_type == "TC":
        annotation = _format_tc(annotation, tc_mode)
    elif gene_type in ("TF", "STP"):
        annotation = annotation.replace("+", "|")
    return cgc_id, annotation


def cgc_to_pul_strings(filepath: str | Path,
                        tc_mode: str = "full") -> dict[str, str]:
    """Read a cgc_standard.out file → ``{cgc_id: pul_string}``.

    Parameters
    ----------
    filepath : path to a dbCAN cgc_standard.out (tab-separated, 8 cols).
    tc_mode  : how to render TC numbers — ``"full"`` (default), ``"truncate"``,
                or ``"both"``. See module docstring.

    Returns
    -------
    dict with one key per CGC (formatted ``"<contig_id>|<CGC#>"``) and
    value = comma-joined PUL annotation string ready for ``predict()``.

    Lines with fewer than ``REQUIRED_COLS`` columns are skipped silently
    (header line + any malformed rows).
    """
    with open(filepath) as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    cgc_dict: dict[str, list[str]] = defaultdict(list)
    for line in lines[1:]:                       # skip header
        parts = line.split("\t")
        if len(parts) < REQUIRED_COLS:
            continue
        cgc_id, annotation = _parse_line(parts, tc_mode)
        cgc_dict[cgc_id].append(annotation)
    return {cid: ",".join(annots) for cid, annots in cgc_dict.items()}
