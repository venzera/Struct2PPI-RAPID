"""Chain assignment and structure checks."""

from __future__ import annotations


class RapidError(Exception):
    """A complex cannot be scored with the released feature definitions."""


def parse_chains(value) -> list[str]:
    """Return partner chain IDs in the order given.

    ``A,B`` and ``['A', 'B']`` keep those IDs. A string without a comma is
    split into characters, matching the PBEE tables (``ABD`` is chains A, B, D).
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(part).strip() for part in value if str(part).strip()]
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    return list(text)
