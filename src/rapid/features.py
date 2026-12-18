"""Feature extraction for the released models.

RAPID and RAPID-ET request Voronoi tessellation. RAPID-Lite does not.
All three models use FreeSASA non-interacting surface percentages.
RAPID-ET additionally uses the Stage 7 distance descriptors.
"""

from __future__ import annotations

import time
from pathlib import Path

from rapid._nis import noninteracting_surface
from rapid._physical import compute_one
from rapid._structural import featurize
from rapid.structure import RapidError, parse_chains


MODEL_VORONOI = {
    "rapid": True,
    "rapid-lite": False,
    "rapid-et": True,
}
MODEL_PHYSICAL = {
    "rapid": False,
    "rapid-lite": False,
    "rapid-et": True,
}


def extract(pdb_path: str | Path, partner1, partner2, model: str) -> tuple[dict, dict]:
    """Return a feature dictionary and per-stage seconds.

    Raises RapidError for a missing file, an absent chain, a partner with no
    standard heavy atoms, or an empty interface. Unsupported residues and
    residues that lack backbone atoms are reported on the record and are
    excluded or scored from the atoms that are present, matching training.
    """
    model = model.lower()
    if model not in MODEL_VORONOI:
        raise RapidError(f"Unknown model '{model}'. Expected rapid, rapid-lite, or rapid-et.")
    path = Path(pdb_path)
    if not path.is_file():
        raise RapidError(f"Structure file not found: {path}")
    p1 = parse_chains(partner1)
    p2 = parse_chains(partner2)
    if not p1 or not p2:
        raise RapidError("Both binding partners need at least one chain ID.")
    overlap = sorted(set(p1) & set(p2))
    if overlap:
        raise RapidError(f"Chain(s) {','.join(overlap)} were assigned to both partners.")

    voronoi = MODEL_VORONOI[model]
    t0 = time.perf_counter()
    rec, times = featurize(path, p1, p2, voronoi=voronoi)
    present = set(rec["present_chains"])
    missing = [ch for ch in p1 + p2 if ch not in present]
    if missing:
        raise RapidError(
            f"Chain(s) {','.join(missing)} are not in {path.name}. Present chains: {rec['present_chains'] or '(none)'}."
        )
    if rec["n_residues_partner1"] == 0 or rec["n_residues_partner2"] == 0:
        raise RapidError(
            "One partner has no standard amino-acid heavy atoms after excluding unsupported residues "
            f"({rec['unsupported_residues'] or 'none'})."
        )
    empty = rec["N_total"] == 0 and (not voronoi or rec["S_total"] <= 0.0)
    if empty:
        raise RapidError("The selected partners have no intermolecular interface within the contact definitions.")

    nis, nis_times = noninteracting_surface(path, p1, p2)
    rec.update(nis)
    times.update(nis_times)
    if MODEL_PHYSICAL[model]:
        t_phys = time.perf_counter()
        phys = compute_one(path, p1, p2)
        times["t_physical_s"] = time.perf_counter() - t_phys
        if phys.get("status_geometry") not in (None, "ok"):
            raise RapidError(f"Distance descriptors failed: {phys.get('status_geometry')}")
        rec.update(phys)
    else:
        times["t_physical_s"] = 0.0
    times["t_features_s"] = time.perf_counter() - t0
    rec["partner1"] = ",".join(p1)
    rec["partner2"] = ",".join(p2)
    return rec, times
