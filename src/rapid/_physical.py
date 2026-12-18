#!/usr/bin/env python3
"""Distance-based physical descriptors.

The numerical definitions are the Stage 7 implementation, moved without a
change to cutoffs, radii, angle tests, or aggregation. Voronoi tessellation
is not used. Hydrogens are not added and coordinates are not relaxed.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from biotite.structure.io.pdb import PDBFile
from scipy.spatial import cKDTree

from rapid._chem import THREE_TO_ONE, classify_atom, classify_atomic_interaction

# Bondi radii (Å), heavy atoms only. Documented geometric radii, not a force field.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
SUBSTANTIAL_OVERLAP = 0.40  # Å beyond the sum of Bondi radii
HBOND_DIST = 3.5
INTERFACE_DIST = 4.5
RING_CUTOFF = 6.5
CATION_PI_CUTOFF = 6.0
BINS = (0.0, 3.0, 4.0, 5.5, 8.0)
BIN_NAMES = ("d0_3", "d3_4", "d4_5p5", "d5p5_8")
CHEM = [
    "opposite_charge", "like_charge", "donor_acceptor", "donor_donor",
    "acceptor_acceptor", "nonpolar_nonpolar", "polar_nonpolar", "aromatic_aromatic",
]
R0S = (3.0, 4.0, 5.0)
ANTECEDENT = {
    ("SER", "OG"): "CB", ("THR", "OG1"): "CB", ("TYR", "OH"): "CZ", ("TRP", "NE1"): "CD1",
    ("ASN", "ND2"): "CG", ("GLN", "NE2"): "CD", ("HIS", "ND1"): "CG", ("HIS", "NE2"): "CD2",
    ("LYS", "NZ"): "CE", ("ARG", "NE"): "CD", ("ARG", "NH1"): "CZ", ("ARG", "NH2"): "CZ",
    ("ASP", "OD1"): "CG", ("ASP", "OD2"): "CG", ("GLU", "OE1"): "CD", ("GLU", "OE2"): "CD",
    ("ASN", "OD1"): "CG", ("GLN", "OE1"): "CD",
}
RINGS = {
    "PHE": [("six", ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"))],
    "TYR": [("six", ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"))],
    "HIS": [("five", ("CG", "ND1", "CD2", "CE1", "NE2"))],
    "TRP": [
        ("five", ("CG", "CD1", "NE1", "CE2", "CD2")),
        ("six", ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2")),
    ],
}
DONOR_LIKE = {"DON", "DON_ACC", "POS"}
ACCEPTOR_LIKE = {"ACC", "DON_ACC", "NEG"}
FAVORABLE = {"A_donor_acceptor", "A_opposite_charge"}


def _chains(text) -> set[str]:
    """Partner chain IDs.

    A string without commas is split into characters, which is how the PBEE
    tables encode single-character chains (``ABD`` means chains A, B and D).
    Comma-separated IDs and explicit collections are also accepted.
    """
    if isinstance(text, (set, list, tuple)):
        return {str(x).strip() for x in text if str(x).strip()}
    raw = str(text).strip()
    if "," in raw:
        return {part.strip() for part in raw.split(",") if part.strip()}
    return set(raw)


def _element(atom_name: str, element: str) -> str:
    el = str(element).strip().upper()
    if el and el != "NONE":
        return el
    letters = "".join(ch for ch in str(atom_name) if ch.isalpha())
    return letters[:1].upper()


def _rings_for_residue(res_name: str, atom_index: dict[str, int], coords: np.ndarray):
    rings = []
    for _label, names in RINGS.get(res_name, []):
        idx = [atom_index[n] for n in names if n in atom_index]
        if len(idx) < 3:
            continue
        pts = coords[idx]
        center = pts.mean(axis=0)
        _, _, vh = np.linalg.svd(pts - center, full_matrices=False)
        rings.append((center, vh[-1]))
    return rings


def compute_one(pdb_path: Path, partner1: str, partner2: str) -> dict:
    t_parse = time.perf_counter()
    atoms = PDBFile.read(str(pdb_path)).get_structure(model=1)
    p1, p2 = _chains(partner1), _chains(partner2)
    standard = np.isin(atoms.res_name, list(THREE_TO_ONE))
    heavy = atoms.element != "H"
    keep = standard & heavy & (~atoms.hetero)
    prot = atoms[keep]
    hydrogens = atoms[standard & (atoms.element == "H") & (~atoms.hetero)]
    t_parse = time.perf_counter() - t_parse

    rec = {"t_parse_s": t_parse, "n_explicit_H": int(len(hydrogens))}
    for cls in CHEM:
        for bname in BIN_NAMES:
            rec[f"n_{cls}_{bname}"] = 0
        rec[f"min_d_{cls}"] = np.nan
        rec[f"sum_d_{cls}"] = 0.0
        rec[f"n_d_{cls}"] = 0
        for r0 in R0S:
            rec[f"wexp_{int(r0)}_{cls}"] = 0.0
            rec[f"wgauss_{int(r0)}_{cls}"] = 0.0
    for key in (
        "n_overlap", "n_substantial_overlap", "sum_overlap", "max_overlap", "sum_sq_overlap",
        "n_favorable_close", "n_unfavorable_overlap",
        "n_hb_candidate", "n_hb_compatible", "sum_hb_dist", "w_hb_dist", "w_hb_geom", "n_hb_explicit",
        "n_interface_polar", "n_unsatisfied_polar",
        "n_aromatic_residue_pairs", "n_parallel_rings", "n_tshape_rings", "sum_ring_dist", "n_cation_pi",
        "sum_gap", "sum_sq_gap", "n_gap", "n_gap_lt35",
    ):
        rec[key] = 0.0

    if len(prot) == 0:
        return rec

    chain = prot.chain_id.astype(str)
    side1 = np.isin(chain, list(p1))
    side2 = np.isin(chain, list(p2))
    if not side1.any() or not side2.any():
        rec["status_geometry"] = "missing_partner"
        return rec

    coords = prot.coord.astype(float)
    names = prot.atom_name.astype(str)
    resn = prot.res_name.astype(str)
    resi = prot.res_id.astype(int)
    el = np.array([_element(a, e) for a, e in zip(names, prot.element.astype(str))])
    cterm = set()
    for ch, ri, nm in zip(chain, resi, names):
        if nm.strip() == "OXT":
            cterm.add((ch, int(ri)))
    classes = np.array([
        classify_atom(rn, nm.strip(), (ch, int(ri)) in cterm)
        for rn, nm, ch, ri in zip(resn, names, chain, resi)
    ])

    # Antecedent coordinate for each atom, if identifiable.
    # Keyed by (chain, resi, atom name) within each partner later; build a global map.
    atom_lookup = {}
    for i, (ch, ri, nm) in enumerate(zip(chain, resi, names)):
        atom_lookup[(ch, int(ri), nm.strip())] = i
    antecedent = np.full(len(prot), -1, dtype=int)
    for i, (ch, ri, rn, nm) in enumerate(zip(chain, resi, resn, names)):
        nm = nm.strip()
        if nm == "N" and rn != "PRO":
            j = atom_lookup.get((ch, int(ri) - 1, "C"))
            if j is not None:
                antecedent[i] = j
        elif nm == "O":
            j = atom_lookup.get((ch, int(ri), "C"))
            if j is not None:
                antecedent[i] = j
        else:
            ante_name = ANTECEDENT.get((rn, nm))
            if ante_name:
                j = atom_lookup.get((ch, int(ri), ante_name))
                if j is not None:
                    antecedent[i] = j

    # Explicit hydrogens attached to donors, if the file contains any.
    h_coord = {}
    if len(hydrogens):
        htree = cKDTree(hydrogens.coord.astype(float))
        donor_idx = np.where(np.isin(classes, list(DONOR_LIKE)))[0]
        if len(donor_idx):
            hits = htree.query_ball_point(coords[donor_idx], r=1.15)
            hcoords = hydrogens.coord.astype(float)
            for di, neigh in zip(donor_idx, hits):
                if neigh:
                    h_coord[int(di)] = hcoords[neigh[0]]

    t_search = time.perf_counter()
    tree2 = cKDTree(coords[side2])
    pairs = tree2.query_ball_point(coords[side1], r=8.0)
    idx1 = np.where(side1)[0]
    idx2 = np.where(side2)[0]
    t_search = time.perf_counter() - t_search
    rec["t_neighbor_s"] = t_search

    iface_res = set()
    polar_interface = set()
    polar_satisfied = set()
    aromatic_residue_pairs = set()
    ring_cache = {}

    def rings_of(atom_i: int):
        key = (chain[atom_i], int(resi[atom_i]), resn[atom_i])
        if key not in ring_cache:
            local = {}
            # all atoms of this residue
            for j, (ch, ri, nm) in enumerate(zip(chain, resi, names)):
                if ch == key[0] and int(ri) == key[1]:
                    local[nm.strip()] = j
            ring_cache[key] = _rings_for_residue(key[2], local, coords)
        return ring_cache[key]

    t_acc = time.perf_counter()
    for a_local, neigh in enumerate(pairs):
        i = int(idx1[a_local])
        if not neigh:
            continue
        for b_local in neigh:
            j = int(idx2[b_local])
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d <= 0.0 or d > 8.0:
                continue
            inter = classify_atomic_interaction(classes[i], classes[j]).replace("A_", "", 1)
            # distance chemistry
            if d < 3.0:
                rec[f"n_{inter}_d0_3"] += 1
            elif d < 4.0:
                rec[f"n_{inter}_d3_4"] += 1
            elif d < 5.5:
                rec[f"n_{inter}_d4_5p5"] += 1
            else:
                rec[f"n_{inter}_d5p5_8"] += 1
            rec[f"n_d_{inter}"] += 1
            rec[f"sum_d_{inter}"] += d
            prev = rec[f"min_d_{inter}"]
            rec[f"min_d_{inter}"] = d if not np.isfinite(prev) else min(prev, d)
            for r0 in R0S:
                rec[f"wexp_{int(r0)}_{inter}"] += float(np.exp(-d / r0))
                rec[f"wgauss_{int(r0)}_{inter}"] += float(np.exp(-(d / r0) ** 2))
            # steric
            ri = VDW.get(el[i], 1.70)
            rj = VDW.get(el[j], 1.70)
            overlap = ri + rj - d
            if overlap > 0.0:
                rec["n_overlap"] += 1
                rec["sum_overlap"] += overlap
                rec["sum_sq_overlap"] += overlap ** 2
                rec["max_overlap"] = max(rec["max_overlap"], overlap)
                if overlap > SUBSTANTIAL_OVERLAP:
                    rec["n_substantial_overlap"] += 1
                    if inter not in ("donor_acceptor", "opposite_charge"):
                        rec["n_unfavorable_overlap"] += 1
                if inter in ("donor_acceptor", "opposite_charge"):
                    rec["n_favorable_close"] += 1
            if d < 5.5:
                iface_res.add((chain[i], int(resi[i])))
                iface_res.add((chain[j], int(resi[j])))
                rec["n_gap"] += 1
                rec["sum_gap"] += d
                rec["sum_sq_gap"] += d * d
                if d < 3.5:
                    rec["n_gap_lt35"] += 1
            # hydrogen-bond geometry
            compatible = False
            donor_acc = (classes[i] in DONOR_LIKE and classes[j] in ACCEPTOR_LIKE) or (
                classes[j] in DONOR_LIKE and classes[i] in ACCEPTOR_LIKE
            )
            if donor_acc and d <= HBOND_DIST and inter != "like_charge":
                rec["n_hb_candidate"] += 1
                rec["sum_hb_dist"] += d
                rec["w_hb_dist"] += float(np.exp(-d / HBOND_DIST))
                # Angle at the donor-like atom when an antecedent exists.
                if classes[i] in DONOR_LIKE and classes[j] in ACCEPTOR_LIKE:
                    donor, acceptor = i, j
                elif classes[j] in DONOR_LIKE and classes[i] in ACCEPTOR_LIKE:
                    donor, acceptor = j, i
                else:
                    donor = acceptor = -1
                compatible = False
                if donor >= 0 and antecedent[donor] >= 0:
                    v1 = coords[antecedent[donor]] - coords[donor]
                    v2 = coords[acceptor] - coords[donor]
                    n1 = np.linalg.norm(v1)
                    n2 = np.linalg.norm(v2)
                    if n1 > 1e-6 and n2 > 1e-6:
                        cosang = float(np.dot(v1, v2) / (n1 * n2))
                        angle = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                        compatible = angle >= 90.0
                if donor in h_coord:
                    hxyz = h_coord[donor]
                    v1 = coords[donor] - hxyz
                    v2 = coords[acceptor] - hxyz
                    n1 = np.linalg.norm(v1)
                    n2 = np.linalg.norm(v2)
                    if n1 > 1e-6 and n2 > 1e-6 and n2 <= 2.5:
                        cosang = float(np.dot(v1, v2) / (n1 * n2))
                        angle = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                        if angle >= 120.0:
                            rec["n_hb_explicit"] += 1
                            compatible = True
                if compatible:
                    rec["n_hb_compatible"] += 1
                    rec["w_hb_geom"] += float(np.exp(-d / HBOND_DIST))
            if d < INTERFACE_DIST and classes[i] in (DONOR_LIKE | ACCEPTOR_LIKE):
                polar_interface.add(i)
                if donor_acc and d <= HBOND_DIST and compatible:
                    polar_satisfied.add(i)
            if d < INTERFACE_DIST and classes[j] in (DONOR_LIKE | ACCEPTOR_LIKE):
                polar_interface.add(j)
                if donor_acc and d <= HBOND_DIST and compatible:
                    polar_satisfied.add(j)
    # Intramolecular satisfaction for interface polar atoms is approximated by a second
    # same-side neighbor check only for atoms not already satisfied intermolecularly.
    # A same-residue or same-chain partner within 3.5 Å with a compatible angle counts.
    unsatisfied_candidates = [i for i in polar_interface if i not in polar_satisfied]
    if unsatisfied_candidates:
        tree_all = cKDTree(coords)
        for i in unsatisfied_candidates:
            neigh = tree_all.query_ball_point(coords[i], r=HBOND_DIST)
            for j in neigh:
                if j == i or chain[j] != chain[i]:
                    continue
                if classes[j] not in (DONOR_LIKE | ACCEPTOR_LIKE):
                    continue
                complementary = (
                    (classes[i] in DONOR_LIKE and classes[j] in ACCEPTOR_LIKE)
                    or (classes[i] in ACCEPTOR_LIKE and classes[j] in DONOR_LIKE)
                )
                if not complementary:
                    continue
                if antecedent[i] < 0:
                    continue
                v1 = coords[antecedent[i]] - coords[i]
                v2 = coords[j] - coords[i]
                n1 = np.linalg.norm(v1)
                n2 = np.linalg.norm(v2)
                if n1 < 1e-6 or n2 < 1e-6:
                    continue
                angle = np.degrees(np.arccos(np.clip(float(np.dot(v1, v2) / (n1 * n2)), -1, 1)))
                if angle >= 90.0:
                    polar_satisfied.add(i)
                    break

    rec["n_interface_polar"] = float(len(polar_interface))
    rec["n_unsatisfied_polar"] = float(len(polar_interface - polar_satisfied))

    # Aromatic geometry: residue pairs that already have a heavy-atom contact under 8 Å.
    seen_residues = set()
    for a_local, neigh in enumerate(pairs):
        if not neigh:
            continue
        i = int(idx1[a_local])
        key_i = (chain[i], int(resi[i]), resn[i])
        if key_i in seen_residues or key_i[2] not in RINGS:
            continue
        rings_i = rings_of(i)
        if not rings_i:
            continue
        partner_residues = {}
        for b_local in neigh:
            j = int(idx2[b_local])
            key_j = (chain[j], int(resi[j]), resn[j])
            if key_j[2] in RINGS or classes[j] == "POS":
                partner_residues.setdefault(key_j, j)
        for key_j, j in partner_residues.items():
            if key_j[2] in RINGS:
                rings_j = rings_of(j)
                best = None
                for c1, n1 in rings_i:
                    for c2, n2 in rings_j:
                        dist = float(np.linalg.norm(c1 - c2))
                        if best is None or dist < best[0]:
                            cosn = abs(float(np.dot(n1, n2)))
                            angle = np.degrees(np.arccos(np.clip(cosn, -1, 1)))
                            best = (dist, angle)
                if best and best[0] <= RING_CUTOFF:
                    aromatic_residue_pairs.add((key_i, key_j))
                    rec["sum_ring_dist"] += best[0]
                    theta = best[1]
                    if theta < 30.0:
                        rec["n_parallel_rings"] += 1
                    elif 60.0 <= theta <= 120.0:
                        rec["n_tshape_rings"] += 1
            if classes[j] == "POS":
                for center, normal in rings_i:
                    vec = coords[j] - center
                    dist = float(np.linalg.norm(vec))
                    if dist <= CATION_PI_CUTOFF and dist > 1e-6:
                        cosn = abs(float(np.dot(normal, vec / dist)))
                        if cosn >= 0.7:
                            rec["n_cation_pi"] += 1
                            break
        seen_residues.add(key_i)
    rec["n_aromatic_residue_pairs"] = float(len(aromatic_residue_pairs))
    rec["t_aggregate_s"] = time.perf_counter() - t_acc
    n_iface = max(len(iface_res), 1)
    rec["dist_interface_residues"] = float(len(iface_res))
    rec["overlap_per_residue"] = rec["sum_overlap"] / n_iface
    rec["hb_per_residue"] = rec["n_hb_compatible"] / n_iface
    rec["unsatisfied_polar_fraction"] = (
        rec["n_unsatisfied_polar"] / rec["n_interface_polar"] if rec["n_interface_polar"] else 0.0
    )
    for cls in CHEM:
        n = rec[f"n_d_{cls}"]
        rec[f"mean_d_{cls}"] = rec[f"sum_d_{cls}"] / n if n else np.nan
    if rec["n_gap"]:
        rec["mean_gap"] = rec["sum_gap"] / rec["n_gap"]
        var = rec["sum_sq_gap"] / rec["n_gap"] - rec["mean_gap"] ** 2
        rec["std_gap"] = float(np.sqrt(max(var, 0.0)))
        rec["frac_gap_lt35"] = rec["n_gap_lt35"] / rec["n_gap"]
    else:
        rec["mean_gap"] = np.nan
        rec["std_gap"] = np.nan
        rec["frac_gap_lt35"] = 0.0
    if rec["n_aromatic_residue_pairs"]:
        rec["mean_ring_distance"] = rec["sum_ring_dist"] / rec["n_aromatic_residue_pairs"]
    else:
        rec["mean_ring_distance"] = np.nan
    if rec["n_hb_candidate"]:
        rec["mean_hb_distance"] = rec["sum_hb_dist"] / rec["n_hb_candidate"]
    else:
        rec["mean_hb_distance"] = np.nan
    rec["status_geometry"] = "ok"
    return rec


