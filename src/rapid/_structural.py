"""Intermolecular contacts, Voronoi areas, and interface-graph descriptors.

The contact cutoff, tessellation settings, and derived packing formulas are
the Stage 4–6 definitions. Voronoi tessellation runs only when requested.
RAPID-Lite leaves that flag false and never imports Voronota-LT.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from biotite.structure.io.pdb import PDBFile
from scipy.spatial import cKDTree

from rapid._chem import (
    ATOM_DESCRIPTORS,
    CONTACT_TYPES,
    CUTOFF,
    PROBE,
    THREE_TO_ONE,
    classify_atom,
    classify_atomic_interaction,
    clean_icode,
    graph_stats,
    pair_class,
)


def _node(side: str, residue) -> str:
    chain, resseq, icode, name = residue
    return f"{side}:{chain}:{resseq}{icode}:{name}"


def add_derived(rec: dict) -> None:
    """Packing ratios and atomic-area fractions. Stage 5 formulas."""
    eps = 1e-8
    rec["V_total"] = float(sum(rec[f"V_{name}"] for name in CONTACT_TYPES))
    rec["R_total"] = float(rec.get("n_nodes", 0))
    rec["Q_total"] = float(sum(rec[f"Q_{name}"] for name in CONTACT_TYPES))
    s_total = float(rec["S_total"])
    n_total = float(rec["N_total"])
    v_total = float(rec["V_total"])
    r_total = float(rec["R_total"])
    rec["contact_density"] = n_total / max(s_total, eps)
    rec["mean_voronoi_area"] = s_total / max(v_total, eps)
    rec["area_per_residue"] = s_total / max(r_total, eps)
    rec["voronoi_per_contact"] = v_total / max(n_total, eps)
    rec["mean_contact_area"] = s_total / max(n_total, eps)
    mean_area = s_total / max(v_total, eps)
    second = float(rec["Q_total"]) / max(v_total, eps)
    var = max(second - mean_area ** 2, 0.0)
    rec["contact_area_cv"] = float(np.sqrt(var) / max(mean_area, eps))
    for col in ATOM_DESCRIPTORS:
        rec["f_" + col[2:]] = float(rec.get(col, 0.0)) / max(s_total, eps)


def featurize(
    pdb_path: Path,
    p1_chains: list[str],
    p2_chains: list[str],
    *,
    voronoi: bool,
) -> tuple[dict, dict]:
    """Distance contacts, optional Voronoi descriptors, and both graphs.

    The unweighted graph is built from 5.5 Å residue contacts and does not
    require a tessellation. The area-weighted graph is computed only when
    ``voronoi`` is true.
    """
    p1_set = set(p1_chains)
    p2_set = set(p2_chains)
    times = {
        "t_parse_s": 0.0,
        "t_contact_s": 0.0,
        "t_voronoi_s": 0.0,
        "t_res_agg_s": 0.0,
        "t_atomic_s": 0.0,
        "t_graph_s": 0.0,
    }
    t0 = time.perf_counter()
    raw_atoms = PDBFile.read(str(pdb_path)).get_structure(model=1)
    standard = np.isin(raw_atoms.res_name, list(THREE_TO_ONE))
    heavy = raw_atoms.element != "H"
    mask = standard & heavy & (~raw_atoms.hetero)
    atoms = raw_atoms[mask]
    unsupported = sorted(set(raw_atoms.res_name[~standard & (raw_atoms.element != "H") & (~raw_atoms.hetero)].tolist()))
    chain_arr = atoms.chain_id.astype(str)
    mask_p1 = np.isin(chain_arr, p1_chains)
    mask_p2 = np.isin(chain_arr, p2_chains)
    atoms_p1 = atoms[mask_p1]
    atoms_p2 = atoms[mask_p2]
    cterm_residues = set()
    oxt_mask = atoms.atom_name == "OXT"
    if np.any(oxt_mask):
        oxt_atoms = atoms[oxt_mask]
        for ch, ri, ic in zip(oxt_atoms.chain_id, oxt_atoms.res_id, oxt_atoms.ins_code):
            cterm_residues.add((str(ch), int(ri), clean_icode(ic)))
    times["t_parse_s"] = time.perf_counter() - t0

    present_chains = set(raw_atoms.chain_id.astype(str).tolist())
    residue_keys = set()
    missing_backbone = []
    for ch, ri, ic, rn, an in zip(
        atoms.chain_id.astype(str),
        atoms.res_id.astype(int),
        atoms.ins_code,
        atoms.res_name.astype(str),
        atoms.atom_name.astype(str),
    ):
        if ch in p1_set or ch in p2_set:
            residue_keys.add((ch, int(ri), clean_icode(ic), str(rn), an.strip()))
    by_res: dict[tuple, set[str]] = defaultdict(set)
    for ch, ri, ic, rn, an in residue_keys:
        by_res[(ch, ri, ic, rn)].add(an)
    for key, names in by_res.items():
        absent = [atom for atom in ("N", "CA", "C") if atom not in names]
        if absent:
            missing_backbone.append(f"{key[3]} {key[0]}{key[1]}{key[2]} missing {','.join(absent)}")

    t0 = time.perf_counter()
    res_key_p1 = [
        (str(ch), int(ri), clean_icode(ic), str(rn))
        for ch, ri, ic, rn in zip(atoms_p1.chain_id, atoms_p1.res_id, atoms_p1.ins_code, atoms_p1.res_name)
    ]
    res_key_p2 = [
        (str(ch), int(ri), clean_icode(ic), str(rn))
        for ch, ri, ic, rn in zip(atoms_p2.chain_id, atoms_p2.res_id, atoms_p2.ins_code, atoms_p2.res_name)
    ]
    prodigy_res_pairs = set()
    if len(atoms_p1) and len(atoms_p2):
        tree_p1 = cKDTree(atoms_p1.coord)
        tree_p2 = cKDTree(atoms_p2.coord)
        pairs = tree_p1.query_ball_tree(tree_p2, r=CUTOFF)
        for i, js in enumerate(pairs):
            if js:
                rk1 = res_key_p1[i]
                for j in js:
                    prodigy_res_pairs.add((rk1, res_key_p2[j]))
    ic_counts = {ct: 0 for ct in CONTACT_TYPES}
    for rk1, rk2 in prodigy_res_pairs:
        ic_counts[pair_class(rk1[3], rk2[3])] += 1
    times["t_contact_s"] = time.perf_counter() - t0

    s_areas = {ct: 0.0 for ct in CONTACT_TYPES}
    q_areas = {ct: 0.0 for ct in CONTACT_TYPES}
    v_counts = {ct: 0 for ct in CONTACT_TYPES}
    vor_edges = []
    atom_sums = defaultdict(float)
    iface_vor = set()

    if voronoi:
        import voronotalt

        t0 = time.perf_counter()
        tess = voronotalt.MolecularRadicalTessellation.from_biotite_atoms(
            atoms,
            include_heteroatoms=False,
            include_hydrogens=False,
            include_waters=False,
            probe=PROBE,
            compute_only_inter_chain_contacts=True,
            record_everything_possible=False,
            record_inter_atom_contact_summaries=True,
            record_inter_residue_contact_summaries=True,
            record_inter_chain_contact_summaries=False,
        )
        times["t_voronoi_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        for idx in range(len(tess.inter_residue_contact_summaries)):
            c = tess.inter_residue_contact_summaries[idx]
            ch1, ch2 = str(c.ID1_chain), str(c.ID2_chain)
            if ch1 in p1_set and ch2 in p2_set:
                r1 = (ch1, int(c.ID1_residue_seq_number), clean_icode(c.ID1_residue_icode), str(c.ID1_residue_name))
                r2 = (ch2, int(c.ID2_residue_seq_number), clean_icode(c.ID2_residue_icode), str(c.ID2_residue_name))
            elif ch2 in p1_set and ch1 in p2_set:
                r1 = (ch2, int(c.ID2_residue_seq_number), clean_icode(c.ID2_residue_icode), str(c.ID2_residue_name))
                r2 = (ch1, int(c.ID1_residue_seq_number), clean_icode(c.ID1_residue_icode), str(c.ID1_residue_name))
            else:
                continue
            area = float(c.area)
            if area <= 0.0:
                continue
            ct = pair_class(r1[3], r2[3])
            s_areas[ct] += area
            q_areas[ct] += area * area
            v_counts[ct] += 1
            vor_edges.append((_node("P1", r1), _node("P2", r2), area))
            iface_vor.add(r1[:3])
            iface_vor.add(r2[:3])
        times["t_res_agg_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        for idx in range(len(tess.inter_atom_contact_summaries)):
            c = tess.inter_atom_contact_summaries[idx]
            ch1, ch2 = str(c.ID1_chain), str(c.ID2_chain)
            if ch1 in p1_set and ch2 in p2_set:
                r1 = (ch1, int(c.ID1_residue_seq_number), clean_icode(c.ID1_residue_icode), str(c.ID1_residue_name), str(c.ID1_atom_name))
                r2 = (ch2, int(c.ID2_residue_seq_number), clean_icode(c.ID2_residue_icode), str(c.ID2_residue_name), str(c.ID2_atom_name))
            elif ch2 in p1_set and ch1 in p2_set:
                r1 = (ch2, int(c.ID2_residue_seq_number), clean_icode(c.ID2_residue_icode), str(c.ID2_residue_name), str(c.ID2_atom_name))
                r2 = (ch1, int(c.ID1_residue_seq_number), clean_icode(c.ID1_residue_icode), str(c.ID1_residue_name), str(c.ID1_atom_name))
            else:
                continue
            area = float(c.area)
            cls1 = classify_atom(r1[3], r1[4], (r1[0], r1[1], r1[2]) in cterm_residues)
            cls2 = classify_atom(r2[3], r2[4], (r2[0], r2[1], r2[2]) in cterm_residues)
            atom_sums[classify_atomic_interaction(cls1, cls2)] += area
        times["t_atomic_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if voronoi:
        gstats = graph_stats(vor_edges, prefix="")
    else:
        gstats = {"n_nodes": 0, "H_normalized": 0.0, "H": 0.0}
    bin_edges = [(_node("P1", r1), _node("P2", r2), 1.0) for r1, r2 in prodigy_res_pairs]
    bstats = graph_stats(bin_edges, prefix="bin_")
    times["t_graph_s"] = time.perf_counter() - t0

    iface_dist = {r1[:3] for r1, _ in prodigy_res_pairs} | {r2[:3] for _, r2 in prodigy_res_pairs}
    rec = {f"IC_{name}": int(ic_counts[name]) for name in CONTACT_TYPES}
    rec["N_total"] = int(sum(ic_counts.values()))
    rec.update({f"S_{name}": float(s_areas[name]) for name in CONTACT_TYPES})
    rec.update({f"Q_{name}": float(q_areas[name]) for name in CONTACT_TYPES})
    rec.update({f"V_{name}": int(v_counts[name]) for name in CONTACT_TYPES})
    rec["S_total"] = float(sum(s_areas.values()))
    rec["n_nodes"] = int(gstats.get("n_nodes", 0))
    rec["H_normalized"] = float(gstats.get("H_normalized", 0.0))
    rec["H"] = float(gstats.get("H", 0.0))
    rec["bin_H_normalized"] = float(bstats.get("bin_H_normalized", 0.0))
    for key, value in bstats.items():
        rec[key] = value
    for desc in ATOM_DESCRIPTORS:
        rec[desc] = float(atom_sums.get(desc, 0.0))
    if voronoi:
        add_derived(rec)
    rec["n_heavy_atoms"] = int(len(atoms_p1) + len(atoms_p2))
    rec["n_residues"] = int(len(by_res))
    rec["n_interface_residues"] = int(len(iface_dist | iface_vor))
    rec["n_residues_partner1"] = int(len({(ch, ri, ic) for ch, ri, ic, _rn in res_key_p1}))
    rec["n_residues_partner2"] = int(len({(ch, ri, ic) for ch, ri, ic, _rn in res_key_p2}))
    rec["present_chains"] = "".join(sorted(present_chains))
    rec["unsupported_residues"] = ",".join(unsupported)
    rec["missing_backbone"] = "; ".join(missing_backbone[:12])
    rec["n_missing_backbone"] = int(len(missing_backbone))
    rec["voronoi_executed"] = bool(voronoi)
    return rec, times
