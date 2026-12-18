"""Residue and atom classes used by the retained descriptors.

These rules are the Stage 2 / Stage 4 definitions. They are geometric and
chemical labels, not energies.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

CUTOFF = 5.5
PROBE = 1.4
CONTACT_TYPES = ["AA", "AP", "AC", "PP", "PC", "CC"]

CHARGED = set("DEHKR")
POLAR = set("NQST")
APOLAR = set("ACFGILMPVWY")

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}

AROMATIC_ATOMS = {
    ("PHE", "CG"), ("PHE", "CD1"), ("PHE", "CD2"), ("PHE", "CE1"), ("PHE", "CE2"), ("PHE", "CZ"),
    ("TYR", "CG"), ("TYR", "CD1"), ("TYR", "CD2"), ("TYR", "CE1"), ("TYR", "CE2"), ("TYR", "CZ"),
    ("TRP", "CG"), ("TRP", "CD1"), ("TRP", "CD2"), ("TRP", "CE2"), ("TRP", "CE3"),
    ("TRP", "CZ2"), ("TRP", "CZ3"), ("TRP", "CH2"),
    ("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1"),
}
POS_ATOMS = {("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"), ("LYS", "NZ")}
NEG_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
DON_ATOMS = {("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1")}
ACC_ATOMS = {("ASN", "OD1"), ("GLN", "OE1")}
DON_ACC_ATOMS = {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("HIS", "ND1"), ("HIS", "NE2")}
SULFUR_ATOMS = {("CYS", "SG"), ("MET", "SD")}
POLAR_CLASSES = {"POS", "NEG", "DON", "ACC", "DON_ACC"}
APOLAR_CLASSES = {"NONPOLAR", "AROM", "SULFUR"}
ATOM_DESCRIPTORS = [
    "A_opposite_charge",
    "A_like_charge",
    "A_donor_acceptor",
    "A_donor_donor",
    "A_acceptor_acceptor",
    "A_nonpolar_nonpolar",
    "A_polar_nonpolar",
    "A_aromatic_aromatic",
]


def clean_icode(value) -> str:
    text = "" if value is None else str(value)
    return "" if text.strip() in {"", "?"} else text.strip()


def chemical_class(res_name: str) -> str | None:
    letter = THREE_TO_ONE.get(res_name)
    if letter is None:
        return None
    if letter in CHARGED:
        return "C"
    if letter in POLAR:
        return "P"
    if letter in APOLAR:
        return "A"
    return None


def contact_type(class_i: str, class_j: str) -> str:
    pair = "".join(sorted((class_i, class_j)))
    return "PC" if pair == "CP" else pair


def pair_class(res1: str, res2: str) -> str:
    return contact_type(chemical_class(res1), chemical_class(res2))


def classify_atom(res_name: str, atom_name: str, is_cterm_res: bool) -> str:
    pair = (res_name, atom_name)
    if atom_name == "OXT" or (is_cterm_res and atom_name == "O"):
        return "NEG"
    if pair in POS_ATOMS:
        return "POS"
    if pair in NEG_ATOMS:
        return "NEG"
    if pair in DON_ACC_ATOMS:
        return "DON_ACC"
    if pair in DON_ATOMS or (atom_name == "N" and res_name != "PRO"):
        return "DON"
    if pair in ACC_ATOMS or atom_name == "O":
        return "ACC"
    if pair in SULFUR_ATOMS:
        return "SULFUR"
    if pair in AROMATIC_ATOMS:
        return "AROM"
    return "NONPOLAR"


def classify_atomic_interaction(c1: str, c2: str) -> str:
    """Partition of unordered pairs of the eight atom classes."""
    pair = frozenset((c1, c2))
    if pair == {"POS", "NEG"}:
        return "A_opposite_charge"
    if pair in ({"POS"}, {"NEG"}):
        return "A_like_charge"
    if (c1 in POLAR_CLASSES) != (c2 in POLAR_CLASSES):
        return "A_polar_nonpolar"
    if c1 in APOLAR_CLASSES and c2 in APOLAR_CLASSES:
        if pair == {"AROM"}:
            return "A_aromatic_aromatic"
        return "A_nonpolar_nonpolar"
    if pair in ({"DON"}, {"POS", "DON"}):
        return "A_donor_donor"
    if pair in ({"ACC"}, {"NEG", "ACC"}):
        return "A_acceptor_acceptor"
    return "A_donor_acceptor"


def _connected_components(nodes: set, adjacency: dict[str, set]) -> int:
    visited = set()
    n_comp = 0
    for node in nodes:
        if node in visited:
            continue
        n_comp += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adjacency[cur] - visited)
    return n_comp


def graph_stats(edges: list[tuple[str, str, float]], prefix: str) -> dict:
    """Topology and concentration of a weighted bipartite contact graph.

    H is the Herfindahl index of the normalized weighted degrees.
    H_normalized = n_nodes * H. For a binary graph the edge weight is 1.
    """
    positive_edges = [(u, v, w) for u, v, w in edges if w > 0.0]
    if not positive_edges:
        return {
            f"{prefix}n_nodes": 0,
            f"{prefix}n_nodes_partner1": 0,
            f"{prefix}n_nodes_partner2": 0,
            f"{prefix}n_edges": 0,
            f"{prefix}S_total": 0.0,
            f"{prefix}H": 0.0,
            f"{prefix}H_normalized": 0.0,
            f"{prefix}effective_n_residues": 0.0,
            f"{prefix}mean_degree": 0.0,
            f"{prefix}max_degree": 0.0,
            f"{prefix}var_degree": 0.0,
            f"{prefix}n_components": 0,
            f"{prefix}bipartite_density": 0.0,
            f"{prefix}graph_density": 0.0,
            f"{prefix}C_graph": 0.0,
            f"{prefix}C_graph_normalized": 0.0,
        }

    degrees = defaultdict(float)
    adjacency = defaultdict(set)
    left_nodes = set()
    right_nodes = set()
    weights = []
    for u, v, w in positive_edges:
        degrees[u] += w
        degrees[v] += w
        adjacency[u].add(v)
        adjacency[v].add(u)
        left_nodes.add(u)
        right_nodes.add(v)
        weights.append(w)

    nodes = left_nodes | right_nodes
    n_nodes = len(nodes)
    n_edges = len(positive_edges)
    w_arr = np.asarray(weights, dtype=float)
    d_arr = np.asarray([degrees[n] for n in nodes], dtype=float)
    s_total = float(w_arr.sum())
    p_i = d_arr / (2.0 * s_total)
    h_val = float(np.sum(p_i ** 2))
    h_norm = float(n_nodes * h_val)
    c_graph = float(0.5 * (np.sum(d_arr ** 2) - 2.0 * np.sum(w_arr ** 2)))
    c_graph_norm = float(c_graph / (s_total ** 2)) if s_total > 0 else 0.0
    n_comp = _connected_components(nodes, adjacency)
    bip_density = float(n_edges / (len(left_nodes) * len(right_nodes)))
    undir_density = float(2.0 * n_edges / (n_nodes * (n_nodes - 1))) if n_nodes > 1 else 0.0
    return {
        f"{prefix}n_nodes": int(n_nodes),
        f"{prefix}n_nodes_partner1": int(len(left_nodes)),
        f"{prefix}n_nodes_partner2": int(len(right_nodes)),
        f"{prefix}n_edges": int(n_edges),
        f"{prefix}S_total": s_total,
        f"{prefix}H": h_val,
        f"{prefix}H_normalized": h_norm,
        f"{prefix}effective_n_residues": float(1.0 / h_val) if h_val > 0 else 0.0,
        f"{prefix}mean_degree": float(d_arr.mean()),
        f"{prefix}max_degree": float(d_arr.max()),
        f"{prefix}var_degree": float(d_arr.var(ddof=0)),
        f"{prefix}n_components": int(n_comp),
        f"{prefix}bipartite_density": bip_density,
        f"{prefix}graph_density": undir_density,
        f"{prefix}C_graph": c_graph,
        f"{prefix}C_graph_normalized": c_graph_norm,
    }
