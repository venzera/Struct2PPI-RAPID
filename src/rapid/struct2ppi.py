"""Struct2PPI-RAPID: draw a complex and score each interface with RAPID.

The graph follows Struct2PPI. A node is a protein chain, drawn in 3D. An edge
is a pair of chains that place any heavy atoms within the contact cutoff.
Each edge is scored with :func:`rapid.inference.predict_interfaces`. FoldX,
mutation scanning and one-versus-all modes are not part of this view.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select, is_aa
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from scipy.spatial.distance import cdist

from rapid.inference import MODEL_IDS, predict_interfaces
from rapid.structure import RapidError

warnings.filterwarnings("ignore", category=PDBConstructionWarning)

_R_KCAL = 0.00198720425864083
_T_25C = 298.15
_CANVAS_W = 1400
_CANVAS_H = 1000
_NODE = 100
_EDGE_COLORS = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#808080",
    "#ff0000", "#00ff00", "#0000ff", "#ffff00", "#ff00ff",
    "#00ffff", "#ff8000", "#8000ff", "#0080ff", "#ff0080",
]


class _ChainSelect(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == " " and is_aa(residue, standard=True)


def kd_molar(delta_g: float) -> float:
    """Dissociation constant in mol/L from ΔG = RT ln(Kd) at 25 °C."""
    try:
        return float(math.exp(delta_g / (_R_KCAL * _T_25C)))
    except OverflowError:
        return float("inf")


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _clean_cif(value: str) -> str:
    text = str(value).strip().strip("'\"").rstrip(";").strip()
    if text in {"", "?", "."}:
        return ""
    return text


def chain_labels(path: Path) -> dict[str, str]:
    """Map a chain ID to the molecule name stored in the structure file."""
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        return _labels_from_pdb(path)
    if suffix in {".cif", ".mmcif"}:
        return _labels_from_cif(path)
    return {}


def _labels_from_pdb(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    molecule = None
    chains: list[str] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("COMPND"):
            continue
        content = line[10:].strip()
        if "MOL_ID:" in content:
            if molecule and chains:
                for chain_id in chains:
                    labels[chain_id] = molecule
            molecule = None
            chains = []
        if "MOLECULE:" in content:
            molecule = content.split("MOLECULE:", 1)[1].strip().rstrip(";").strip()
        if "CHAIN:" in content:
            raw = content.split("CHAIN:", 1)[1].strip().rstrip(";").strip()
            chains = [part.strip() for part in raw.split(",") if part.strip()]
    if molecule and chains:
        for chain_id in chains:
            labels[chain_id] = molecule
    return labels


def _labels_from_cif(path: Path) -> dict[str, str]:
    try:
        block = MMCIF2Dict(str(path))
    except Exception as exc:
        print(f"Chain names were not read from the mmCIF file ({exc}).", file=sys.stderr)
        return {}
    entity_ids = _as_list(block.get("_entity.id"))
    descriptions = _as_list(block.get("_entity.pdbx_description"))
    kinds = _as_list(block.get("_entity.type"))
    described = {}
    for index, entity_id in enumerate(entity_ids):
        kind = kinds[index] if index < len(kinds) else ""
        if kind and kind != "polymer":
            continue
        text = _clean_cif(descriptions[index]) if index < len(descriptions) else ""
        if text:
            described[entity_id] = text
    asym_ids = _as_list(block.get("_struct_asym.id"))
    asym_entities = _as_list(block.get("_struct_asym.entity_id"))
    label_to_entity = {
        asym_ids[index]: asym_entities[index]
        for index in range(min(len(asym_ids), len(asym_entities)))
    }
    label_to_auth: dict[str, str] = {}
    for label_id, auth_id in zip(
        _as_list(block.get("_atom_site.label_asym_id")),
        _as_list(block.get("_atom_site.auth_asym_id")),
    ):
        label_to_auth.setdefault(label_id, auth_id)
    labels = {}
    for label_id, entity_id in label_to_entity.items():
        name = described.get(entity_id)
        if not name:
            continue
        auth_id = label_to_auth.get(label_id, label_id)
        labels.setdefault(auth_id, name)
    return labels


def _heavy(atom) -> bool:
    element = atom.element.strip().upper() if atom.element else ""
    if element == "H":
        return False
    if element == "" and atom.name[:1].upper() == "H":
        return False
    if element == "" and len(atom.name) > 1 and atom.name[0].isdigit() and atom.name[1].upper() == "H":
        return False
    return True


def is_protein_chain(chain) -> bool:
    amino_acids = 0
    residues = 0
    for residue in chain.get_residues():
        if residue.id[0] != " ":
            continue
        residues += 1
        if is_aa(residue, standard=True):
            amino_acids += 1
    return amino_acids > 0 and amino_acids / max(residues, 1) > 0.5


def protein_chains(structure) -> list:
    model = next(structure.get_models(), None)
    if model is None:
        return []
    return [chain for chain in model if is_protein_chain(chain)]


def _residue_atoms(chain):
    coords = []
    residues = []
    for residue in chain.get_residues():
        if residue.id[0] != " " or not is_aa(residue, standard=True):
            continue
        token = f"{residue.resname}{residue.id[1]}"
        for atom in residue.get_atoms():
            if not _heavy(atom):
                continue
            coords.append(atom.coord)
            residues.append(token)
    if not coords:
        return None, []
    return np.asarray(coords, dtype=float), residues


def find_interactions(structure, distance_cutoff: float = 5.0, verbose: bool = False) -> dict[tuple[str, str], int]:
    """Count unique cross-chain residue contacts inside ``distance_cutoff`` angstroms."""
    if distance_cutoff <= 0:
        raise RapidError("The contact cutoff must be positive.")
    prepared = []
    for chain in protein_chains(structure):
        coords, residues = _residue_atoms(chain)
        if coords is not None and len(coords):
            prepared.append((chain.id, coords, residues))
    interactions: dict[tuple[str, str], int] = {}
    total = len(prepared) * (len(prepared) - 1) // 2
    done = 0
    for (id1, coords1, res1), (id2, coords2, res2) in combinations(prepared, 2):
        done += 1
        hits = np.argwhere(cdist(coords1, coords2) < distance_cutoff)
        if len(hits):
            seen = {(res1[i], res2[j]) for i, j in hits}
            interactions[tuple(sorted((id1, id2)))] = len(seen)
        if verbose and (done % 100 == 0 or done == total):
            print(f"  Checked {done}/{total} chain pairs")
    return interactions


def layout_positions(node_ids: list[str], edges: list[tuple[str, str]], seed: int = 42) -> dict[str, tuple[float, float]]:
    """Place nodes with a small force-directed layout, then fit them on the canvas."""
    ids = list(node_ids)
    count = len(ids)
    if count == 0:
        return {}
    if count == 1:
        return {ids[0]: ((_CANVAS_W - 320 - _NODE) / 2, (_CANVAS_H - _NODE) / 2)}
    rng = np.random.default_rng(seed)
    pos = rng.random((count, 2))
    index = {node: i for i, node in enumerate(ids)}
    links = [(index[a], index[b]) for a, b in edges if a in index and b in index]
    k = float(np.sqrt(1.0 / count))
    temperature = 0.2
    for _ in range(160):
        disp = np.zeros_like(pos)
        for i in range(count):
            for j in range(i + 1, count):
                delta = pos[i] - pos[j]
                dist = float(np.linalg.norm(delta))
                if dist < 1e-6:
                    delta = rng.normal(size=2)
                    dist = float(np.linalg.norm(delta))
                unit = delta / dist
                push = k * k / dist
                disp[i] += unit * push
                disp[j] -= unit * push
        for i, j in links:
            delta = pos[i] - pos[j]
            dist = max(float(np.linalg.norm(delta)), 1e-6)
            unit = delta / dist
            pull = dist * dist / k
            disp[i] -= unit * pull
            disp[j] += unit * pull
        for i in range(count):
            length = float(np.linalg.norm(disp[i]))
            if length < 1e-9:
                continue
            pos[i] += disp[i] / length * min(length, temperature)
        temperature *= 0.92

    def fit(values, low: float, high: float) -> np.ndarray:
        lo = float(values.min())
        hi = float(values.max())
        if hi - lo < 1e-9:
            return np.full(count, (low + high) / 2)
        return low + (values - lo) / (hi - lo) * (high - low)

    xs = fit(pos[:, 0], 36, _CANVAS_W - _NODE - 320)
    ys = fit(pos[:, 1], 36, _CANVAS_H - _NODE - 48)
    return {node: (float(xs[i]), float(ys[i])) for i, node in enumerate(ids)}


def load_structure(path: Path, output_dir: Path):
    """Return a Bio.PDB structure and the PDB path RAPID should score.

    mmCIF input is written to a PDB file first. RAPID reads PDB coordinates,
    and the converted chain IDs have to fit the PDB chain column.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        return PDBParser(QUIET=True).get_structure(path.stem, str(path)), path
    if suffix not in {".cif", ".mmcif"}:
        raise RapidError(f"Struct2PPI-RAPID reads PDB or mmCIF files. Got '{path.name}'.")
    structure = MMCIFParser(QUIET=True).get_structure(path.stem, str(path))
    long_ids = []
    model = next(structure.get_models(), None)
    if model is not None:
        long_ids = [chain.id for chain in model if len(str(chain.id)) != 1]
    if long_ids:
        shown = ", ".join(long_ids[:8])
        raise RapidError(
            "Struct2PPI-RAPID scores PDB chain IDs. This mmCIF file has chain IDs "
            f"({shown}) that do not fit the one-character PDB chain column."
        )
    converted = output_dir / f"{path.stem}_struct2ppi.pdb"
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(converted))
    parsed = PDBParser(QUIET=True).get_structure(path.stem, str(converted))
    return parsed, converted


def chain_pdb(structure, chain_id: str) -> str:
    buffer = io.StringIO()
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(buffer, _ChainSelect(chain_id))
    return buffer.getvalue()


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def score_interfaces(pdb_path: Path, interactions: dict[tuple[str, str], int], model: str, complex_id: str) -> list[dict]:
    """Score each contacting pair and attach the graph contact count."""
    pairs = list(interactions)
    if not pairs:
        return []
    noun = "interface" if len(pairs) == 1 else "interfaces"
    print(f"Scoring {len(pairs)} {noun} with {MODEL_IDS[model]}...")
    rows = predict_interfaces(pdb_path, pairs, model=model, complex_id=complex_id)
    scored = []
    for (chain1, chain2), row in zip(pairs, rows):
        enriched = dict(row)
        enriched["partner1"] = chain1
        enriched["partner2"] = chain2
        enriched["residue_contacts"] = int(interactions[(chain1, chain2)])
        delta_g = enriched.get("delta_g_kcal_mol")
        enriched["kd_M_25C"] = kd_molar(float(delta_g)) if _finite(delta_g) else float("nan")
        scored.append(enriched)
        if str(enriched.get("status", "")).startswith("ok") and _finite(delta_g):
            print(f"  {chain1}:{chain2}  {float(delta_g):.2f} kcal/mol  {enriched['residue_contacts']} contacts")
        else:
            print(f"  {chain1}:{chain2}  not scored  {enriched.get('error', '')}")
    scored.sort(key=_affinity_key)
    return scored


def _affinity_key(row: dict) -> tuple[int, float]:
    value = row.get("delta_g_kcal_mol")
    if not _finite(value):
        return (1, 0.0)
    return (0, float(value))


def write_scores(rows: list[dict], output_file: Path) -> None:
    fields = [
        "complex_id",
        "partner1",
        "partner2",
        "residue_contacts",
        "n_interface_residues",
        "delta_g_kcal_mol",
        "kd_M_25C",
        "model",
        "status",
        "error",
        "feature_seconds",
        "inference_seconds",
    ]
    with output_file.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = {key: row.get(key, "") for key in fields}
            for key in ("delta_g_kcal_mol", "kd_M_25C", "feature_seconds", "inference_seconds"):
                flat[key] = f"{float(row[key]):.6g}" if _finite(row.get(key)) else ""
            writer.writerow(flat)


def _view_payload(structure, labels: dict[str, str], rows: list[dict], model: str, cutoff: float, name: str) -> dict:
    chains = protein_chains(structure)
    chain_ids = [chain.id for chain in chains]
    by_pair = {(row["partner1"], row["partner2"]): row for row in rows}
    edges = list(by_pair)
    positions = layout_positions(chain_ids, edges)
    degree = {chain_id: 0 for chain_id in chain_ids}
    contact_total = {chain_id: 0 for chain_id in chain_ids}
    for chain1, chain2 in edges:
        degree[chain1] = degree.get(chain1, 0) + 1
        degree[chain2] = degree.get(chain2, 0) + 1
        contacts = int(by_pair[(chain1, chain2)].get("residue_contacts") or 0)
        contact_total[chain1] = contact_total.get(chain1, 0) + contacts
        contact_total[chain2] = contact_total.get(chain2, 0) + contacts
    nodes = []
    for chain_id in chain_ids:
        x, y = positions[chain_id]
        nodes.append(
            {
                "id": chain_id,
                "x": round(x, 2),
                "y": round(y, 2),
                "label": labels.get(chain_id) or f"Chain {chain_id}",
                "degree": degree.get(chain_id, 0),
                "contacts": contact_total.get(chain_id, 0),
                "pdb": chain_pdb(structure, chain_id),
            }
        )
    edge_rows = []
    for index, (chain1, chain2) in enumerate(edges):
        row = by_pair[(chain1, chain2)]
        contacts = int(row.get("residue_contacts") or 0)
        delta_g = float(row["delta_g_kcal_mol"]) if _finite(row.get("delta_g_kcal_mol")) else None
        kd = float(row["kd_M_25C"]) if _finite(row.get("kd_M_25C")) else None
        interface = row.get("n_interface_residues")
        edge_rows.append(
            {
                "chain1": chain1,
                "chain2": chain2,
                "label1": labels.get(chain1) or f"Chain {chain1}",
                "label2": labels.get(chain2) or f"Chain {chain2}",
                "contacts": contacts,
                "dg": delta_g,
                "kd": kd,
                "interface_residues": interface if interface != "" else None,
                "status": row.get("status") or "",
                "error": row.get("error") or "",
                "color": _EDGE_COLORS[index % len(_EDGE_COLORS)],
                "width": min(2 + math.log1p(contacts), 8),
            }
        )
    return {
        "name": name,
        "model": MODEL_IDS[model],
        "cutoff": cutoff,
        "width": _CANVAS_W,
        "height": _CANVAS_H,
        "nodeSize": _NODE,
        "nodes": nodes,
        "edges": edge_rows,
    }


def render_html(payload: dict, output_file: Path) -> None:
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    title = html.escape(f"Struct2PPI-RAPID: {payload['name']}")
    subtitle = html.escape(
        f"{payload['model']} · contacts within {payload['cutoff']:g} Å · "
        "ΔG is the RAPID score for that chain pair"
    )
    page = _PAGE.replace("__TITLE__", title).replace("__SUBTITLE__", subtitle).replace("__DATA__", data)
    output_file.write_text(page)


def run(structure: Path, output_dir: Path, model: str = "rapid", cutoff: float = 5.0) -> dict:
    """Write the Struct2PPI-RAPID page and the interface score table."""
    model = model.lower()
    if model not in MODEL_IDS:
        raise RapidError(f"Unknown model '{model}'. Expected rapid, rapid-lite, or rapid-et.")
    if not structure.is_file():
        raise RapidError(f"Structure file not found: {structure}")
    if cutoff <= 0:
        raise RapidError("The contact cutoff must be positive.")
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = chain_labels(structure)
    parsed, pdb_path = load_structure(structure, output_dir)
    chains = protein_chains(parsed)
    if not chains:
        raise RapidError(f"No protein chains found in {structure.name}.")
    print(f"Struct2PPI-RAPID  {structure.name}")
    print(f"Protein chains: {len(chains)}   contact cutoff: {cutoff:g} Å   model: {MODEL_IDS[model]}")
    interactions = find_interactions(parsed, cutoff, verbose=True)
    print(f"Interfaces to score: {len(interactions)}")
    rows = score_interfaces(pdb_path, interactions, model, structure.stem)
    payload = _view_payload(parsed, labels, rows, model, cutoff, structure.stem)
    html_path = output_dir / f"{structure.stem}_struct2ppi_rapid.html"
    scores_path = output_dir / f"{structure.stem}_struct2ppi_rapid_scores.csv"
    render_html(payload, html_path)
    write_scores(rows, scores_path)
    failed = sum(1 for row in rows if not str(row.get("status", "")).startswith("ok"))
    print(f"Wrote {html_path}")
    print(f"Wrote {scores_path} ({len(rows) - failed} scored, {failed} failed)")
    return {"html": html_path, "scores": scores_path, "rows": rows, "n_failed": failed}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("structure", help="Complex in PDB or mmCIF format.")
    parser.add_argument(
        "--cutoff",
        type=float,
        default=5.0,
        help="Heavy-atom distance cutoff in angstroms. Pairs inside this cutoff are drawn and scored (default: 5.0).",
    )
    parser.add_argument(
        "--model",
        default="rapid",
        choices=list(MODEL_IDS),
        help="RAPID model used to score each interface (default: rapid).",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for the HTML view and the score table (default: current directory).",
    )


def execute(args) -> int:
    result = run(Path(args.structure), Path(args.output_dir), model=args.model, cutoff=args.cutoff)
    return 0 if result["n_failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="struct2ppi-rapid",
        description="Struct2PPI-RAPID draws each protein chain and scores every contacting pair with RAPID.",
    )
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except RapidError as exc:
        print(str(exc), file=sys.stderr)
        return 1


_PAGE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>__TITLE__</title>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; color: #222; }
        h1 { text-align: center; margin: 0 0 4px; font-size: 22px; }
        .subtitle { text-align: center; color: #555; margin: 0 0 14px; font-size: 13px; }
        #container {
            position: relative; width: 1400px; height: 1000px; margin: 0 auto;
            background: white; border: 1px solid #ddd; border-radius: 8px; overflow: hidden;
        }
        #graph-canvas { position: absolute; top: 0; left: 0; z-index: 1; }
        .node-container {
            position: absolute; width: 100px; height: 100px; border-radius: 50%;
            border: 3px solid #333; background: white; cursor: move; z-index: 10;
            overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        }
        .node-container:hover { border-color: #BC3C29; box-shadow: 0 4px 16px rgba(188,60,41,0.35); }
        .node-viewer { width: 100%; height: 100%; border-radius: 50%; }
        .node-label {
            position: absolute; bottom: -24px; left: 50%; transform: translateX(-50%);
            font-size: 12px; font-weight: bold; white-space: nowrap;
            background: rgba(255,255,255,0.92); padding: 2px 6px; border-radius: 3px;
        }
        .edge-label {
            position: absolute; font-size: 11px; font-weight: bold; color: #BC3C29;
            background: rgba(255,255,255,0.92); padding: 1px 4px; border-radius: 3px;
            z-index: 5; pointer-events: none; transform: translate(-50%, -50%);
        }
        #legend {
            position: absolute; top: 10px; right: 10px; width: 280px; max-height: 900px;
            overflow: auto; z-index: 100; background: rgba(255,255,255,0.96);
            border: 1px solid #ddd; border-radius: 5px; padding: 10px; font-size: 12px;
        }
        #legend h3 { margin: 0 0 8px; font-size: 14px; }
        .legend-item { display: flex; gap: 8px; align-items: center; cursor: pointer; padding: 3px 2px; }
        .legend-item:hover { background: #f6f6f6; }
        .legend-color { width: 22px; height: 3px; flex: 0 0 auto; }
        .legend-dg { color: #BC3C29; font-size: 11px; }
        #info { text-align: center; color: #666; margin-top: 10px; font-size: 13px; }
        #tooltip {
            position: absolute; display: none; z-index: 1000; max-width: 320px;
            background: rgba(0,0,0,0.85); color: white; padding: 8px 12px; border-radius: 4px; font-size: 12px;
        }
        #graph-canvas.edge-hover { cursor: pointer; }
        #scores { width: 1400px; margin: 16px auto 0; border-collapse: collapse; background: white; font-size: 13px; }
        #scores caption { text-align: left; font-weight: bold; padding: 8px 4px; }
        #scores th, #scores td { border-bottom: 1px solid #eee; padding: 6px 8px; text-align: left; }
        #scores td.num, #scores th.num { text-align: right; font-variant-numeric: tabular-nums; }
        #complex-modal {
            display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.6);
            z-index: 2000; justify-content: center; align-items: center;
        }
        #complex-modal.visible { display: flex; }
        #complex-modal-content {
            background: white; border-radius: 8px; width: 900px; max-width: 95%; height: 700px;
            max-height: 95%; display: flex; flex-direction: column; overflow: hidden;
            box-shadow: 0 10px 40px rgba(0,0,0,0.4);
        }
        #complex-modal-header, #complex-modal-footer {
            padding: 12px 16px; background: #f9f9f9; display: flex; justify-content: space-between; gap: 16px; align-items: center;
        }
        #complex-modal-header { border-bottom: 1px solid #ddd; }
        #complex-modal-footer { border-top: 1px solid #ddd; font-size: 12px; color: #444; flex-wrap: wrap; justify-content: flex-start; }
        #complex-modal-title { font-weight: bold; }
        #complex-modal-close {
            background: #BC3C29; color: white; border: none; border-radius: 4px;
            width: 30px; height: 30px; cursor: pointer; font-size: 18px;
        }
        #complex-viewer { flex: 1; position: relative; }
        .chain-swatch { display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
    </style>
</head>
<body>
    <h1>Struct2PPI-RAPID</h1>
    <p class="subtitle">__SUBTITLE__</p>
    <div id="container">
        <canvas id="graph-canvas"></canvas>
        <div id="legend">
            <h3>Interfaces by binding strength</h3>
            <div id="legend-items"></div>
        </div>
    </div>
    <div id="info"></div>
    <table id="scores">
        <caption>Interface scores. Kd is calculated from ΔG at 25 °C.</caption>
        <thead>
            <tr>
                <th>Pair</th>
                <th class="num">Contacts</th>
                <th class="num">ΔG (kcal/mol)</th>
                <th class="num">Kd at 25 °C (M)</th>
                <th>Status</th>
            </tr>
        </thead>
        <tbody></tbody>
    </table>
    <div id="tooltip"></div>
    <div id="complex-modal">
        <div id="complex-modal-content">
            <div id="complex-modal-header">
                <div id="complex-modal-title"></div>
                <button id="complex-modal-close" title="Close">&times;</button>
            </div>
            <div id="complex-viewer"></div>
            <div id="complex-modal-footer"></div>
        </div>
    </div>
    <script id="struct2ppi-data" type="application/json">__DATA__</script>
    <script>
        const data = JSON.parse(document.getElementById("struct2ppi-data").textContent);
        const nodes = data.nodes;
        const edges = data.edges;
        const nodeById = Object.fromEntries(nodes.map(node => [node.id, node]));
        const container = document.getElementById("container");
        const canvas = document.getElementById("graph-canvas");
        const ctx = canvas.getContext("2d");
        const tooltip = document.getElementById("tooltip");
        const nodeSize = data.nodeSize;
        canvas.width = data.width;
        canvas.height = data.height;
        container.style.width = data.width + "px";
        container.style.height = data.height + "px";

        function fmtDg(value) {
            return value === null || Number.isNaN(value) ? "N/A" : value.toFixed(2);
        }
        function fmtKd(value) {
            return value === null || Number.isNaN(value) ? "N/A" : value.toExponential(2);
        }
        const sortedEdges = edges.slice().sort((a, b) => {
            const left = a.dg === null ? Infinity : a.dg;
            const right = b.dg === null ? Infinity : b.dg;
            return left - right;
        });

        document.getElementById("info").textContent =
            nodes.length + " chains · " + edges.length + " interfaces · drag a node · " +
            "click an edge for the pair · double-click a node for the chain";

        const nodeElements = {};
        const edgeLabels = {};
        let dragged = null;
        let dragOffset = {x: 0, y: 0};

        function center(node) {
            return {x: node.x + nodeSize / 2, y: node.y + nodeSize / 2};
        }
        function drawEdges() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            edges.forEach(edge => {
                const n1 = nodeById[edge.chain1];
                const n2 = nodeById[edge.chain2];
                if (!n1 || !n2) return;
                const a = center(n1);
                const b = center(n2);
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.strokeStyle = edge.color;
                ctx.lineWidth = edge.width;
                ctx.stroke();
                const label = edgeLabels[edge.chain1 + "|" + edge.chain2];
                if (label) {
                    label.style.left = ((a.x + b.x) / 2) + "px";
                    label.style.top = ((a.y + b.y) / 2) + "px";
                }
            });
        }
        function createNodes() {
            nodes.forEach(node => {
                const div = document.createElement("div");
                div.className = "node-container";
                div.style.left = node.x + "px";
                div.style.top = node.y + "px";
                div.style.width = nodeSize + "px";
                div.style.height = nodeSize + "px";
                const viewer = document.createElement("div");
                viewer.className = "node-viewer";
                viewer.id = "viewer-" + node.id;
                div.appendChild(viewer);
                const label = document.createElement("div");
                label.className = "node-label";
                label.textContent = node.id;
                div.appendChild(label);
                div.addEventListener("mousedown", event => {
                    dragged = node;
                    const rect = div.getBoundingClientRect();
                    dragOffset.x = event.clientX - rect.left;
                    dragOffset.y = event.clientY - rect.top;
                    div.style.zIndex = 100;
                });
                div.addEventListener("dblclick", event => {
                    event.preventDefault();
                    event.stopPropagation();
                    showSingle(node);
                });
                div.addEventListener("mouseenter", () => {
                    tooltip.innerHTML = "<b>Chain " + node.id + "</b><br>" + node.label +
                        "<br>Interfaces: " + node.degree + "<br>Residue contacts: " + node.contacts;
                    tooltip.style.display = "block";
                });
                div.addEventListener("mousemove", event => {
                    tooltip.style.left = (event.pageX + 14) + "px";
                    tooltip.style.top = (event.pageY + 14) + "px";
                });
                div.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
                container.appendChild(div);
                nodeElements[node.id] = div;
            });
        }
        function createEdgeLabels() {
            edges.forEach(edge => {
                if (edge.dg === null) return;
                const n1 = nodeById[edge.chain1];
                const n2 = nodeById[edge.chain2];
                const label = document.createElement("div");
                label.className = "edge-label";
                label.textContent = fmtDg(edge.dg);
                label.title = "ΔG (kcal/mol)";
                const a = center(n1);
                const b = center(n2);
                label.style.left = ((a.x + b.x) / 2) + "px";
                label.style.top = ((a.y + b.y) / 2) + "px";
                container.appendChild(label);
                edgeLabels[edge.chain1 + "|" + edge.chain2] = label;
            });
        }
        function initViewers() {
            if (!window.$3Dmol) return;
            nodes.forEach(node => {
                const element = document.getElementById("viewer-" + node.id);
                if (!element || !node.pdb) return;
                const viewer = $3Dmol.createViewer(element, {backgroundColor: "white"});
                viewer.addModel(node.pdb, "pdb");
                viewer.setStyle({}, {cartoon: {color: "spectrum"}});
                viewer.zoomTo();
                viewer.zoom(0.8);
                viewer.render();
            });
        }
        function createLegend() {
            const host = document.getElementById("legend-items");
            sortedEdges.forEach(edge => {
                const item = document.createElement("div");
                item.className = "legend-item";
                item.innerHTML = '<div class="legend-color" style="background:' + edge.color + '"></div>' +
                    '<div><div>' + edge.chain1 + "–" + edge.chain2 + "</div>" +
                    '<div class="legend-dg">ΔG ' + fmtDg(edge.dg) + " kcal/mol</div></div>";
                item.addEventListener("click", () => showPair(edge));
                host.appendChild(item);
            });
        }
        function fillTable() {
            const body = document.querySelector("#scores tbody");
            sortedEdges.forEach(edge => {
                const tr = document.createElement("tr");
                tr.innerHTML = "<td>" + edge.chain1 + ":" + edge.chain2 + "</td>" +
                    '<td class="num">' + edge.contacts + "</td>" +
                    '<td class="num">' + fmtDg(edge.dg) + "</td>" +
                    '<td class="num">' + fmtKd(edge.kd) + "</td>" +
                    "<td>" + (edge.status || "") + "</td>";
                tr.style.cursor = "pointer";
                tr.addEventListener("click", () => showPair(edge));
                body.appendChild(tr);
            });
        }
        document.addEventListener("mousemove", event => {
            if (!dragged) return;
            const rect = container.getBoundingClientRect();
            let x = event.clientX - rect.left - dragOffset.x;
            let y = event.clientY - rect.top - dragOffset.y;
            x = Math.max(0, Math.min(x, container.clientWidth - nodeSize));
            y = Math.max(0, Math.min(y, container.clientHeight - nodeSize));
            dragged.x = x;
            dragged.y = y;
            const div = nodeElements[dragged.id];
            div.style.left = x + "px";
            div.style.top = y + "px";
            drawEdges();
        });
        document.addEventListener("mouseup", () => {
            if (!dragged) return;
            nodeElements[dragged.id].style.zIndex = 10;
            dragged = null;
        });

        const modal = document.getElementById("complex-modal");
        const modalTitle = document.getElementById("complex-modal-title");
        const modalFooter = document.getElementById("complex-modal-footer");
        const viewerHost = document.getElementById("complex-viewer");
        let complexViewer = null;
        function openViewer(title, footer, models) {
            modalTitle.textContent = title;
            modalFooter.innerHTML = footer;
            modal.classList.add("visible");
            viewerHost.innerHTML = "";
            if (!window.$3Dmol) return;
            complexViewer = $3Dmol.createViewer(viewerHost, {backgroundColor: "white"});
            models.forEach(model => {
                if (model.pdb) complexViewer.addModel(model.pdb, "pdb");
            });
            models.forEach(model => {
                if (model.pdb) complexViewer.setStyle({chain: model.chain}, {cartoon: {color: model.color}});
            });
            complexViewer.zoomTo();
            complexViewer.render();
            setTimeout(() => { if (complexViewer) complexViewer.resize(); }, 50);
        }
        function showSingle(node) {
            openViewer(
                "Chain " + node.id,
                '<span><span class="chain-swatch" style="background:#4363d8"></span><b>' + node.id +
                    "</b> " + node.label + "</span><span>Interfaces: <b>" + node.degree + "</b></span>",
                [{pdb: node.pdb, chain: node.id, color: "#4363d8"}]
            );
        }
        function showPair(edge) {
            const n1 = nodeById[edge.chain1];
            const n2 = nodeById[edge.chain2];
            openViewer(
                "Complex " + edge.chain1 + "–" + edge.chain2,
                '<span><span class="chain-swatch" style="background:#4363d8"></span><b>' + edge.chain1 + "</b> " + edge.label1 + "</span>" +
                '<span><span class="chain-swatch" style="background:#BC3C29"></span><b>' + edge.chain2 + "</b> " + edge.label2 + "</span>" +
                "<span>Contacts: <b>" + edge.contacts + "</b></span>" +
                "<span>ΔG: <b>" + fmtDg(edge.dg) + "</b> kcal/mol</span>" +
                "<span>Kd at 25 °C: <b>" + fmtKd(edge.kd) + "</b> M</span>",
                [
                    {pdb: n1 && n1.pdb, chain: edge.chain1, color: "#4363d8"},
                    {pdb: n2 && n2.pdb, chain: edge.chain2, color: "#BC3C29"}
                ]
            );
        }
        function closeModal() {
            modal.classList.remove("visible");
            if (complexViewer) {
                try { complexViewer.clear(); } catch (err) {}
                complexViewer = null;
            }
            viewerHost.innerHTML = "";
        }
        document.getElementById("complex-modal-close").addEventListener("click", closeModal);
        modal.addEventListener("click", event => { if (event.target === modal) closeModal(); });
        document.addEventListener("keydown", event => {
            if (event.key === "Escape") closeModal();
        });
        function pointDistance(px, py, x1, y1, x2, y2) {
            const dx = x2 - x1;
            const dy = y2 - y1;
            const len2 = dx * dx + dy * dy;
            if (len2 === 0) return Math.hypot(px - x1, py - y1);
            let t = ((px - x1) * dx + (py - y1) * dy) / len2;
            t = Math.max(0, Math.min(1, t));
            return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
        }
        function edgeAt(mx, my) {
            let best = null;
            let bestDist = Infinity;
            edges.forEach(edge => {
                const n1 = nodeById[edge.chain1];
                const n2 = nodeById[edge.chain2];
                if (!n1 || !n2) return;
                const a = center(n1);
                const b = center(n2);
                const dist = pointDistance(mx, my, a.x, a.y, b.x, b.y);
                const limit = Math.max(edge.width, 4) + 4;
                if (dist <= limit && dist < bestDist) {
                    best = edge;
                    bestDist = dist;
                }
            });
            return best;
        }
        function canvasPoint(event) {
            const rect = canvas.getBoundingClientRect();
            return {
                x: (event.clientX - rect.left) * (canvas.width / rect.width),
                y: (event.clientY - rect.top) * (canvas.height / rect.height)
            };
        }
        canvas.addEventListener("click", event => {
            const point = canvasPoint(event);
            const edge = edgeAt(point.x, point.y);
            if (edge) showPair(edge);
        });
        canvas.addEventListener("mousemove", event => {
            const point = canvasPoint(event);
            const edge = edgeAt(point.x, point.y);
            if (!edge) {
                canvas.classList.remove("edge-hover");
                if (!dragged) tooltip.style.display = "none";
                return;
            }
            canvas.classList.add("edge-hover");
            tooltip.innerHTML = "<b>" + edge.chain1 + "–" + edge.chain2 + "</b><br>" +
                edge.label1 + " · " + edge.label2 + "<br>Contacts: " + edge.contacts +
                "<br>ΔG: " + fmtDg(edge.dg) + " kcal/mol<br><i>Click to view the pair</i>";
            tooltip.style.display = "block";
            tooltip.style.left = (event.pageX + 14) + "px";
            tooltip.style.top = (event.pageY + 14) + "px";
        });
        canvas.addEventListener("mouseleave", () => {
            canvas.classList.remove("edge-hover");
            tooltip.style.display = "none";
        });

        createNodes();
        createEdgeLabels();
        drawEdges();
        createLegend();
        fillTable();
        setTimeout(initViewers, 100);
    </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
