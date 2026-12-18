"""Struct2PPI-RAPID: draw a complex and score each interface with RAPID.

The graph follows Struct2PPI. A node is a protein chain, drawn in 3D. An edge
is a pair of chains that place any heavy atoms within the contact cutoff.
Each edge is scored with :func:`rapid.inference.predict_interfaces`. FoldX,
mutation scanning and one-versus-all modes are not part of this view.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import html
import io
import json
import math
import sys
import warnings
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select, is_aa
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from rapid.inference import MODEL_IDS, predict_interfaces
from rapid.structure import RapidError

warnings.filterwarnings("ignore", category=PDBConstructionWarning)

_R_KCAL = 0.00198720425864083
_T_25C = 298.15
_CANVAS_W = 1100
_CANVAS_H = 900
_NODE = 82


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


def _residue_code(residue) -> str:
    """Match 3Dmol's PDB rescode, including insertion codes such as 42^A."""
    insertion = residue.id[2].strip()
    return str(residue.id[1]) + ("^" + insertion if insertion else "")


def _residue_atoms(chain):
    coords = []
    residues = []
    for residue in chain.get_residues():
        if residue.id[0] != " " or not is_aa(residue, standard=True):
            continue
        token = _residue_code(residue)
        for atom in residue.get_atoms():
            if not _heavy(atom):
                continue
            coords.append(atom.coord)
            residues.append(token)
    if not coords:
        return None, []
    return np.asarray(coords, dtype=float), residues


_Contacts = dict[tuple[str, str], set[tuple[str, str]]]


def _find_contacts(structure, distance_cutoff: float, verbose: bool = False) -> _Contacts:
    """Keep the exact residue pairs used for both contact counts and 3D highlighting."""
    if distance_cutoff <= 0:
        raise RapidError("The contact cutoff must be positive.")
    prepared = []
    for chain in protein_chains(structure):
        coords, residues = _residue_atoms(chain)
        if coords is not None and len(coords):
            prepared.append((chain.id, coords, residues))
    contacts: _Contacts = {}
    total = len(prepared) * (len(prepared) - 1) // 2
    done = 0
    for (id1, coords1, res1), (id2, coords2, res2) in combinations(prepared, 2):
        done += 1
        hits = np.argwhere(cdist(coords1, coords2) < distance_cutoff)
        if len(hits):
            if id1 < id2:
                contacts[id1, id2] = {(res1[i], res2[j]) for i, j in hits}
            else:
                contacts[id2, id1] = {(res2[j], res1[i]) for i, j in hits}
        if verbose and (done % 100 == 0 or done == total):
            print(f"  Checked {done}/{total} chain pairs")
    return contacts


def find_interactions(structure, distance_cutoff: float = 5.0, verbose: bool = False) -> dict[tuple[str, str], int]:
    """Count unique cross-chain residue contacts inside ``distance_cutoff`` angstroms."""
    return {pair: len(hits) for pair, hits in _find_contacts(structure, distance_cutoff, verbose).items()}


def layout_positions(node_ids: list[str], edges: list[tuple[str, str]], seed: int = 42) -> dict[str, tuple[float, float]]:
    """Place nodes with a small force-directed layout, then fit them on the canvas."""
    ids = list(node_ids)
    count = len(ids)
    if count == 0:
        return {}
    if count == 1:
        return {ids[0]: ((_CANVAS_W - _NODE) / 2, (_CANVAS_H - _NODE) / 2)}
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

    # Align long networks with the vertical axis before fitting them to the panel.
    pos -= pos.mean(axis=0)
    pos = pos @ np.linalg.eigh(pos.T @ pos)[1]
    xs = fit(pos[:, 0], 24, _CANVAS_W - _NODE - 24)
    ys = fit(pos[:, 1], 24, _CANVAS_H - _NODE - 24)
    points = np.column_stack((xs, ys))

    # Crowded projections hide nodes and make edges impossible to click. Match
    # chains to nearby staggered slots while preserving the force layout.
    if np.any(np.triu(cdist(points, points) < _NODE + 28, k=1)):
        cols = max(2, round(math.sqrt(count)))
        rows = math.ceil(count / cols)
        slots = np.array([
            ((col + 0.5) * _CANVAS_W / cols - _NODE / 2,
             (row + 0.5 + 0.42 * (col % 2)) * _CANVAS_H / (rows + 0.42) - _NODE / 2)
            for row in range(rows) for col in range(cols)
        ])
        _, assignment = linear_sum_assignment(cdist(points, slots, "sqeuclidean"))
        points = slots[assignment]
    return {node: tuple(points[i]) for i, node in enumerate(ids)}


def _assembly_camera(chains: list) -> dict:
    """Frame the long axis vertically by rotating the camera, never the atoms."""
    coords = np.array([
        atom.coord for chain in chains for residue in chain
        if residue.id[0] == " " and is_aa(residue, standard=True)
        for atom in residue
    ], dtype=float)
    centered = coords - coords.mean(axis=0)
    axes = np.linalg.eigh(centered.T @ centered)[1]
    vertical, horizontal = axes[:, 2], axes[:, 0]
    rotation = Rotation.from_matrix([horizontal, vertical, np.cross(horizontal, vertical)])
    projected = rotation.apply(centered)
    low, high = projected.min(axis=0), projected.max(axis=0)
    center = rotation.inv().apply((low + high) / 2) + coords.mean(axis=0)
    return {
        "center": center.tolist(),
        "quaternion": rotation.as_quat().tolist(),
        "span": (high - low).tolist(),
        "diameter": float(2 * np.linalg.norm(centered, axis=1).max()),
    }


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


def _score_isolated_pairs(pdb_path: Path, pairs: list[tuple[str, str]], model: str, complex_id: str) -> list[dict]:
    """Index the first PDB model once and pass only the two partners to RAPID."""
    blocks = {chain: [] for pair in pairs for chain in pair}
    with pdb_path.open("rb") as source:
        for line in source:
            if line.startswith(b"ENDMDL"):
                break
            if line.startswith((b"ATOM  ", b"TER   ")) and len(line) > 21:
                chain = chr(line[21])
                if chain in blocks:
                    blocks[chain].append(line.rstrip(b"\r\n") + b"\n")
    chains = {chain: b"".join(lines) for chain, lines in blocks.items()}
    rows = []
    with TemporaryDirectory(prefix="struct2ppi-") as directory:
        pair_path = Path(directory) / "pair.pdb"
        for a, b in pairs:
            pair_path.write_bytes(chains[a] + chains[b] + b"END\n")
            rows.extend(predict_interfaces(pair_path, [(a, b)], model=model, complex_id=complex_id))
    return rows


def score_interfaces(
    pdb_path: Path, interactions: dict[tuple[str, str], int], model: str, complex_id: str, *, fast: bool = False,
) -> list[dict]:
    """Score each contacting pair and attach the graph contact count."""
    pairs = list(interactions)
    if not pairs:
        return []
    noun = "interface" if len(pairs) == 1 else "interfaces"
    mode = " (fast mode, isolated pairs)" if fast else ""
    print(f"Scoring {len(pairs)} {noun} with {MODEL_IDS[model]}{mode}...")
    if fast:
        rows = _score_isolated_pairs(pdb_path, pairs, model, complex_id)
    else:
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


def _scores_csv(rows: list[dict]) -> str:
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
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        flat = {key: row.get(key, "") for key in fields}
        for key in ("delta_g_kcal_mol", "kd_M_25C", "feature_seconds", "inference_seconds"):
            flat[key] = f"{float(row[key]):.6g}" if _finite(row.get(key)) else ""
        writer.writerow(flat)
    return handle.getvalue()


def write_scores(rows: list[dict], output_file: Path) -> None:
    output_file.write_bytes(_scores_csv(rows).encode("utf-8"))


def _interface_rotation(first: np.ndarray, second: np.ndarray, center: list[float]) -> list[float]:
    """Show the two sides of the contact above and below each other."""
    direction = second.mean(axis=0) - first.mean(axis=0)
    distance = np.linalg.norm(direction)
    if distance < 1e-6:
        return [0.0, 0.0, 0.0, 1.0]
    vertical = direction / distance
    # Look in from outside the assembly, perpendicular to the contact direction.
    outward = np.vstack((first, second)).mean(axis=0) - center
    horizontal = np.cross(vertical, outward)
    if np.linalg.norm(horizontal) < 1e-6:
        horizontal = np.cross(vertical, np.eye(3)[np.argmin(np.abs(vertical))])
    horizontal /= np.linalg.norm(horizontal)
    return Rotation.from_matrix([horizontal, vertical, np.cross(horizontal, vertical)]).as_quat().tolist()


def _chain_color(index: int) -> str:
    """Space successive chains around the color wheel by the golden angle."""
    hue = (0.57 + index * 0.381966) % 1
    lightness = (0.52, 0.63, 0.46, 0.57)[index % 4]
    rgb = colorsys.hls_to_rgb(hue, lightness, 0.64)
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)


def _view_payload(
    structure, labels: dict[str, str], rows: list[dict], model: str, cutoff: float, name: str,
    contact_map: _Contacts | None = None,
) -> dict:
    if contact_map is None:
        contact_map = _find_contacts(structure, cutoff)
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
    for index, chain_id in enumerate(chain_ids):
        x, y = positions[chain_id]
        nodes.append(
            {
                "id": chain_id,
                "color": _chain_color(index),
                "x": round(x, 2),
                "y": round(y, 2),
                "label": labels.get(chain_id) or f"Chain {chain_id}",
                "degree": degree.get(chain_id, 0),
                "contacts": contact_total.get(chain_id, 0),
                "pdb": chain_pdb(structure, chain_id),
            }
        )
    camera = _assembly_camera(chains)
    backbone = {
        chain.id: {
            _residue_code(residue): np.asarray(
                residue["CA"].coord if "CA" in residue else next(residue.get_atoms()).coord, dtype=float
            )
            for residue in chain if residue.id[0] == " " and is_aa(residue, standard=True)
        }
        for chain in chains
    }
    edge_rows = []
    for chain1, chain2 in edges:
        row = by_pair[(chain1, chain2)]
        contacts = int(row.get("residue_contacts") or 0)
        delta_g = float(row["delta_g_kcal_mol"]) if _finite(row.get("delta_g_kcal_mol")) else None
        kd = float(row["kd_M_25C"]) if _finite(row.get("kd_M_25C")) else None
        interface = row.get("n_interface_residues")
        hits = contact_map[chain1, chain2]
        site = [sorted({a for a, _ in hits}), sorted({b for _, b in hits})]
        first = np.array([backbone[chain1][code] for code in site[0]])
        second = np.array([backbone[chain2][code] for code in site[1]])
        edge_rows.append(
            {
                "chain1": chain1,
                "chain2": chain2,
                "label1": labels.get(chain1) or f"Chain {chain1}",
                "label2": labels.get(chain2) or f"Chain {chain2}",
                "contacts": contacts,
                "site": site,
                "rotation": _interface_rotation(first, second, camera["center"]),
                "dg": delta_g,
                "kd": kd,
                "interface_residues": interface if interface != "" else None,
                "status": row.get("status") or "",
                "error": row.get("error") or "",
                "width": min(2 + math.log1p(contacts), 8),
            }
        )
    return {
        "name": name,
        "model": MODEL_IDS[model],
        "cutoff": cutoff,
        "camera": camera,
        "scoresCsv": _scores_csv(rows),
        "width": _CANVAS_W,
        "height": _CANVAS_H,
        "nodeSize": _NODE,
        "nodes": nodes,
        "edges": edge_rows,
    }


def render_html(payload: dict, output_file: Path) -> None:
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    title = html.escape(f"Struct2PPI-RAPID: {payload['name']}")
    subtitle = html.escape(f"{payload['model']} · {payload['cutoff']:g} Å contact cutoff")
    if payload.get("fast"):
        subtitle += " · Fast mode (isolated pairs)"
    page = _PAGE.replace("__TITLE__", title).replace("__SUBTITLE__", subtitle).replace("__DATA__", data)
    output_file.write_text(page)


def run(
    structure: Path, output_dir: Path, model: str = "rapid", cutoff: float = 5.0, *, fast: bool = False,
) -> dict:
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
    contact_map = _find_contacts(parsed, cutoff, verbose=True)
    interactions = {pair: len(hits) for pair, hits in contact_map.items()}
    print(f"Interfaces to score: {len(interactions)}")
    rows = score_interfaces(pdb_path, interactions, model, structure.stem, fast=fast)
    payload = _view_payload(parsed, labels, rows, model, cutoff, structure.stem, contact_map)
    prefix = f"{structure.stem}_struct2ppi_rapid" + ("_fast" if fast else "")
    html_path = output_dir / f"{prefix}.html"
    scores_path = output_dir / f"{prefix}_scores.csv"
    payload["fast"] = fast
    payload["scoresFile"] = scores_path.name
    render_html(payload, html_path)
    scores_path.write_bytes(payload["scoresCsv"].encode("utf-8"))
    failed = sum(1 for row in rows if not str(row.get("status", "")).startswith("ok"))
    print(f"Wrote {html_path}")
    print(f"Wrote {scores_path} ({len(rows) - failed} scored, {failed} failed)")
    return {"html": html_path, "scores": scores_path, "rows": rows, "n_failed": failed}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "structure",
        metavar="FILE",
        help="Protein assembly in PDB or mmCIF format (.pdb, .cif, .mmcif). Use single-character chain IDs.",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=5.0,
        metavar="DIST",
        help=(
            "Draw and score pairs whose closest heavy atoms are less than DIST apart "
            "(default: %(default)s Å)."
        ),
    )
    parser.add_argument(
        "--model",
        default="rapid",
        choices=list(MODEL_IDS),
        metavar="MODEL",
        help=f"Choose from {', '.join(MODEL_IDS)} (default: %(default)s).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Score each pair in isolation to save time. Removing surrounding chains can change ΔG. "
            "The viewer still shows the full assembly."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        metavar="DIR",
        help="Output directory, created if needed (default: current directory).",
    )


def execute(args) -> int:
    result = run(Path(args.structure), Path(args.output_dir), model=args.model, cutoff=args.cutoff, fast=args.fast)
    return 0 if result["n_failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="struct2ppi-rapid",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Predict binding free energy (ΔG, kcal/mol) for each contacting chain pair.\n"
            "By default, RAPID scores each pair using the full assembly as input."
        ),
        epilog="""Examples
  struct2ppi-rapid PDBs/9YUA.cif --cutoff 5.0 --output-dir results/9YUA
  struct2ppi-rapid PDBs/9YUA.cif --fast --output-dir results/9YUA

Output files
  <name>_struct2ppi_rapid.html        Interactive 3D assembly and network
  <name>_struct2ppi_rapid_scores.csv  Contacts, ΔG, Kd at 25 °C and status
  <name>_struct2ppi.pdb               Converted coordinates (mmCIF input only)

Fast mode adds _fast after _rapid in the HTML and CSV filenames.
Open the HTML with internet access to load 3Dmol.js.""",
    )
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except RapidError as exc:
        print(str(exc), file=sys.stderr)
        return 1


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>__TITLE__</title>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <style>
        * { box-sizing: border-box; }
        body { margin: 0 auto; max-width: 1680px; padding: 18px 24px; background: #f3f6fa; color: #172d44;
               font: 14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        header, .bar, #selection, #details { display: flex; align-items: center; gap: 12px; }
        header, .bar { justify-content: space-between; }
        header { flex-wrap: wrap; margin-bottom: 14px; }
        h1, h2 { margin: 0; font-size: 21px; letter-spacing: -.025em; }
        h2 { font-size: 16px; }
        .muted, #subtitle { font-size: 13px; color: #506781; }
        #workspace { display: grid; grid-template-columns: minmax(270px, 1fr) minmax(0, 2fr); gap: 14px; }
        section, details, #selection { background: white; border: 1px solid #d6e0ea; border-radius: 12px; overflow: hidden; }
        .bar { padding: 0 16px; height: 48px; border-bottom: 1px solid #e6ecf2; }
        button { font: inherit; color: inherit; cursor: pointer; }
        .control { background: white; border: 1px solid #cad7e4; border-radius: 6px; font-size: 13px; padding: 5px 10px; }
        .control:hover { background: #eef5fc; }
        #download { display: inline-flex; gap: 7px; align-items: center; color: #155293; text-decoration: none; font-weight: 600; }
        #download svg { width: 15px; height: 15px; }
        #atom-key { font-weight: 600; }
        #atom-key span { margin: 0 3px; white-space: nowrap; }
        #atom-key span::before { content: ""; display: inline-block; width: 8px; height: 8px;
                                 margin-right: 4px; border-radius: 50%; background: var(--color); }
        .control[aria-pressed="true"] { color: #155293; background: #e8f2ff; border-color: #aac9ed; }
        @media (max-width: 1000px) {
            #assembly .bar { padding: 0 8px; gap: 4px; }
            #assembly .control { padding: 5px 6px; font-size: 12px; }
        }
        #selection { margin-bottom: 12px; padding: 8px 14px; min-height: 51px; justify-content: space-between; }
        #details { flex-wrap: wrap; gap: 6px 18px; font-variant-numeric: tabular-nums; }
        .key { display: inline-flex; gap: 6px; align-items: center; font-weight: 650; }
        .key::before { content: ""; width: 12px; height: 12px; background: var(--color); border-radius: 50%; }
        #assembly { display: flex; flex-direction: column; }
        #structure, #network { position: relative; overflow: hidden; }
        #structure { flex: 1; min-height: 220px; }
        #assembly-viewer, #highlight-viewer { position: absolute; inset: 0; }
        #highlight-viewer { pointer-events: none; visibility: hidden; }
        #structure.focused #assembly-viewer { opacity: 0.10; }
        #structure.focused #highlight-viewer { visibility: visible; }
        #network { height: clamp(440px, min(55vw, 100vh - 218px), 890px); }
        .hint { margin: 0; padding: 7px; text-align: center; font-size: 12px; color: #516880; }
        #container { position: absolute; transform-origin: top left; }
        #graph-canvas, .node-container, .edge-label { position: absolute; }
        #graph-canvas { inset: 0; }
        .node-container { border: 2px solid #546f89; border-radius: 50%; background: white; cursor: grab; z-index: 2;
                          box-shadow: 0 2px 6px #14375322; touch-action: none; user-select: none; }
        .node-container:active { cursor: grabbing; }
        .node-container:hover { border-color: #10768c; }
        .node-container.selected { border: 4px solid var(--color); box-shadow: 0 0 0 4px #dce8f4; }
        .node-viewer { width: 100%; height: 100%; border-radius: 50%; pointer-events: none; }
        .node-label { position: absolute; bottom: -3px; right: -3px; border-radius: 50%; background: var(--color,#304963);
                      color: white; font: bold 15px/23px Arial,sans-serif; text-align: center; width: 23px; }
        .edge-label { color: #223b52; font: 600 14px/18px Arial,sans-serif; border-radius: 4px; background: #fffffff2;
                      border: none; padding: 0 3px; transform: translate(-50%, -50%); }
        .edge-label:hover, .edge-label.selected { color: white; background: #193b5b; z-index: 3; }
        #thumbnails { position: fixed; top: -150px; width: 110px; height: 110px; }
        #error { color: #a23715; padding: 16px; }
        details { margin-top: 14px; }
        summary { padding: 12px 16px; cursor: pointer; font-weight: 600; }
        .table-wrap { overflow: auto; max-height: 360px; }
        table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
        th, td { padding: 7px 16px; text-align: right; white-space: nowrap; border-top: 1px solid #e3eaf1; }
        th { position: sticky; top: 0; background: #edf3fa; }
        th:first-child, td:first-child { text-align: left; }
        tbody tr { cursor: pointer; }
        tbody tr:hover, tr.selected { background: #e6f4fb; }
        @media (max-width: 760px) {
            body { padding: 10px; }
            #workspace { grid-template-columns: 1fr; gap: 8px; }
            #structure { height: 32vh; flex: auto; }
            #network { height: 82vw; }
            .bar { height: 42px; padding: 0 10px; }
            header { gap: 4px; margin-bottom: 8px; }
            #selection { font-size: 13px; padding: 8px; }
            #clear { flex-shrink: 0; }
        }
    </style>
</head>
<body>
    <header>
        <h1>__TITLE__</h1>
        <span id="subtitle">__SUBTITLE__</span>
        <a class="control" id="download" download>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                <path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>
            </svg>
            Download interface scores (CSV)
        </a>
    </header>
    <div id="selection">
        <div id="details" aria-live="polite"></div>
        <button id="clear" class="control" hidden>Clear selection</button>
    </div>
    <main id="workspace">
        <section id="assembly">
            <div class="bar">
                <h2>3D structure</h2>
                <div>
                    <button class="control" id="focus" hidden>Interface</button>
                    <button class="control" id="reset">Full view</button>
                </div>
            </div>
            <div id="structure">
                <div id="assembly-viewer"></div>
                <div id="highlight-viewer" aria-hidden="true"></div>
            </div>
            <p class="hint">
                <span id="atom-key" hidden>Side chains · </span>
                <span id="controls-hint">Drag to rotate · Scroll to zoom</span>
            </p>
        </section>
        <section>
            <div class="bar"><h2>Interaction network</h2><span class="muted">ΔG (kcal/mol)</span></div>
            <div id="network">
                <div id="container"><canvas id="graph-canvas"></canvas></div>
            </div>
            <p class="hint">Drag nodes to rearrange · Double-click a node to highlight a chain</p>
        </section>
    </main>
    <details>
        <summary>Interface scores</summary>
        <div class="table-wrap">
            <table id="scores">
                <thead><tr><th>Chains</th><th>Contacts</th><th>ΔG (kcal/mol)</th><th>Kd at 25 °C (M)</th><th>Status</th></tr></thead>
                <tbody></tbody>
            </table>
        </div>
    </details>
    <div id="thumbnails" aria-hidden="true"></div>
    <script id="struct2ppi-data" type="application/json">__DATA__</script>
    <script>
        const data = JSON.parse(document.getElementById("struct2ppi-data").textContent);
        const {nodes, edges, nodeSize} = data;
        const nodeById = Object.fromEntries(nodes.map(node => [node.id, node]));
        const container = document.getElementById("container");
        const canvas = document.getElementById("graph-canvas");
        const ctx = canvas.getContext("2d");
        const host = document.getElementById("structure");
        const details = document.getElementById("details");
        const clearButton = document.getElementById("clear");
        const resetButton = document.getElementById("reset");
        const focusButton = document.getElementById("focus");
        const download = document.getElementById("download");
        download.download = data.scoresFile || data.name + "_struct2ppi_rapid_scores.csv";
        download.href = URL.createObjectURL(new Blob([data.scoresCsv], {type: "text/csv;charset=utf-8"}));

        const tints = ["#28ae69", "#fa8e42"];
        const colors = ["#06964b", "#ea7116"];
        const backbone = new Set(["N", "CA", "C", "O", "OXT", "OT1", "OT2"]);
        const elements = {N: "#2659ec", O: "#ec252c", S: "#ebbd0e"};
        const atomKey = document.getElementById("atom-key");
        for (const [symbol, name] of Object.entries({N: "Nitrogen", O: "Oxygen", S: "Sulfur"})) {
            const item = document.createElement("span");
            item.textContent = name;
            item.style.setProperty("--color", elements[symbol]);
            atomKey.append(item);
        }
        const neutralColor = "#a3adba";
        const models = new Map();
        const assemblyHost = document.getElementById("assembly-viewer");
        let viewer, highlightViewer, preview, selectedEdge = null, selectedIds = [];
        const fmtDg = value => Number.isFinite(value) ? value.toFixed(2) : "N/A";
        const fmtKd = value => Number.isFinite(value) ? value.toExponential(2) : "N/A";
        const summary = document.getElementById("subtitle");
        summary.textContent += " · " + nodes.length + (nodes.length === 1 ? " chain" : " chains") +
            " · " + edges.length + (edges.length === 1 ? " interface" : " interfaces");

        let focused = false;
        function inSite(atom) {
            if (!selectedEdge) return false;
            const index = selectedIds.indexOf(atom.chain);
            return index >= 0 && selectedEdge.site[index].includes(atom.rescode);
        }
        function styleInterface(renderer, model, index) {
            const color = colors[index];
            const cartoon = {color, opacity: 1};
            const sidechain = atom => inSite(atom) && !backbone.has(atom.atom) && atom.elem !== "H";
            model.setStyle({}, {cartoon: {color: tints[index], opacity: focused ? 0.88 : 1}});
            model.setStyle({predicate: inSite}, {cartoon});
            model.setStyle({predicate: sidechain}, {
                cartoon,
                stick: {radius: 0.19, colorscheme: {prop: "elem", map: {C: color, ...elements}}}
            });
            // Anchor side chains to the ribbon without putting any backbone atom in stick style.
            const atoms = model.selectedAtoms({});
            for (const cb of atoms) {
                if (cb.atom !== "CB" || !inSite(cb)) continue;
                const ca = cb.bonds.map(i => atoms[i]).find(a => a.atom === "CA" && a.rescode === cb.rescode);
                if (ca) renderer.addCylinder({start: ca, end: cb, color, radius: 0.19, fromCap: 2, toCap: 2});
            }
        }
        function baseColor(node) {
            return selectedIds.length ? neutralColor : node.color;
        }
        function styleAssembly() {
            // Only the close-up needs a separate layer to keep foreground chains
            // from obscuring the interface. Full view uses one opaque 3D scene.
            host.classList.toggle("focused", focused);
            if (focused) {
                highlightViewer.removeAllModels();
                highlightViewer.removeAllShapes();
            }
            viewer.removeAllShapes();
            nodes.forEach(node => {
                const model = models.get(node.id);
                const color = baseColor(node);
                if (node.ribbonColor !== color) {
                    model.setStyle({}, {cartoon: {color, opacity: 1}});
                    node.ribbonColor = color;
                }
                if (focused && selectedIds.includes(node.id)) model.hide();
                else model.show();
            });
            const renderer = focused ? highlightViewer : viewer;
            selectedIds.forEach((id, index) => {
                const model = focused ? highlightViewer.addModel(nodeById[id].pdb, "pdb") : models.get(id);
                // Reapply the base style when a Full view highlight is cleared or moved.
                if (!focused) nodeById[id].ribbonColor = null;
                if (selectedEdge) styleInterface(renderer, model, index);
                else model.setStyle({}, {cartoon: {color: colors[index], opacity: 1}});
            });
            if (focused) highlightViewer.render();
            viewer.render();
        }
        function fitCamera() {
            const aspect = host.clientWidth / host.clientHeight;
            if (focused) {
                // Include glycine and backbone-only contacts in the camera framing.
                viewer.zoomTo({predicate: inSite});
                viewer.setView([...viewer.getView().slice(0, 4), ...selectedEdge.rotation]);
                viewer.zoom(0.84 * Math.min(1, aspect));
                return;
            }
            const {center, quaternion, span} = data.camera;
            viewer.zoomTo();
            const view = viewer.getView();
            viewer.setView([...center.map(x => -x), view[3], ...quaternion]);
            // zoomTo fits a bounding sphere to the height. Fit the projected width as well.
            const diameter = Math.max(10, data.camera.diameter);
            viewer.zoom(0.92 * diameter / Math.max(span[1], span[0] / aspect, 10));
        }
        function showStructure(closeUp) {
            if (!viewer) return;
            focused = closeUp && Boolean(selectedEdge);
            focusButton.setAttribute("aria-pressed", String(focused));
            resetButton.setAttribute("aria-pressed", String(!focused));
            styleAssembly();
            fitCamera();
        }
        function initViewers() {
            try {
                if (!window.$3Dmol) throw new Error("3Dmol.js unavailable");
                viewer = $3Dmol.createViewer(assemblyHost, {backgroundColor: "white", disableFog: true});
                highlightViewer = $3Dmol.createViewer("highlight-viewer", {backgroundAlpha: 0, disableFog: true});
                highlightViewer.setBackgroundColor("white", 0);
                const depth = Math.max(50, data.camera.diameter * 2);
                highlightViewer.setSlab(-depth, depth);
                viewer.linkViewer(highlightViewer);
                nodes.forEach(node => {
                    models.set(node.id, viewer.addModel(node.pdb, "pdb"));
                });
                showStructure(false);
            } catch (error) {
                console.error(error);
                viewer = null;
                host.innerHTML = '<p id="error">Unable to load the 3D structure. Check your internet connection and WebGL support, then reload.</p>';
                resetButton.disabled = true;
                return;
            }
            // Reuse a single renderer for previews to avoid exhausting browser WebGL contexts.
            preview = $3Dmol.createViewer("thumbnails", {backgroundColor: "white"});
            let i = 0;
            function thumbnail() {
                const node = nodes[i++];
                updateThumbnail(node, selectedIds.indexOf(node.id));
                if (i < nodes.length) requestAnimationFrame(thumbnail);
            }
            requestAnimationFrame(thumbnail);
        }
        function updateThumbnail(node, index) {
            const color = index < 0 ? baseColor(node) : colors[index];
            if (node.thumbnailColor === color) return;
            // Keep each rendered variant so clearing a selection is immediate.
            if (!node.thumbnails) node.thumbnails = new Map();
            if (!node.thumbnails.has(color)) {
                preview.removeAllModels();
                preview.addModel(node.pdb, "pdb");
                preview.setStyle({}, {cartoon: {color}});
                preview.render();
                preview.zoomTo();
                node.thumbnails.set(color, preview.pngURI());
            }
            node.image.src = node.thumbnails.get(color);
            node.thumbnailColor = color;
        }
        function select(ids, edge = null) {
            selectedIds = ids;
            selectedEdge = edge;
            details.replaceChildren();
            clearButton.hidden = !ids.length;
            if (!ids.length) {
                details.textContent = edges.length ? "Select an edge or ΔG value to zoom in and show contacting side chains as sticks." :
                    "No interfaces at this cutoff. Double-click a node to highlight its chain.";
            }
            ids.forEach((id, i) => {
                const key = document.createElement("span");
                key.className = "key";
                key.style.setProperty("--color", colors[i]);
                key.textContent = "Chain " + id;
                key.title = nodeById[id].label;
                details.append(key);
            });
            function metric(text) {
                const span = document.createElement("span");
                span.textContent = text;
                details.append(span);
            }
            if (edge) {
                metric("ΔG " + fmtDg(edge.dg) + " kcal/mol");
                metric(edge.contacts + " residue contacts");
                metric("Kd " + fmtKd(edge.kd) + " M at 25 °C");
            } else if (ids.length) {
                const node = nodeById[ids[0]];
                metric(node.label);
                metric(node.degree + " interfaces");
            }
            nodes.forEach(node => {
                const index = ids.indexOf(node.id);
                if (preview && (index >= 0 || node.thumbnailColor)) updateThumbnail(node, index);
                node.element.classList.toggle("selected", index >= 0);
                if (index >= 0) node.element.style.setProperty("--color", colors[index]);
                else node.element.style.removeProperty("--color");
            });
            edges.forEach(e => {
                e.label.classList.toggle("selected", e === edge);
                e.row.classList.toggle("selected", e === edge);
            });
            drawEdges();
            focusButton.hidden = !edge || !viewer;
            atomKey.hidden = focusButton.hidden;
            document.getElementById("controls-hint").hidden = !atomKey.hidden;
            showStructure(Boolean(edge));
        }
        const showPair = edge => select([edge.chain1, edge.chain2], edge);
        focusButton.onclick = () => showStructure(true);
        clearButton.onclick = () => select([]);
        resetButton.onclick = () => showStructure(false);
        document.addEventListener("keydown", event => { if (event.key === "Escape") select([]); });

        function center(node) {
            return {x: node.x + nodeSize / 2, y: node.y + nodeSize / 2};
        }
        function drawEdges() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            function stroke(edge) {
                const a = center(nodeById[edge.chain1]);
                const b = center(nodeById[edge.chain2]);
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(edge.point.x, edge.point.y);
                ctx.lineTo(b.x, b.y);
                ctx.strokeStyle = edge === selectedEdge ? "#193b5b" : "#95a7bb";
                ctx.lineWidth = edge === selectedEdge ? 7 : edge.width * 0.65;
                ctx.stroke();
            }
            ctx.globalAlpha = selectedIds.length ? 0.26 : 0.9;
            edges.forEach(stroke);
            ctx.globalAlpha = 1;
            if (selectedEdge) stroke(selectedEdge);
        }
        function positionLabel(edge, point) {
            edge.point = point;
            edge.label.style.left = point.x + "px";
            edge.label.style.top = point.y + "px";
        }
        function placeLabels() {
            const occupied = [];
            const centers = nodes.map(center);
            function free(x, y) {
                if (x < 22 || y < 10 || x > data.width - 22 || y > data.height - 10) return false;
                if (occupied.some(p => Math.abs(x - p.x) < 44 && Math.abs(y - p.y) < 21)) return false;
                // Keep the label clear of both the circular preview and its chain ID.
                return !centers.some(p =>
                    Math.hypot(Math.max(0, Math.abs(x - p.x) - 20), Math.max(0, Math.abs(y - p.y) - 9)) < nodeSize / 2 + 1 ||
                    (Math.abs(x - p.x - 30) < 33 && Math.abs(y - p.y - 30) < 21));
            }
            // Give short edges first choice. If the straight line is blocked,
            // route both the visible line and its click target through the label.
            const segments = edges.map(edge => {
                const a = center(nodeById[edge.chain1]), b = center(nodeById[edge.chain2]);
                const dx = b.x - a.x, dy = b.y - a.y;
                return {edge, a, dx, dy, length: Math.max(1, Math.hypot(dx, dy))};
            });
            for (const {edge, a, dx, dy, length} of segments.sort((a, b) => a.length - b.length)) {
                const mid = {x: a.x + dx / 2, y: a.y + dy / 2};
                let point = mid;
                search: for (const offset of [0, 24, -24, 48, -48, 72, -72]) {
                    for (let i = 0; i < length / 12; i++) {
                        const t = (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 12;
                        const x = mid.x + (dx * t - dy * offset) / length;
                        const y = mid.y + (dy * t + dx * offset) / length;
                        if (free(x, y)) { point = {x, y}; break search; }
                    }
                }
                occupied.push(point);
                positionLabel(edge, point);
            }
        }
        function canvasPoint(event) {
            const rect = canvas.getBoundingClientRect();
            return {
                x: (event.clientX - rect.left) * (canvas.width / rect.width),
                y: (event.clientY - rect.top) * (canvas.height / rect.height)
            };
        }
        function createNode(node) {
            const div = document.createElement("div");
            div.className = "node-container";
            div.style.width = div.style.height = nodeSize + "px";
            div.title = "Chain " + node.id + " · " + node.label + " · " + node.degree + " interfaces · " +
                node.contacts + " residue contacts";
            const image = new Image();
            image.className = "node-viewer";
            image.alt = "";
            const label = document.createElement("span");
            label.className = "node-label";
            label.textContent = node.id;
            div.append(image, label);
            container.append(div);
            node.image = image;
            node.element = div;
            function position() {
                div.style.left = node.x + "px";
                div.style.top = node.y + "px";
            }
            position();
            let offset;
            div.onpointerdown = event => {
                if (event.button !== 0) return;
                div.setPointerCapture(event.pointerId);
                const point = canvasPoint(event);
                offset = {x: point.x - node.x, y: point.y - node.y};
            };
            div.onpointermove = event => {
                if (!div.hasPointerCapture(event.pointerId)) return;
                const point = canvasPoint(event);
                node.x = Math.max(0, Math.min(point.x - offset.x, data.width - nodeSize));
                node.y = Math.max(0, Math.min(point.y - offset.y, data.height - nodeSize));
                position();
                // Reflow all labels once on release instead of during every pointer event.
                for (const edge of edges) {
                    if (edge.chain1 !== node.id && edge.chain2 !== node.id) continue;
                    const a = center(nodeById[edge.chain1]), b = center(nodeById[edge.chain2]);
                    positionLabel(edge, {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2});
                }
                drawEdges();
            };
            div.onlostpointercapture = () => { placeLabels(); drawEdges(); };
            div.ondblclick = () => select([node.id]);
        }
        function createInterface(edge) {
            const label = document.createElement("button");
            label.className = "edge-label";
            label.textContent = fmtDg(edge.dg);
            edge.title = edge.chain1 + "–" + edge.chain2 + " · " + edge.contacts + " contacts · ΔG " +
                fmtDg(edge.dg) + " kcal/mol";
            label.title = edge.title;
            label.setAttribute("aria-label", edge.title);
            label.onclick = () => showPair(edge);
            container.append(label);
            edge.label = label;
            const row = document.querySelector("#scores tbody").insertRow();
            for (const value of [edge.chain1 + "–" + edge.chain2, edge.contacts, fmtDg(edge.dg), fmtKd(edge.kd), edge.status]) {
                row.insertCell().textContent = value;
            }
            row.onclick = () => {
                showPair(edge);
                document.getElementById("selection").scrollIntoView({block: "nearest"});
            };
            edge.row = row;
        }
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
                const {x, y} = edge.point;
                const dist = Math.min(pointDistance(mx, my, a.x, a.y, x, y), pointDistance(mx, my, x, y, b.x, b.y));
                const limit = Math.max(edge.width, 4) + 4;
                if (dist <= limit && dist < bestDist) {
                    best = edge;
                    bestDist = dist;
                }
            });
            return best;
        }
        function hit(event) {
            const point = canvasPoint(event);
            return edgeAt(point.x, point.y);
        }
        canvas.onclick = event => {
            const edge = hit(event);
            if (edge) showPair(edge);
            else select([]);
        };
        canvas.onmousemove = event => {
            const edge = hit(event);
            canvas.style.cursor = edge ? "pointer" : "";
            canvas.title = edge ? edge.title : "";
        };

        canvas.width = data.width;
        canvas.height = data.height;
        container.style.width = data.width + "px";
        container.style.height = data.height + "px";
        nodes.forEach(createNode);
        edges.forEach(createInterface);
        placeLabels();
        select([]);
        const network = document.getElementById("network");
        new ResizeObserver(() => {
            const scale = Math.min(network.clientWidth / data.width, network.clientHeight / data.height);
            container.style.transform = "scale(" + scale + ")";
            container.style.left = (network.clientWidth - data.width * scale) / 2 + "px";
            container.style.top = (network.clientHeight - data.height * scale) / 2 + "px";
            if (viewer) {
                highlightViewer.resize();
                viewer.resize();
                fitCamera();
            }
        }).observe(network);
        initViewers();
    </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
