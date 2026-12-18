"""Struct2PPI-RAPID checks that do not need the RAPID benchmark structures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rapid.struct2ppi import kd_molar


def test_kd_uses_25c_relation():
    # ΔG = RT ln(Kd) at 298.15 K. −9.33 kcal/mol is the 144 nM ITC value in the RAPID README.
    assert abs(kd_molar(-9.33) - 144e-9) / 144e-9 < 0.02


def test_assembly_camera_preserves_coordinates_and_frames_protein():
    from io import StringIO

    import numpy as np
    from Bio.PDB import PDBParser
    from scipy.spatial.transform import Rotation

    from rapid.struct2ppi import _view_payload

    pdb = """ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 10.00           C
ATOM      2  CA  ALA a   1       1.000   2.000  33.000  1.00 10.00           C
HETATM    3  O   HOH a 100     500.000   0.000   0.000  1.00 10.00           O
END
"""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("test", StringIO(pdb))
    payload = _view_payload(structure, {}, [], "rapid", 5, "test")
    assert [n["id"] for n in payload["nodes"]] == ["A", "a"]
    coords = np.array([
        next(parser.get_structure(n["id"], StringIO(n["pdb"])).get_atoms()).coord
        for n in payload["nodes"]
    ])
    np.testing.assert_allclose(coords, [[1, 2, 3], [1, 2, 33]])
    camera = payload["camera"]
    rotated = Rotation.from_quat(camera["quaternion"]).apply(coords - camera["center"])
    np.testing.assert_allclose(np.ptp(rotated, axis=0), [0, 30, 0], atol=1e-6)
    np.testing.assert_allclose(rotated.mean(axis=0), [0, 0, 0], atol=1e-6)


def test_crowded_layout_has_distinct_draggable_nodes():
    from math import dist
    from itertools import combinations

    from rapid.struct2ppi import _CANVAS_H, _CANVAS_W, _NODE, layout_positions

    ids = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnop")
    positions = layout_positions(ids, list(zip(ids, ids[1:])))
    assert positions.keys() == set(ids)
    assert all(0 <= x <= _CANVAS_W - _NODE and 0 <= y <= _CANVAS_H - _NODE for x, y in positions.values())
    assert all(dist(a, b) >= _NODE for a, b in combinations(positions.values(), 2))


def test_interface_sites_follow_cutoff_chain_order_and_insertion_codes():
    from io import StringIO

    import numpy as np
    from Bio.PDB import PDBParser
    from scipy.spatial.transform import Rotation

    from rapid.struct2ppi import _view_payload, find_interactions

    # B comes first in the PDB, while the network edge is ordered A–B.
    pdb = """ATOM      1  CA  ALA B   7       0.000   0.000   0.000  1.00 10.00           C
ATOM      2  CA  ALA B   8      30.000   0.000   0.000  1.00 10.00           C
ATOM      3  CA  ALA A  42       0.000   4.500   0.000  1.00 10.00           C
ATOM      4  CA  ALA A  42A      0.000  -3.000   0.000  1.00 10.00           C
ATOM      5  CB  ALA A  42A      1.000  -3.000   0.000  1.00 10.00           C
ATOM      6  CA  ALA A  43       5.000   0.000   0.000  1.00 10.00           C
END
"""
    structure = PDBParser(QUIET=True).get_structure("test", StringIO(pdb))
    assert find_interactions(structure, 5) == {("A", "B"): 2}
    assert find_interactions(structure, 4) == {("A", "B"): 1}
    row = {"partner1": "A", "partner2": "B", "residue_contacts": 1}
    edge = _view_payload(structure, {}, [row], "rapid", 4, "test")["edges"][0]
    assert edge["site"] == [["42^A"], ["7"]]
    rotation = Rotation.from_quat(edge["rotation"])
    np.testing.assert_allclose(rotation.apply([0, 3, 0]), [0, 3, 0], atol=1e-6)
