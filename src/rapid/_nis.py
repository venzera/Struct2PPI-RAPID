"""Non-interacting surface percentages.

NIS_A and NIS_C are the PRODIGY / FreeSASA percentages: among residues whose
relative solvent accessibility is at least 0.05, the percentage that are
apolar or charged. The call is the PRODIGY ``analyse_nis`` routine. It is not
a Voronoi area.
"""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

from Bio.PDB.PDBParser import PDBParser
from prodigy_prot.modules.freesasa_tools import execute_freesasa_api
from prodigy_prot.modules.parsers import validate_structure
from prodigy_prot.modules.prodigy import analyse_nis


def noninteracting_surface(pdb_path: Path, p1: list[str], p2: list[str]) -> tuple[dict, dict]:
    selection = [",".join(p1), ",".join(p2)]
    t0 = time.perf_counter()
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_path.stem, str(pdb_path))
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        model = validate_structure(struct, selection=selection, clean=True)[0]
        t_read = time.perf_counter() - t0
        t1 = time.perf_counter()
        _asa, cmplx_sasa = execute_freesasa_api(model)
        nis_a, nis_c, nis_p = analyse_nis(cmplx_sasa, acc_threshold=0.05)
    t_sasa = time.perf_counter() - t1
    return (
        {"NIS_A": float(nis_a), "NIS_C": float(nis_c), "NIS_P": float(nis_p)},
        {"t_nis_read_s": t_read, "t_nis_sasa_s": t_sasa, "t_nis_s": t_read + t_sasa},
    )
