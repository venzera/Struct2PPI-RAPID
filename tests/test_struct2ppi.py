"""Struct2PPI-RAPID checks that do not need the RAPID benchmark structures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rapid.struct2ppi import kd_molar


def test_kd_uses_25c_relation():
    # ΔG = RT ln(Kd) at 298.15 K. −9.33 kcal/mol is the 144 nM ITC value in the RAPID README.
    assert abs(kd_molar(-9.33) - 144e-9) / 144e-9 < 0.02
