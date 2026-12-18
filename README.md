# Struct2PPI-RAPID — Protein–Protein Interaction Network Visualizer

Generate interactive protein–protein interaction graphs from PDB or mmCIF structures, with predicted binding free energy (ΔG) for each interacting chain pair.

This project combines [Struct2PPI](https://github.com/venzera/Struct2PPI) with [RAPID](https://github.com/venzera/RAPID).

![Pyrin PYD filament 9YUA and affinity-scored protein–protein interaction graph](assets/9YUA.png)

*Static preview of the predicted interaction network for PDB 9YUA. Edge colors represent predicted ΔG; the highlighted I–L interface has a predicted ΔG of −8.79 kcal/mol.*

## Features

- Parse PDB and mmCIF structure files and extract protein-chain annotations.
- Detect protein–protein interactions using a distance-based cutoff (default: 5.0 Å).
- Automatically filter non-protein molecules from the interaction graph.
- Predict binding ΔG for every detected interface using RAPID.
- Generate interactive HTML visualizations with:
  - Draggable nodes containing 3D protein structures.
  - Colored edges labeled with predicted ΔG (kcal/mol).
  - Edge thickness based on residue contact counts.
  - Hover information and a score table sorted by predicted affinity.
  - Clickable edges to inspect individual complexes in 3D.
- Export pairwise binding predictions and residue-contact counts to CSV.

## Installation

```bash
git clone https://github.com/venzera/Struct2PPI-RAPID.git
cd Struct2PPI-RAPID
conda env create -f environment.yml
conda activate struct2ppi-rapid
python -m pip install -e .
```

## Example: Pyrin PYD filament (9YUA)

[PDB 9YUA](https://www.rcsb.org/structure/9YUA) is a human pyrin PYD filament containing 42 protein chains, resolved by cryo-EM at 2.45 Å. The example structure is available in [`PDBs/`](PDBs/).

```bash
struct2ppi-rapid PDBs/9YUA.cif --output-dir results/9YUA
```

Open `results/9YUA/9YUA_struct2ppi_rapid.html` in your browser.

The example produces **42 nodes and 115 scored interfaces** at the default 5.0 Å cutoff. Each node represents one PYD chain, and each edge represents an interaction between two chains. Edge labels show the predicted binding ΔG in kcal/mol. Clicking an edge opens the corresponding two-chain complex in 3D, together with its predicted affinity and contact count.

## Usage Examples

```bash
# Basic usage with PDB or CIF files
struct2ppi-rapid structure.pdb
struct2ppi-rapid structure.cif

# Custom distance cutoff
struct2ppi-rapid structure.cif --cutoff 4.0

# Select a model and output directory
struct2ppi-rapid structure.cif --model rapid-lite --output-dir results
```

| Argument | Default | Description |
|---|---|---|
| `--cutoff` | `5.0` | Heavy-atom contact cutoff (Å) |
| `--model` | `rapid` | `rapid`, `rapid-lite`, or `rapid-et` |
| `--output-dir` | `.` | Output directory |

### Python API

```python
from pathlib import Path
from rapid.struct2ppi import run

run(Path("PDBs/9YUA.cif"), Path("results/9YUA"))
```

## Output Files

For input `9YUA.cif`:

- `9YUA_struct2ppi_rapid.html` — Interactive 3D protein–protein interaction network.
- `9YUA_struct2ppi_rapid_scores.csv` — Chain pairs, residue contact counts, predicted ΔG, estimated Kd, and scoring status.
- `9YUA_struct2ppi.pdb` — PDB coordinates converted from the input mmCIF.

The viewer uses [3Dmol.js](https://3dmol.org/) from a CDN. PDB and mmCIF inputs are supported, but author chain IDs must be one character long.

Predicted ΔG values refer to individual chain pairs rather than the binding free energy of the entire assembly. For details on the scoring models and benchmarks, see [RAPID](https://github.com/venzera/RAPID).

## References

- [Struct2PPI](https://github.com/venzera/Struct2PPI)
- [RAPID](https://github.com/venzera/RAPID)
- [Pyrin PYD filament, PDB 9YUA](https://doi.org/10.2210/pdb9YUA/pdb)

[MIT License](LICENSE)
