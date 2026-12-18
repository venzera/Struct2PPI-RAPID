# Struct2PPI-RAPID

Generate an interactive protein–protein interaction network from a PDB or mmCIF file. Nodes show protein chains in 3D. Edges show the predicted binding free energy (ΔG) for each interacting pair.

## Features

- Detect contacts between heavy atoms on different protein chains (default cutoff 5 Å).
- Drag nodes to adjust the layout or double-click a node to inspect a chain.
- Click an edge to view the two-chain complex in 3D.
- Export residue contact counts and binding predictions to CSV.

## Installation

```bash
git clone https://github.com/venzera/Struct2PPI-RAPID.git
cd Struct2PPI-RAPID
conda env create -f environment.yml
conda activate struct2ppi-rapid
python -m pip install -e .
```

## Usage — Human pyrin PYD filament (9YUA)

Run the default RAPID model on [9YUA.cif](PDBs/9YUA.cif) with a 5 Å contact cutoff.

```bash
struct2ppi-rapid PDBs/9YUA.cif --cutoff 5.0 --output-dir results/9YUA
```

Open `results/9YUA/9YUA_struct2ppi_rapid.html` in a browser with internet access to load [3Dmol.js](https://3dmol.org/).

RAPID scored all **115 interfaces** across **42 chains**. The nodes below were rearranged to make the ΔG labels (kcal/mol) easier to read.

![9YUA network with 42 draggable 3D protein chains and predicted ΔG values for 115 interfaces](assets/9YUA-network.png)

Click the **I–L** edge or select **I–L** at the top of the legend. This pair has 14 residue contacts and the lowest predicted ΔG (**−8.79 kcal/mol**).

![3D view of pyrin chains I and L with their contact count and predicted binding free energy](assets/9YUA-complex-I-L.png)

## Output Files

The example writes three files to `results/9YUA/`.

- `9YUA_struct2ppi_rapid.html` — Interactive network, 3D viewer and score table.
- `9YUA_struct2ppi_rapid_scores.csv` — Chain pairs, residue contact counts, predicted ΔG, estimated Kd at 25 °C and scoring status.
- `9YUA_struct2ppi.pdb` — PDB coordinates converted from mmCIF (requires single-character chain IDs).

## References

- [Struct2PPI](https://github.com/venzera/Struct2PPI)
- [RAPID](https://github.com/venzera/RAPID)
- [Human pyrin PYD filament, PDB 9YUA](https://doi.org/10.2210/pdb9yua/pdb)
