# Struct2PPI-RAPID

Generate an interactive protein–protein interaction network from a PDB or mmCIF file. Nodes show protein chains in 3D. Edges show the predicted binding free energy (ΔG) for each interface.

<table>
  <tr>
    <th width="35%">Pyrin PYD filament (9YUA)</th>
    <th width="65%">Struct2PPI-RAPID network · ΔG (kcal/mol)</th>
  </tr>
  <tr>
    <td><a href="assets/9YUA-filament.png"><img src="assets/9YUA-filament.png" alt="Full 42-chain human pyrin PYD filament in the 9YUA report"></a></td>
    <td><a href="assets/9YUA-graph.png"><img src="assets/9YUA-graph.png" alt="Struct2PPI-RAPID network with 42 protein chains and predicted ΔG labels for all 115 interfaces"></a></td>
  </tr>
</table>

## Features

- Detect contacts between heavy atoms on different protein chains (default cutoff 5 Å).
- View the full protein assembly beside the network. Drag nodes to adjust the layout.
- Click an edge or ΔG label to zoom in on the interface. Bright blue and orange sticks mark contacting residues on the two chains.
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

At 5 Å, RAPID scored all **115 interfaces** across **42 chains**. Switch between **Interface** and **Full view** to see the selected contacts in context. Press Escape to clear the selection.

## Output Files

The example writes three files to `results/9YUA/`.

- `9YUA_struct2ppi_rapid.html` — Interactive network, 3D viewer and score table.
- `9YUA_struct2ppi_rapid_scores.csv` — Chain pairs, residue contact counts, predicted ΔG, estimated Kd at 25 °C and scoring status.
- `9YUA_struct2ppi.pdb` — PDB coordinates converted from mmCIF (requires single-character chain IDs).

## References

- [Struct2PPI](https://github.com/venzera/Struct2PPI)
- [RAPID](https://github.com/venzera/RAPID)
- [Human pyrin PYD filament, PDB 9YUA](https://doi.org/10.2210/pdb9yua/pdb)
