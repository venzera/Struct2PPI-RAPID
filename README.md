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
- Click an edge or ΔG label to zoom in on the interface. Sticks show contacting side chains. Carbon follows the chain color (green or orange), nitrogen is blue, oxygen is red and sulfur is yellow.
- Download the complete interface scores as CSV from the HTML report.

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

For faster scoring, add `--fast` to score each pair in isolation. The viewer keeps the full assembly. Removing surrounding chains can change ΔG.

```bash
struct2ppi-rapid PDBs/9YUA.cif --fast --output-dir results/9YUA
```

<details>
<summary>Command-line help · <code>struct2ppi-rapid --help</code></summary>

```text
usage: struct2ppi-rapid [-h] [--cutoff DIST] [--model MODEL] [--fast]
                        [--output-dir DIR]
                        FILE

Predict binding free energy (ΔG, kcal/mol) for each contacting chain pair.
By default, RAPID scores each pair using the full assembly as input.

positional arguments:
  FILE              Protein assembly in PDB or mmCIF format (.pdb, .cif,
                    .mmcif). Use single-character chain IDs.

options:
  -h, --help        show this help message and exit
  --cutoff DIST     Draw and score pairs whose closest heavy atoms are less
                    than DIST apart (default: 5.0 Å).
  --model MODEL     Choose from rapid, rapid-lite, rapid-et (default: rapid).
  --fast            Score each pair in isolation to save time. Removing
                    surrounding chains can change ΔG. The viewer still shows
                    the full assembly.
  --output-dir DIR  Output directory, created if needed (default: current
                    directory).

Examples
  struct2ppi-rapid PDBs/9YUA.cif --cutoff 5.0 --output-dir results/9YUA
  struct2ppi-rapid PDBs/9YUA.cif --fast --output-dir results/9YUA

Output files
  <name>_struct2ppi_rapid.html        Interactive 3D assembly and network
  <name>_struct2ppi_rapid_scores.csv  Contacts, ΔG, Kd at 25 °C and status
  <name>_struct2ppi.pdb               Converted coordinates (mmCIF input only)

Fast mode adds _fast after _rapid in the HTML and CSV filenames.
Open the HTML with internet access to load 3Dmol.js.
```

</details>

## Output Files

The example writes three files to `results/9YUA/`.

- `9YUA_struct2ppi_rapid.html` — Interactive network, 3D viewer and score table.
- `9YUA_struct2ppi_rapid_scores.csv` — Chain pairs, residue contact counts, predicted ΔG, estimated Kd at 25 °C and scoring status.
- `9YUA_struct2ppi.pdb` — PDB coordinates converted from mmCIF (requires single-character chain IDs).

Fast mode writes `9YUA_struct2ppi_rapid_fast.html` and `9YUA_struct2ppi_rapid_fast_scores.csv` alongside the default results.

## References

- [Struct2PPI](https://github.com/venzera/Struct2PPI)
- [RAPID](https://github.com/venzera/RAPID)
- [Human pyrin PYD filament, PDB 9YUA](https://doi.org/10.2210/pdb9yua/pdb)
