<h1 align="center">Struct2PPI-RAPID</h1>

<p align="center">
  A <a href="https://github.com/venzera/Struct2PPI">Struct2PPI</a> graph with a <a href="https://github.com/venzera/RAPID">RAPID</a> binding score on every edge.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-page">The page</a> ·
  <a href="#scoring">Scoring</a> ·
  <a href="#references">References</a>
</p>

Struct2PPI-RAPID reads a bound complex and draws one node per protein chain. An edge is a chain pair with heavy-atom contacts inside the cutoff. RAPID scores that pair, and the edge is labeled with the predicted binding ΔG. The page is visualization and scoring only.

![MDM2 and p53 in 1YCR. RAPID predicts a binding ΔG of −9.64 kcal/mol. The ITC reference is −9.33 kcal/mol.](assets/workflow.png)

## Quick start

The [Conda environment](environment.yml) installs the viewer and the three RAPID models.

```bash
conda env create -f environment.yml
conda activate struct2ppi-rapid
python -m pip install -e .
```

The MDM2–p53 example is PDB **1YCR**. Chain A is MDM2 and chain B is the p53 peptide. The coordinates are in the [RAPID repository](https://github.com/venzera/RAPID) at `benchmarks/mdm2_p53/1YCR_Repair.pdb`.

```bash
struct2ppi-rapid 1YCR_Repair.pdb
```

The A–B edge is **−9.64 kcal/mol**. The [ITC reference](https://doi.org/10.1074/jbc.M110.116814) for this complex is −9.33 kcal/mol. The graph uses a 5.0 Å contact cutoff, so the contact count on the edge is the Struct2PPI count, not RAPID’s 5.5 Å count.

```bash
struct2ppi-rapid 1YCR_Repair.pdb --cutoff 5.0 --model rapid --output-dir .
```

| Flag | Default | Meaning |
|:---|:---|:---|
| `--cutoff` | `5.0` | Heavy-atom distance, in Å, that creates an edge and selects the pair to score |
| `--model` | `rapid` | `rapid`, `rapid-lite`, or `rapid-et` |
| `--output-dir` | `.` | Where the HTML page and the score table are written |

`rapid-lite` skips the Voronoi contact areas. `rapid-et` adds distance features. Weights ship in [models/](models/). If you move them, set `RAPID_MODELS` to that directory. Trust the weights you load: RAPID-ET reads a joblib file.

```python
from rapid.struct2ppi import run

run("1YCR_Repair.pdb", "out")
```

## The page

Open `{name}_struct2ppi_rapid.html` locally. The page loads 3Dmol.js when it opens.

- Drag a node to rearrange the graph. Each node is that chain’s cartoon.
- The edge label is ΔG in kcal/mol. Thicker edges have more residue contacts.
- Click an edge, or its row in the legend or the table, to open the pair in 3D.
- Double-click a node to open that chain alone.

The score table is also written to `{name}_struct2ppi_rapid_scores.csv`. Kd on the page is calculated from ΔG at 25 °C with ΔG = RT ln(Kd). It is not a second prediction.

A chain pair with no atoms inside the cutoff is not drawn and is not scored. A drawn pair that RAPID cannot score stays on the graph with no ΔG, and the error is in the table.

## Scoring

RAPID scores the two chains on the edge and ignores every other chain in the file. It reads the coordinates as given: no repair step and no energy minimization. The same weights and feature definitions as the [RAPID repository](https://github.com/venzera/RAPID) are used. Benchmarks, the runtime comparison, and the rest of the RAPID interface live there.

For 1YCR the interface is an approximate match to the experiment. The measurement used MDM2(25–109) and an end-capped p53(15–29) peptide. The coordinates contain MDM2(25–109) and p53(17–29).

<details>
<summary><strong>What RAPID measures on an edge</strong></summary>

| Measurement | Definition |
|:---|:---|
| Residue contacts | Count each cross-partner residue pair once if any two heavy atoms are within 5.5 Å. |
| Non-interacting surface | Apolar and charged fractions of exposed residues, from PRODIGY and FreeSASA. |
| Contact area | Atomic contact areas across the two chains, from Voronota-LT with a 1.4 Å probe. |
| Packing | Contact counts, areas, and how those contacts are spread across residues. |

[Model metadata](models/metadata.json) lists the feature vector for each model.

</details>

## Dependencies

```bash
python -m pip install -e '.[full]' 'scikit-learn==1.7.2'
```

Python 3.10 or later. FreeSASA may need a C compiler. For RAPID-ET, use the scikit-learn version that serialized the model (`1.7.2`).

| Package | Role |
|:---|:---|
| biopython | PDB and mmCIF parsing, chain cartoons embedded in the page |
| scipy, numpy | Contact search |
| catboost, joblib, scikit-learn | RAPID models |
| freesasa, prodigy-prot | Non-interacting surface |
| voronotalt | Contact areas for `rapid` and `rapid-et` (`pip install -e '.[full]'`) |

mmCIF input is converted to PDB before scoring. Chain IDs have to fit the one-character PDB chain column.

## References

The graph is Struct2PPI. The binding score is RAPID.

- [Struct2PPI](https://github.com/venzera/Struct2PPI)
- [RAPID](https://github.com/venzera/RAPID)

| Piece of the score | Publication |
|:---|:---|
| Residue contacts | [Vangone & Bonvin, *eLife* (2015)](https://doi.org/10.7554/eLife.07454) |
| PRODIGY | [Xue et al., *Bioinformatics* (2016)](https://doi.org/10.1093/bioinformatics/btw514) |
| FreeSASA | [Mitternacht, *F1000Research* (2016)](https://doi.org/10.12688/f1000research.7931.1) |
| Voronota-LT | [Olechnovič & Grudinin, *Journal of Computational Chemistry* (2025)](https://doi.org/10.1002/jcc.70178) |
| Training sets | [Chaves et al., *Journal of Chemical Information and Modeling* (2025)](https://doi.org/10.1021/acs.jcim.4c01641) |

[Cite this viewer](CITATION.cff) · [MIT license](LICENSE)
