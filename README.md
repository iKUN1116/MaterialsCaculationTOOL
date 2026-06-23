# MCT — Materials Calculation Tool

A modular Python toolkit for computational materials science — structure
manipulation, high-throughput DFT input generation, and post-processing.
Developed primarily to streamline the author's own alloy design workflows.

**Author:** Qiankun Tan (qiankun_tan@outlook.com)  
**Affiliation:** Institute of Metal Research, Chinese Academy of Sciences

---

> ⚠️ **Disclaimer:** This tool was developed as a personal project while learning
> computational materials science and crystal structure manipulation, and to
> facilitate the author's own alloy design research. It is provided "as is" —
> the author makes **no guarantee of correctness** for any generated structure
> or post-processed result. Users should always verify outputs independently
> before using them in production calculations.
>
> Many ideas and workflows in MCT are inspired by or adapted from excellent
> tools including [Atomsk](https://atomsk.univ-lille.fr/) and
> [VASPKIT](https://vaspkit.com/). Credit and gratitude to their authors.
>
> MCT is built on the shoulders of open-source giants —
> [pymatgen](https://pymatgen.org/), [ASE](https://wiki.fysik.dtu.dk/ase/),
> [NumPy](https://numpy.org/), [SciPy](https://scipy.org/),
> [Matplotlib](https://matplotlib.org/), and [Click](https://click.palletsprojects.com/).
> Without these libraries, this project would not exist.
>
> Development was assisted by [DeepSeek V4 Pro](https://www.deepseek.com/),
> used for code generation, debugging, and optimization.
>
> Bug reports and suggestions are welcome, but this is a side project — fixes
> and improvements come on a best-effort basis.

## Features

- **BF** (Basic Functions) — lattice parameters, format conversion, overlap detection, atom displacement, NEP training set extraction
- **SE** (Structure Editor) — surface slabs, supercells, strain, dislocations, atom manipulation
- **AS** (Advanced Structure Models) — stacking faults, EOS, elastic constants, gamma surfaces, crystal perturber, interstitial builder
- **PP** (Post Processing) — EOS fitting, elastic tensor, stacking fault energy, gamma surface energy

## Installation

```bash
# Clone
git clone https://github.com/iKUN1116/MaterialsCalculationTool.git
cd MaterialsCalculationTool

# Install dependencies
pip install -r requirements.txt

# Add to PATH (optional)
export PATH="$PATH:$(pwd)/src"
```

### Dependencies

- Python ≥ 3.10
- pymatgen, ase, numpy, scipy, matplotlib, click, pyvoro2

## Quick Start

### Batch mode (recommended)

Create an `input.in` file:

```ini
[Run]
function = Run
include = 1

[1]
function = SE/Surface
input_structure = POSCAR
miller_index = 1 1 1
min_slab_size = 15
min_vacuum_size = 15
output = slab_111.vasp
```

Then execute:

```bash
mct run        # run all Run sections
mct run 1      # run section "1" only
```

### Direct dispatch

```bash
mct assign "301|POSCAR|1 1 1|12"    # Surface
mct assign "302|POSCAR|3 3 3"       # SuperCell
mct assign "206|POSCAR|lammps-data" # FormatConvert
```

### Python API

```python
import sys
sys.path.insert(0, "src")

from scripts.SE.Surface import Surface
Surface({"input_structure": "POSCAR", "miller_index": [1, 1, 1], "min_slab_size": 12})
```

## Project Structure

```
MaterialsCalculationTool/
├── src/
│   ├── mct                  # CLI entry point
│   ├── core/                # Batch engine
│   │   ├── read_input_file.py   # input.in parser
│   │   ├── process_tools.py     # Variable expansion, ${} substitution
│   │   └── run_function.py      # Run section orchestrator
│   ├── scripts/
│   │   ├── BF/              # Basic Functions (12 modules)
│   │   │   ├── AtomDisplacement.py
│   │   │   ├── ComputeAreaVolume.py
│   │   │   ├── ConvertCoordinatesForVasp.py
│   │   │   ├── DealDatFile.py
│   │   │   ├── DetectOverlap.py
│   │   │   ├── FormatConvert.py
│   │   │   ├── GetLowerTriangularStru.py
│   │   │   ├── IdentifyAtomLayers.py
│   │   │   ├── NepTrainSetFromVasp.py
│   │   │   ├── SearchInterfaceMatch.py
│   │   │   ├── SearchOrthogonalABPlane.py
│   │   │   └── XyzPoscar.py
│   │   ├── SE/              # Structure Editor (18 modules)
│   │   │   ├── Surface.py
│   │   │   ├── SuperCell.py
│   │   │   ├── FixAtoms.py
│   │   │   ├── ApplyStrain.py
│   │   │   ├── DeformCell.py
│   │   │   ├── AddVacuumLayer.py
│   │   │   ├── MoveAtoms.py
│   │   │   ├── DeleteAtoms.py
│   │   │   ├── AddSpecifiedAtom.py
│   │   │   ├── ReplaceSpecifiedAtom.py
│   │   │   ├── MergeAtoms.py
│   │   │   ├── SwapAxes.py
│   │   │   ├── RotateStructure.py
│   │   │   ├── CutCell.py
│   │   │   ├── StackingInterface.py
│   │   │   ├── IsotropicDislocation.py
│   │   │   └── AnisotropicDislocation.py
│   │   ├── AS/              # Advanced Structure Models (8 modules)
│   │   │   ├── StackingFault.py
│   │   │   ├── Eos.py
│   │   │   ├── Elasticity.py
│   │   │   ├── GammaSurface.py
│   │   │   ├── CrystalPerturber.py
│   │   │   ├── CrystalInterstitialBuilder.py
│   │   │   ├── ReplaceRandomAtoms.py
│   │   │   └── ReplaceEquivalentAtoms.py
│   │   ├── PP/              # Post Processing (4 modules)
│   │   │   ├── EosPost.py
│   │   │   ├── ElasticPost.py
│   │   │   ├── StackingFaultPost.py
│   │   │   └── GammaSurfacePost.py
│   │   └── RUN/             # Run section helper
│   │       └── Run.py
│   └── utils/               # Shared utilities
│       ├── basic_tools.py
│       ├── composite_tools.py
│       ├── math_tools.py
│       ├── structure_io.py
│       ├── output_utils.py
│       ├── descriptor_tools.py
│       ├── isotropic_dislocation_tools.py
│       └── anisotropic_dislocation_tools.py
├── example/                 # Usage templates
│   └── HCP/
│       ├── input.in
│       └── POSCAR
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## License

MIT License. See [LICENSE](LICENSE) for details.
