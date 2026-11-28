# CatBench Reference Subset

`catbench_chon24.json` contains 24 deposited adsorption structures curated from the CatBench Benchmark Dataset Collection:

- DOI: <https://doi.org/10.5281/zenodo.17157086>
- Record: <https://zenodo.org/records/17157086>
- Authors: Jinuk Moon, Kiheon Sung, and Jeong Woo Han
- License: CC-BY-4.0

Please cite the source dataset and authors when reusing these reference structures. The source files used for curation and their SHA-256 digests are recorded in the JSON metadata and in `tools/curate_reference_subset.py`. The subset selection was fixed by material and adsorbate family before running the generator: 12 development cases (Cu, Co, Ni) and 12 holdout cases (Pt, Ti, Zn). Adsorption energy was not used to select cases.

The curation script reads the two local source JSON files, extracts the deposited slab and adsorbate coordinates, unwraps finite molecules across periodic boundaries, and assigns molecular graph templates from the declared SMILES. It does not run DFT, optimize coordinates, or call the adsorption pose generator. The templates describe connectivity and atom identity; they do not verify the deposited electronic state, charge, spin, or adsorption mechanism. Adsorption energies are retained only as source metadata and are not used by the placement audit.

The bundled records are a small attributed test subset, not new calculation results. Their purpose is reproducible software validation. See `docs/VALIDATION.md` and the two `reference-audit-3.4-*.json` reports for the exact geometry-only audit and its limitations.
