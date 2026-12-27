# EarthCARE above-cloud aerosols and shortwave heating over the Tibetan Plateau

Research code for **Effects of above-cloud aerosol layers on the vertical distribution of shortwave atmospheric absorption over the Tibetan Plateau using EarthCARE observations**.

The experiments compare shortwave fluxes in paired atmospheric columns with and without the target aerosol layer, keeping cloud properties fixed. The observations span December 2024 through November 2025. The reported heating changes apply to daytime overpasses.

| Starting point | Entry point | What it checks |
|---|---|---|
| Data S1 | `verify.py` | Sample selection, column energy balance, optical sensitivity, ensemble statistics and individual peak heights |
| Full set of 16 archived analysis inputs | `reproduce.py` | Recomputes the statistical tables and checks 94 numerical targets |
| Original observation and model archives | [Experiment guide](docs/experiments.md) | Source preparation, paired radiative transfer, perturbations and solver comparison |

Only code, documentation and checksums are included. Obtain Data S1 separately from the researchers or the associated dataset. The 16 statistical inputs are a separate archive. Neither raw EarthCARE products nor compiled solvers are distributed here.

## Check experimental results with Data S1

Use Python 3.12 in a clean environment. The checks need only NumPy. For the statistical analysis, install the tested dependencies below. Run from the repository root without Python's optimization flag.

```sh
python -m pip install -r requirements.txt
python verify.py /path/to/Data_S1.zip
```

The verifier also accepts an extracted directory. It copies seven named data files to temporary storage and runs the checks from this repository.

The Data S1 ZIP tested here has SHA-256 digest `089360f34c0d531bb4396b2d58fd0d74e62ad08ef1ef8e5db65acaeedbc767c7`. Repacking the archive changes its digest.

| Quantity | Reference result |
|---|---:|
| Selected / strict above-cloud profiles | 5,504 / 2,883 |
| Strict profiles with near-zero effect at the top of the atmosphere | 82 |
| Day-weighted median offset from below / net offset in these 82 profiles | 14.8% / 13.4% |
| Peak of the mean heating-rate increase | 0.118 K d⁻¹ at 6.50–6.75 km |
| Individual peaks inside their layer / in the mean peak interval | 2,818 / 218 |

The two peak counts overlap. The offset percentages are medians of per-profile ratios. They refer to the baseline simulations. Perturbed ensemble medians can differ.

## Recompute the statistical tables

Use the directory matching [the input inventory](docs/statistics-inputs.sha256). Choose a new output directory on every run.

```sh
python reproduce.py /path/to/analysis-inputs /path/to/new-run
```

The program copies inputs to the new directory, runs the original analysis stages and compares the 38 outputs with [the reference digests](docs/statistics-results.sha256). The numerical tests are independent of the byte comparison. CSV line endings and numerical libraries can affect the latter.

Tested with Python 3.12.6 on Windows. All 94 numerical checks passed and the 38 statistical output files matched the original bytes. The full satellite-to-solver pipeline requires additional inputs and was not rerun during packaging.

[中文运行说明](docs/运行说明.md) · [Experimental stages and external requirements](docs/experiments.md)
