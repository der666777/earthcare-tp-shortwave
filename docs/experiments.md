# Experiment stages and prerequisites

The historical names under `outputs/`, `tmp/` and `rt_1217/` preserve relative imports and the layout of the original runs. These directories contain source files. Generated data and local software environments are excluded. Work in a fresh copy for a new calculation. Several research scripts write files or reuse cached results in their own directories.

## 1. Observation selection and native inputs

`outputs/q1_q2_q5_optimized_20261013/source_inputs/` holds the registry, Tibetan Plateau screening, extinction-based layer selection, cloud checks, solar geometry, rain and column preparation. The driver is `run_fresh_source_pipeline.py`. `rebuild_strict_ATL_TC.py` performs a separate layer and cloud match.

Satellite searches use the repository-relative `native/` and `data/` roots. Supply the original Level 2 products, the plateau boundary, ancillary fields and matching product versions. The model-specific data tree, archival file maps and provenance tables must also be restored. The source preparation uses h5py, pandas, NumPy, SciPy, Shapely 2 and pvlib.

## 2. Paired radiative transfer

- `outputs/public_model_sensitivity_20260926/model/` and `model_v2/` contain column extraction, band optics, optical states and the RRTMG-SW interface.
- `outputs/q1_q2_q5_optimized_20261013/fresh_columns.py` reads prepared ACM-COM columns and rain inputs. `fresh_physics.py` links them to the optical and solver routines.
- `outputs/q2_literature_v2_run_20261014/engine.py` evaluates the paired states and vertical refinement. `run_experiments.py` consumes the frozen experiment design and queues. Restore the original run manifests, queue tables and optical lookup files before using these programs. The preparation script also expects the original experiment plan, configuration and hash inventories.
- The original radiative environment used Python 3.10.21 with a compatible compiled climlab_rrtmg shortwave extension. The statistical requirements file does not install that runtime. Supply HETEAC optical properties, the solar spectrum, hydrometeor optics and the original solver assets separately.

## 3. Perturbations and independent checks

`outputs/print_revision_20261114/mc_final_run.py` supplies the original profile-specific perturbations. `tmp/dec10_layer_mc.py` resolves the absorption changes by region. `rt_1217/run_rt.py` uses the archived master table, the statistical summary, prepared columns and prior draws for the SSA tests and extended 1,000-draw experiments. The four bin centres are −1.0, −0.5, 0 and +0.5 W m⁻². There are 279 profiles, including the 82 near-zero profiles.

Run the rt_1217 scripts from that directory in the solver environment. `python run_rt.py test` selects one column. Existing per-profile outputs are cached. A cache hit does not demonstrate that the solver ran. `audit_now/replay.py` is the independent archived replay check. `analyze.py` and `stats.py` process the resulting arrays. The separate solver benchmark in `audit_now/solver/` needs its external source audit, frozen model files, optical components and PythonicDISORT. Set DISORT_PYTHON to its Python executable if it uses a separate environment. The benchmark uses a protocol with script digests. Run its preparation step for a fresh experiment and retain the original protocol separately.

## 4. Statistical analysis

From the repository root, run `python reproduce.py INPUTS NEW_DIRECTORY`. Supply the 16 files listed in [the input inventory](statistics-inputs.sha256). Extra files are ignored. The program copies the verified inputs to a fresh directory and runs analyse, support, paired, partition, comparisons and verify_numerics in sequence. The extract, collect and ancillary scripts process the larger source archive separately.

The two top-level commands isolate numerical checks and statistical output. The five geometry helpers are in geometry_helpers.py. Original drive paths have been replaced by relative paths or the DISORT_PYTHON environment variable. Verification uses the original numerical tolerances.
