# BayesianEstimationTool (BET)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23431103.svg)](https://doi.org/10.5281/zenodo.23431103)

BayesianEstimationTool fits population-level parameters and individual-specific latent variables with NumPyro inference methods.

## Installation and examples

BET requires Python 3.10 or newer. Install from [PyPI](https://pypi.org/project/BayesianEstimationTool/):

```bash
python -m pip install BayesianEstimationTool
```

Copy the bundled runnable examples and PDF/Markdown documentation into an editable `BET-Examples/` folder in your current directory:

```bash
python -m BayesianEstimationTool.ExampleInstaller
```

Run an example with `python BET-Examples/1_SimpleExampleNuts.py`. The installer creates a `Documentation/` subfolder with the manual and cheatsheet in Markdown and PDF; it does not download from GitHub or overwrite an existing `BET-Examples/` folder.

[Separate-data SVI example](Examples/7_SeparateDataExampleSvi.py) duplicates the indexed [SVI example](Examples/2_SimpleExampleSvi.py) with identical synthetic data, settings and seed, but constructs the estimator from training data alone and supplies held-out data directly to `Estimate`. Compare the three reported scores; equivalence is expected and runtime verification is pending.

## Documentation

Start here:

- **[Manual (Markdown)](docs/Manual.md)** — model contracts, likelihoods, masking, JAX modeling, inference, persistence, and testing.
- **[Manual (PDF)](docs/Manual.pdf)** — printable manual. If GitHub cannot preview the PDF, download it to view locally.
- **[Cheatsheet (Markdown)](docs/Cheatsheet.md)** — compact API reference and common workflows.
- **[Cheatsheet (PDF)](docs/Cheatsheet.pdf)** — one-page printable reference. If GitHub cannot preview the PDF, download it to view locally.

## Installation details

To copy examples to a different parent directory:

```bash
python -m BayesianEstimationTool.ExampleInstaller ~/Documents
```

## Alternative installation methods

Alternatively, install the latest source directly from GitHub:

```bash
python -m pip install "git+https://github.com/rafaelrbravo/BayesianEstimationTool.git"
```

You can also download a wheel (`.whl`) or source archive (`.tar.gz`) from [GitHub Releases](https://github.com/rafaelrbravo/BayesianEstimationTool/releases) and install it with `python -m pip install PATH_TO_DOWNLOADED_FILE`.

Verify installation:

```bash
python -c "import BayesianEstimationTool as bet; print(bet.Estimator)"
```

For editable development from a source checkout, run `python -m pip install -e .` in the repository root. The conda recipe in `conda-recipe/meta.yaml` is for local builds; BET is not yet published on conda-forge.

See the manual for the minimal model and training examples.

## Project organization and development checkpoint

- The manual and runnable examples are the authoritative API guidance; keep them synchronized using `tests/check_manual_examples.py`.
- Keep installation instructions and citation version-independent. Bundle synthetic examples and Markdown/PDF documentation in distributions.
- `.github/workflows/release.yml` handles distribution builds and tag-based publishing; manual builds are for validation. Verify release assets and PyPI publication before declaring a release complete.
- Documentation PDF refresh is the sole automated PDF writer; cancel superseded validation builds, but do not interrupt release publication.
- Paper-specific propofol and PSA research belongs in [PatientPrediction](https://github.com/rafaelrbravo/PatientPrediction), not the BET package.

### Current development priorities — 2026-12-22

- **Scalar estimation inputs:** Estimate and Load accept Python and NumPy numeric scalars in external dictionaries, converting them internally without mutating caller data. Regression coverage compares scalar and array results and checks input preservation. Documentation updated; all five CI workflows passed, including PDF publication. Ready for v2.0.1.

- **Estimate API:** use `Train(TrainLikelihoodFn, Method, trainDataIdxs=None, ...)` for population learning (all individuals by default) and `Estimate` for individual inference, consistent with the Estimator class and BayesianEstimationTool name. Indexed inference API and state renamed to Estimate; extended `Estimate(estimateData, ...)` to accept integer indices or an external dictionary (single individual or batch). External dictionaries must match original data keys; infer single versus batch from array ranks and normalize single individuals to a leading axis of size one. Store external data separately in `_estimateData`, use `_GetEstimateData()` for both sources, clear it with estimation state, and use `saveTrainData=True` to save the entire original dataset without reindexing, and add independent `saveEstimateData=False` serialization with restoration on load. Preserve training data and population posterior. CI run 51191518109 reported 39 passed, 3 failing tests due to stale Train positional calls and `_testModelOut` references; these test references have been corrected. Corrected regression suite and latest PDF refresh passed; pre-rename saved-record compatibility remains unverified.
- **Post-refactor audit:** shared estimation path and independent persistence flags are structurally consistent. Agreed: append optional `estimateData=None` to Load, mirroring `data`; reuse Estimate input normalization for external dictionaries, preserve saved posterior and validate alignment with saved estimation results. Implemented with explicit rejection when no estimation exists and saved individual-count validation; Latest regression, package smoke, documentation consistency and PDF refresh workflows passed. Remaining decisions: explicitly address pre-rename saved records; Manual and cheatsheet now explain indexed and external estimation inputs, including rank normalization and the separate-data example; latest documentation build and consistency checks passed; PDF refresh failed after the manual edit due to a concurrent README commit; refresh workflow now regenerates from current main and retries non-forced publication up to five times. Revised PDF refresh workflow passed (51230353602), including one-page validation and publication. Audit: estimation count consolidated into estimation parameters; legacy records without count require fallback, and failed-inference state handling is intentionally unchanged because exceptions normally terminate execution. Added single-individual restoration regression coverage; regression suite (51217285182) and package smoke test (51217285108) passed. Code refactor complete; v2.0.0 release workflow passed (51230783974). Metadata-only restoration is low priority. Clarify explicit Load data precedence and ordering. Separately review elementwise median Cholesky factors for validity in correlated-local models. Verify indexed/separate-data numerical equivalence before release.
- **SVI performance:** retain progress bars by default. Historical profiling of the simple 10,000-step tutorial found approximately 11 seconds of NumPyro loss-history stacking overhead after the progress bar; disabling it reduced combined train/test SVI run time from about 28 to 5 seconds with essentially unchanged scores in that test. Use `progressBar=False` for unusually fast analytical examples, not as general advice. Diagnostic monkeypatches are not production code.
- **Verification:** inspect current source, tests, documentation and workflow results before changing APIs or publishing. Historical release and PDF-build status is not a substitute for current verification.

This README is the project index and development checkpoint. Consolidate current decisions and unresolved work here; keep detailed technical guidance in the manual, examples and tests.

## How to cite

If you use BET in your research, please cite:

Bravo, R., Tercan, B., Lima, E., Aguilar, B., & Yankeelov, T. (2026). *BayesianEstimationTool* [Computer software]. https://doi.org/10.5281/zenodo.23431103

This DOI identifies all versions of BET. GitHub also provides a **Cite this repository** option using [CITATION.cff](CITATION.cff).
