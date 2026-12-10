# Changelog

Changes to the `rnakinet` Python package (its commands, the
`rnakinet.kinetics` API and the packaged models).

## [Unreleased]

### Changed
- The commands form a chain: `rnakinet-score-reads` →
  `rnakinet-annotate-reads` → `rnakinet-calibrate-reads` →
  `rnakinet-sample-kinetics` → `rnakinet-differential-kinetics`. Each
  writes a record next to its output (`<output>.json`): the model and
  options used, and the records of its inputs.
- `rnakinet-inference` is now `rnakinet-score-reads`. The old name still
  works, with a deprecation warning.
- **Breaking:** the prediction table has the columns `read_id`,
  `mod_score` (was `5eu_mod_score`, as models may detect 5EU or 4SU) and
  `signal_len` (new: read length in signal samples). The read calls
  (`5eu_modified_prediction`), `--threshold` and `--log` are removed: a
  score is evidence, which `rnakinet-calibrate-reads` turns into labeled
  fractions. The record (`<output>.json`) holds the model's name or path,
  a checksum of its weights, its architecture and the options. Tables
  of earlier versions are refused by the later steps (rescore).
- **Breaking:** the prediction table has every read of the POD5 files
  (with `--read-ids`, every listed read found): reads outside the length
  limits (`--skip`, `--min-len`, `--max-len`) are written with an empty
  `mod_score` instead of being dropped, so they count for expression.
  The counts of scored, too short and too long reads are reported and
  recorded, with a warning above 20% unscored. A POD5 file reached twice,
  a read id in more than one file and an unreadable POD5 file are now
  errors (were silently merged or skipped). Read lengths are checked
  before the signal is loaded.
- Models that do not pad reads run with `--batch-size 1`, with a warning
  (larger batches failed).
- `--arch` takes a packaged architecture (`v3.0`) or `<file.py>:<class>`
  for an architecture outside the package.
- `--max-len` and `--crop` default to the architecture's values (class
  attributes `inference_max_len`, `inference_crop`; 0 if not set).
- Requires Python >= 3.10. Uses `lightning.pytorch` (Lightning >= 2.0)
  instead of `pytorch_lightning`. Tested on Python 3.10 to 3.14.
- **Breaking:** `rnakinet-predict-halflives` is now
  `rnakinet-sample-kinetics`. It takes the read table of
  `rnakinet-calibrate-reads` (`--reads`) and the column to count by
  (`--feature`, e.g. `transcript` or `gene`) instead of predictions and a
  transcriptome BAM, and writes one tab-separated table (`--output`)
  instead of a csv. Each feature's labeled fraction is estimated from its
  reads' log-likelihood ratios; `--use-uncalibrated` counts reads with a
  score above 0.5 instead (biased, see `rnakinet-calibrate-reads`).
  Columns: the feature, other read table columns with one value per
  feature (e.g. `gene_name`), `reads` (all reads, scored or not),
  `reads_scored` (new), and from the scored reads `reads_labeled`,
  `mean_score`, `fraction_called` (new: reads_labeled / reads_scored),
  `fraction_labeled` (was
  `percentage_modified`), `var_fraction_labeled`, `reads_effective` and
  `reads_labeled_effective` (new, calibrated only: the estimate's
  variance and binomial counts with that variance, near 0 or 1 with
  its 95% bound, used by the decay test of
  `rnakinet-differential-kinetics`), `decay_rate` (new),
  `half_life` (was `pred_t5`). Features with a fraction of 0 or 1 are
  kept, with empty rates (were dropped).

### Added
- `rnakinet-annotate-reads`: the read table, every read of
  `rnakinet-score-reads` (scored or not) with its features (e.g.
  transcript, gene) from a read assignment table (`--assignments`:
  `read_id` and feature columns, from any tool) or from a transcriptome
  alignment (`--transcriptome-bam`: each read's primary alignment, where
  secondary alignments were counted before; with `--gtf` or
  `--transcript-gene-table`, the genes, transcript ids matched with and
  without version suffix), and `assigned` (True if the read has a
  feature). Reports the share of reads assigned and warns below 50%
  (assignments of other reads, e.g. another run or basecalling).
- `rnakinet-calibrate-reads`: calibrated read scores. The run's score
  distribution is fitted against the model's score reference (densities
  of unlabeled and labeled read scores by read length, stored in the
  checkpoint): a shift and scale of the scores and a labeled share per
  length bin, on the assigned scored reads (`--fit-column`). Each scored
  read gets `llr`, its log-likelihood ratio of labeled vs unlabeled,
  which corrects for the run's false-positive rate and for read length
  without an unlabeled control run. The share of reads called labeled compresses
  differences between conditions, most for genes with short reads (in
  benchmarks, 0.4-0.8 of a true log fold change, 0.1-0.5 for ribosomal
  protein mRNAs; 0.93-1.02 calibrated). The model is given as in
  `rnakinet-score-reads` (`--model-name` or `--model-path`) and checked
  against the read table's record (`--skip-model-check` to proceed
  anyway). The fit is recorded in `<output>.json`. New modules
  `rnakinet.calibration` and `rnakinet.provenance`.
- `rnakinet-build-reference`: a copy of a model checkpoint with its score
  reference, from read tables of the runs it was trained on (labeled
  runs, each with an unlabeled run of the same batch); the weights are
  unchanged.
- `rnakinet-differential-kinetics`: synthesis and decay rates per condition
  and their log2 fold changes between two conditions, with a DESeq2 test
  of the read counts (all reads, scored or not; pydeseq2, new dependency),
  from the `rnakinet-sample-kinetics` tables of the samples in a sample
  sheet (labeling time per sample or `--tl`; `--min-reads` counts scored
  reads). Outputs a comparison table: fold changes, variances and
  p-values of expression, decay rate and synthesis rate, and the
  model's decay rates, half-lives and synthesis rates per condition.
  Decay: binomial model of the labeled reads with a complementary
  log-log link, quasi-likelihood F-test of one rate against one per
  condition, dispersion from the replicates moderated across genes with
  a trend over read depth and labeled fraction (as edgeR's glmQLFTest;
  without the trend, false positives ranged from 2% to 9% by fraction).
  The test holds when a condition's reads are all
  labeled or all unlabeled, without pseudocounts: there the rate is only
  bounded by the labeling time, so it and the fold change are empty, and
  `fraction_labeled_baseline` and `fraction_labeled_treatment` (pooled
  fractions) give the direction. Synthesis: DESeq2 plus decay log2 fold
  change.
  Replaces the lab's R script, whose binomial-only Wald tests ignored
  replicate variation and read count noise (in simulations, 16-54% false
  positives at p < 0.05 with replicate noise, 35% for synthesis without
  it; this test stays near 5%).
  A per-sample `norm` (e.g. total RNA per cell) divides the DESeq2 size
  factors, so global differences carry into both the expression test and
  the synthesis rates (the R script applied it to synthesis only).
- Python API `rnakinet.kinetics`: per-sample read counts (and read
  assignment from a transcriptome alignment), rate functions with
  variances, and the multi-sample steps (sample sheet, long table,
  DESeq2, per-sample rates, comparison) used by the commands.
- `--read-ids`: predict only the reads listed in a file, read directly from
  the raw POD5 files; reports how many listed reads were found and stops if
  none are.
- The `v3.0` architecture: reads batched at their own lengths (no padding
  seen by the model), trained with a positive-unlabeled loss and a run
  adversary. It scores reads of any length above `--min-len`, on their
  first 200k samples.
  For training, `adv_target` (e.g. `cell_line`, with `run_groups`) makes
  the adversary predict each read's group from labeled and control reads
  together instead of its run within each class.
- Packaged `v3.0` models, each with its score reference for
  `rnakinet-calibrate-reads`: `r10_5EU_v3.0` (5EU) and `r10_4SU_v3.0`
  (4SU or 4TU), trained on 5 cell lines (human HeLa, HEK293, IMR90,
  MCF10A; mouse 3T3).
- Model checkpoints can be release files rather than part of the git
  repository (the `v3.0` models: GitHub release `models-v3.0`). A
  packaged model missing from the installed package is downloaded on
  first use to `~/.cache/rnakinet` (or `$RNAKINET_MODEL_DIR`), with its
  checksum checked.
- `--crop`: score only the first CROP samples of longer reads.
- `--max-len 0`: no upper read length limit (not for padded
  architectures).
- `--arch-hyperparams`: build a `--model-path` model with the
  hyperparameters it was trained with (a JSON object).

### Fixed
- Inference no longer crashes when no reads pass the length filter; it
  writes an empty table and warns with the filter's bounds.
- A calibrated fraction at the boundary (every read of a feature more
  likely labeled, or unlabeled) is now exactly 1 or 0. It was
  1 - 2^-50 or 2^-50, giving a decay rate of about 35 / tl per hour or a
  half-life of about 10^15 hours that dominated means and linear
  correlations. The decay rate is now empty at a fraction of 0 too (was
  0), so both ends have empty rates and half-lives, as documented: the
  labeling time only bounds them.

### Removed
- **Breaking:** the R9 model `r9_5EU_v1.0` and the `v1.0` architecture
  (`--kit r9` is an error). For R9 data, use rnakinet 2.0.1.
- **Breaking:** the `r10_5EU_v2.0` model and the `v2.0` architecture;
  `--kit` is an error. For them, use rnakinet 2.0.1.
- The Snakemake training workflow, its scripts and environments,
  which moved to a separate repository.
- The `r10_5EU_v1.0` model. Its checkpoint could not be loaded (path
  without `.ckpt`, registered with the wrong architecture).
- FAST5 support code and the `ont-fast5-api` and `torchvision`
  dependencies.

## [2.0.1] - 2026-04-10

### Added
- `--version`.
- Default values are shown in `rnakinet-inference --help`.

### Fixed
- The `r10_5EU_v2.0` model pointed to a checkpoint file that did not exist;
  its checkpoint was renamed and replaced with the correct one.

### Changed
- Model descriptions in `--help`.

## [2.0.0] - 2026-04-10

### Added
- RNAkinet v2.0 architecture and the `r10_5EU_v2.0` model (R10, padded
  reads).
- `--model-name` to choose a packaged model (`r9_5EU_v1.0`,
  `r10_5EU_v1.0`, `r10_5EU_v2.0`), and `--model-path` with `--arch` for
  custom checkpoints.
- `--log` to write the inference parameters and the fraction of reads
  predicted modified.

### Changed
- **Breaking:** input is POD5 only, given with `--path` (files or
  directories, searched recursively). `--format` was removed; the hidden
  `--pod5-files` is deprecated in favor of `--path`.
- **Breaking:** `--kit` is deprecated in favor of `--model-name`
  (`--kit r9` maps to `r9_5EU_v1.0`, `--kit r10` to `r10_5EU_v2.0`).
- Status messages are printed to stderr.
- Depends on Lightning again (`lightning`, `torchmetrics`); looser version
  requirements; Python >= 3.8, < 3.13.

## [1.0.1] - 2025-02-15

### Added
- POD5 input: `--format pod5` (default `fast5`).

### Changed
- Requires `numpy` 1.24 (was 1.26).

## [1.0.0] - 2024-08-30

First stable release; same code as 0.1.29. The README was updated.

## [0.1.26] to [0.1.29] - 2024-08-29

### Added
- A model for the R10 chemistry: `--kit r9` (default) or `--kit r10`
  selects the packaged model, replacing `--checkpoint`.

### Fixed
- The R10 model's architecture, the `--kit` default and the inference
  script (0.1.27, 0.1.28).

### Changed
- Requires `numpy` 1.26 (0.1.29).

## [0.1.24] - 2023-12-22

### Added
- `--use-cpu` to run inference without a GPU.

## [0.1.23] - 2023-12-22

### Changed
- Requires PyTorch >= 2.0, <= 2.2, and Python >= 3.8, < 3.11.

## [0.1.20] to [0.1.22] - 2023-12-05

### Changed
- Inference runs on plain PyTorch; PyTorch Lightning is no longer a
  dependency. Python >= 3.7, < 3.11.

## [0.1.19] - 2023-11-07

### Changed
- Inference no longer writes Lightning logger output.

## [0.1.17] and [0.1.18] - 2023-11-06 to 2023-11-07

### Added
- The trained model is included in the package and used by default;
  `--checkpoint` is optional.

### Fixed
- The Python version requirement (>= 3.7, <= 3.10) and the package version
  number.

## [0.1.0] to [0.1.16] - 2023-10-31

Initial releases (packaging iterations on the same day). `rnakinet-inference`
predicts 5EU-labeled reads from FAST5 files (`--checkpoint` required), and
`rnakinet-predict-halflives` estimates transcript half-lives from the
predictions.

[Unreleased]: https://github.com/maragkakislab/rnakinet/compare/v2.0.1...HEAD
[2.0.1]: https://pypi.org/project/rnakinet/2.0.1/
[2.0.0]: https://pypi.org/project/rnakinet/2.0.0/
[1.0.1]: https://pypi.org/project/rnakinet/1.0.1/
[1.0.0]: https://pypi.org/project/rnakinet/1.0.0/
[0.1.26]: https://pypi.org/project/rnakinet/0.1.26/
[0.1.29]: https://pypi.org/project/rnakinet/0.1.29/
[0.1.24]: https://pypi.org/project/rnakinet/0.1.24/
[0.1.23]: https://pypi.org/project/rnakinet/0.1.23/
[0.1.20]: https://pypi.org/project/rnakinet/0.1.20/
[0.1.22]: https://pypi.org/project/rnakinet/0.1.22/
[0.1.19]: https://pypi.org/project/rnakinet/0.1.19/
[0.1.17]: https://pypi.org/project/rnakinet/0.1.17/
[0.1.18]: https://pypi.org/project/rnakinet/0.1.18/
[0.1.0]: https://pypi.org/project/rnakinet/0.1.0/
[0.1.16]: https://pypi.org/project/rnakinet/0.1.16/
