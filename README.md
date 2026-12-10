# RNAkinet

RNAkinet detects nanopore reads labeled with a nucleoside analog (5EU or
4SU; 4SU models also detect 4TU) directly from the raw signal, and
computes RNA half-lives and synthesis and decay rates from them.

# Installation

```sh
pip install rnakinet
```

Requires Python 3.10 or newer. On older NVIDIA GPUs (e.g. V100), first
install a CUDA 12 build of PyTorch:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install rnakinet
```

# Usage

1. `rnakinet-score-reads`: score the reads of each sample.
2. `rnakinet-annotate-reads`: add each read's transcript or gene.
3. `rnakinet-calibrate-reads`: calibrate the scores for the run and read
   length.
4. `rnakinet-sample-kinetics`: per sample, read counts, fraction labeled,
   decay rate and half-life per transcript or gene.
5. `rnakinet-differential-kinetics`: across samples, synthesis and decay
   rates per condition and their differences between two conditions.

Each command writes a record next to its output (`<output>.json`): the
model and options used, and the records of its inputs. Steps 3 and later
check that the reads were scored by the model they are given.

## 1. Score reads

```sh
rnakinet-score-reads \
    --path <pod5_file_or_directory> \
    --model-name <model> \
    --output preds.csv
```

- `--path`: one or more POD5 files or directories.
- `--model-name`: a packaged model (below); or `--model-path` and
  `--arch` for another checkpoint.

Packaged models (ONT R10 direct RNA):

- `r10_5EU_v3.0`: 5EU.
- `r10_4SU_v3.0`: 4SU or 4TU.
The earlier models (`r9_5EU_v1.0` for R9, `r10_5EU_v2.0`) and their
architectures were removed in 3.0; for them, use rnakinet 2.0.1.

A packaged model missing from the installed package (e.g. a v3.0 model
in a git checkout) is downloaded on first use from its GitHub release
(`models-v3.0`) to `~/.cache/rnakinet`, or to `$RNAKINET_MODEL_DIR` if
set. Without internet access, download the file elsewhere and put it in
that directory.

A GPU is recommended. The table has every read of the POD5 files (with
`--read-ids`, every listed read found in them):

- `read_id`
- `mod_score`: score from 0 (unlabeled) to 1 (labeled). A score is
  evidence, not a call: step 3 calibrates it. Empty for reads outside
  the model's length limits (`--skip`, `--min-len`, `--max-len`; for v3.0
  models, reads under 10,000 signal samples): they are counted for
  expression but not for kinetics.
- `signal_len`: read length in signal samples.

The counts of scored, too short and too long reads are reported and
recorded; a warning is given when over 20% of the reads are not scored.
A POD5 file reached twice (e.g. a directory and a file in it), a read
id in more than one file and an unreadable file are errors. Tables of
rnakinet < 3.0 are not accepted by the later steps: rescore them.

## 2. Annotate reads

The read table joins the scores with a table assigning reads to
features (e.g. gene or transcript): a `read_id` column and one or more
feature columns, from any tool, e.g.

| read_id | transcript | gene | gene_name |
|---|---|---|---|
| 0a1b2c... | ENSMUST00000193812.2 | ENSMUSG00000102693 | 4933401J01Rik |

One row per read; reads without a feature are left out or have an empty
cell.

```sh
rnakinet-annotate-reads \
    --reads preds.csv \
    --assignments assignments.tsv \
    --output reads.tsv
```

For a genome alignment, e.g. featureCounts `-L -R CORE` gives each read's
gene:

```sh
awk -v OFS='\t' 'BEGIN {print "read_id", "gene"}
    $2 == "Assigned" {print $1, $4}' reads.bam.featureCounts > assignments.tsv
```

Alternatively, `--transcriptome-bam` assigns each read to the transcript
of its primary alignment and, with `--gtf` or `--transcript-gene-table`
(columns `transcript`, `gene`, optionally `gene_name`), to its gene;
transcript ids are matched with or without version:

```sh
dorado aligner transcriptome.fa calls.bam | samtools sort -o transcriptome.bam
samtools index transcriptome.bam
rnakinet-annotate-reads \
    --reads preds.csv \
    --transcriptome-bam transcriptome.bam \
    --gtf annotation.gtf.gz \
    --output reads.tsv
```

The read table has every read of step 1: the feature columns (empty for
reads without one), `mod_score`, `signal_len` and `assigned` (True if
the read has a feature). The share of reads assigned is reported; below
50%, a warning asks to check that the assignments are of these reads.

## 3. Calibrate reads

```sh
rnakinet-calibrate-reads \
    --reads reads.tsv \
    --model-name <model> \
    --output reads_calibrated.tsv
```

- `--model-name` or `--model-path`: the model that scored the reads
  (step 1); its checkpoint holds the model's score reference.
- `--fit-column`: True/False column of the read table selecting the
  reads the run is fitted on (default `assigned`). Only scored reads are
  fitted and get an `llr`.
- `--skip-model-check`: proceed although the reads' record names another
  model or is missing.

Why calibrate: the share of reads a model calls labeled is not the
labeled fraction. Unlabeled reads score above a threshold at a rate that
differs between runs and is higher for short reads, and short labeled
reads are missed more often. Ratios of called fractions between
conditions are therefore compressed toward 1, most for genes with short
reads.

The run's score distribution is fitted against the model's score
reference (score densities of unlabeled and labeled reads by read
length, from the runs the model was trained on): a shift and a scale of
the scores for the run and its labeled share per length bin. Each read
then gets `llr`, the log-likelihood ratio of labeled vs unlabeled given
its score and length, from which step 4 estimates each feature's labeled
fraction. No unlabeled control run is needed. The fit is recorded in
`<output>.json` (`calibrate_reads`).

A model's score reference is made once, by its developers, with
`rnakinet-build-reference`, from a table of the model's training runs
(scored on reads it did not train on): `run`, `kind` (`labeled` or
`unlabeled`), `control` (for a labeled run, the unlabeled run of the
same batch) and `reads` (the run's read table from step 2). It writes a
copy of the checkpoint with the reference; the weights are unchanged.

## 4. Kinetics per sample

```sh
rnakinet-sample-kinetics \
    --reads reads_calibrated.tsv \
    --feature gene \
    --tl 2 \
    --output gene_kinetics.tsv
```

- `--feature`: the read table column to count reads by, e.g.
  `transcript` or `gene`; run once per feature for several tables.
- `--tl`: labeling time in hours.
- `--use-uncalibrated`: count scored reads with a score above 0.5 as
  labeled instead of using `llr` (e.g. for models without a score
  reference). These fractions are biased (see step 3).

Output columns (one row per feature):

- the feature, e.g. `gene`; other read table columns with one value per
  feature, e.g. `gene_name`.
- `reads`: number of reads, scored or not (expression).
- `reads_scored`: reads with a score; the columns below use only these.
- `reads_labeled`: reads with a score above 0.5.
- `mean_score`
- `fraction_called`: reads_labeled / reads_scored.
- `fraction_labeled`: the maximum likelihood labeled fraction from the
  reads' `llr`; with `--use-uncalibrated`, fraction_called.
- calibrated only: `var_fraction_labeled` (its variance), and
  `reads_effective` and `reads_labeled_effective` (binomial counts with
  that variance; the decay test of step 5 uses them). Near a fraction of
  0 or 1 they match the estimate's 95% bound instead, as the binomial
  variance vanishes there while the estimate's does not.
- `decay_rate`: per hour, -ln(1 - fraction_labeled)/tl at steady state;
  empty if the fraction is 0 or 1 (the labeling time only bounds it).
- `half_life`: hours, ln(2)/decay_rate; empty if the fraction is 0 or 1.

## 5. Compare conditions

Sample sheet (tab-separated):

| sample | condition | path | tl |
|---|---|---|---|
| ctrl_1 | control | ctrl_1/gene_kinetics.tsv | 2 |
| ctrl_2 | control | ctrl_2/gene_kinetics.tsv | 2 |
| stress_1 | stress | stress_1/gene_kinetics.tsv | 2 |
| stress_2 | stress | stress_2/gene_kinetics.tsv | 2 |

- `sample`: the sample name.
- `condition`: its condition.
- `path`: the sample's table from step 4 (all of the same feature, and
  all calibrated or all `--use-uncalibrated`; tables of rnakinet < 3.0,
  without `reads_scored`, are refused).
- `tl` (optional): labeling time in hours; or `--tl` for all samples.
- `norm` (optional): relative scaling of each library that restores global
  differences DESeq2 normalization removes, e.g. total RNA per cell when
  libraries are made from equal RNA amounts (relative values suffice, e.g.
  1 for controls). DESeq2 size factors are divided by it, so it affects
  the expression test and synthesis rates. Without it, both assume most
  genes do not change.

```sh
rnakinet-differential-kinetics \
    --samples samples.tsv \
    --baseline control \
    --treatment stress \
    --output-comparison comparison.tsv
```

`--min-reads`: keep features with at least this many scored reads in
every sample (default 1). Expression is tested on all their reads.

`comparison.tsv`, per feature, treatment vs baseline:

- `log2fc_*`, `var_log2fc_*`, `p_*`, `padj_*`: log2 fold change, its
  variance, p-value and Benjamini-Hochberg adjusted p-value, for:
  - `expression`: DESeq2 test of the read counts (all reads).
  - `decay_rate`: quasi-likelihood F-test of a binomial model of the
    labeled reads (the effective counts of calibrated tables): one rate
    against one per condition, with replicate variation (dispersion
    moderated across genes, trending with read depth and labeled
    fraction). Half-lives change by the inverse. In simulations, genes
    with a calibrated sample at a fraction of 0 or 1 have about twice
    the nominal false positives (10% at p < 0.05), other genes the
    nominal rate. A
    condition whose reads are all labeled or all unlabeled is tested
    too (e.g. half against all labeled), but its rate is only bounded
    by the labeling time, so the fold change is empty: see
    `fraction_labeled_*` for the direction.
  - `synthesis_rate`: expression plus decay rate fold change.
- `expression_mean`, `expression_baseline`, `expression_treatment`: mean
  normalized read counts, overall and per condition.
- `decay_rate_*`, `half_life_*`: decay rate and half-life per condition,
  from the model (the condition's reads pooled, so deeper samples weigh
  more); empty if its fraction is 0 or 1. The rates' ratio is the fold
  change. Each sample's own rate is in its `rnakinet-sample-kinetics`
  table.
- `fraction_labeled_*`: labeled fraction per condition, pooled over its
  samples (effective counts).
- `synthesis_rate_*`: per condition, expression times decay rate.
- `dispersion_decay_rate`, `df_decay_rate`: moderated dispersion and
  denominator degrees of freedom of the decay test.

## From Python

The commands wrap `rnakinet.kinetics`:

```python
from rnakinet import calibration, kinetics
from rnakinet.models import model_loader

reads = kinetics.annotate_reads(
    kinetics.read_predictions('preds.csv'),
    kinetics.read_assignments('assignments.tsv'))
reference = model_loader.checkpoint_reference(
    model_loader.load_checkpoint('model.ckpt'))
scored = reads[reads['mod_score'].notna()]
fit = calibration.fit_run(reference, scored['mod_score'],
                          scored['signal_len'])
reads.loc[scored.index, 'llr'] = calibration.log_likelihood_ratio(
    reference, fit, scored['mod_score'], scored['signal_len'])
genes = kinetics.add_rates(kinetics.count_reads(reads, 'gene'), tl=2)

long = kinetics.load_samples(kinetics.read_sample_sheet('samples.tsv'))
long, expression = kinetics.expression_test(long, 'control', 'stress')
rates = kinetics.sample_rates(long)
comparison = kinetics.compare(rates, 'control', 'stress', expression)
```

# Cite

Vlastimil Martinek, Jessica Martin, Cedric Belair, Matthew J Payea,
Sulochan Malla, Panagiotis Alexiou, Manolis Maragkakis. Deep learning and
direct sequencing of labeled RNA captures transcriptome dynamics. NAR
Genomics and Bioinformatics 6(3), lqae116 (2024).
https://doi.org/10.1093/nargab/lqae116
