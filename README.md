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

1. `rnakinet-call-reads`: score the reads of each sample and call them
   labeled or unlabeled.
2. Assign reads to transcripts or genes (your choice of tool, or
   `rnakinet-assign-reads` for a transcriptome alignment).
3. `rnakinet-sample-kinetics`: per sample, read counts, fraction labeled,
   decay rate and half-life per transcript or gene.
4. `rnakinet-differential-kinetics`: across samples, synthesis and decay
   rates per condition and their differences between two conditions.

## 1. Predict labeled reads

```sh
rnakinet-call-reads \
    --path <pod5_file_or_directory> \
    --model-name <model> \
    --output preds.csv
```

- `--path`: one or more POD5 files or directories.
- `--model-name`: a packaged model, e.g. `r10_5EU_v2.0`
  (`rnakinet-call-reads --help` lists them).

A GPU is recommended. Output columns:

- `read_id`
- `mod_score`: prediction score from 0 (unlabeled) to 1 (labeled).
- `mod_prediction`: True if the read is called labeled.

## 2. Assign reads to transcripts and genes

To calculate kinetic rates a tab-separated table assigning each read to a 
feature (e.g. gene or transcript) is needed:
a `read_id` column and one or more feature columns, e.g.

| read_id | transcript | gene | gene_name |
|---|---|---|---|
| 0a1b2c... | ENSMUST00000193812.2 | ENSMUSG00000102693 | 4933401J01Rik |

One row per read; reads without a feature are left out or have an empty
cell. Any tool that assigns reads works. For a transcriptome alignment,
e.g.

```sh
dorado aligner transcriptome.fa calls.bam | samtools sort -o transcriptome.bam
samtools index transcriptome.bam
```

`rnakinet-assign-reads` takes each read's primary alignment and, with the
matching annotation, its gene:

```sh
rnakinet-assign-reads \
    --transcriptome-bam transcriptome.bam \
    --gtf annotation.gtf.gz \
    --output assignments.tsv
```

- `--gtf` or `--transcript-gene-table` (columns `transcript`, `gene`,
  optionally `gene_name`): optional, for the gene columns. Transcript ids
  are matched with or without version.

For a genome alignment, e.g. featureCounts `-L -R CORE` gives each read's
gene:

```sh
awk -v OFS='\t' 'BEGIN {print "read_id", "gene"}
    $2 == "Assigned" {print $1, $4}' reads.bam.featureCounts > assignments.tsv
```

## 3. Kinetics per sample

```sh
rnakinet-sample-kinetics \
    --predictions preds.csv \
    --assignments assignments.tsv \
    --feature gene \
    --tl 2 \
    --output gene_kinetics.tsv
```

- `--feature`: the assignments column to count reads by, e.g.
  `transcript` or `gene`; run once per feature for several tables.
- `--tl`: labeling time in hours.
- `--threshold`: call reads labeled above this score instead of using the
  model's calls.

Output columns (one row per feature):

- the feature, e.g. `gene`; other assignment columns with one value per
  feature, e.g. `gene_name`.
- `reads`: number of reads assigned.
- `reads_labeled`: number of reads called labeled.
- `mean_score`
- `fraction_labeled`
- `decay_rate`: per hour, -ln(1 - fraction_labeled)/tl at steady state;
  empty if the fraction is 1.
- `half_life`: hours, ln(2)/decay_rate; empty if the fraction is 0 or 1.

## 4. Compare conditions

Sample sheet (tab-separated):

| sample | condition | path | tl |
|---|---|---|---|
| ctrl_1 | control | ctrl_1/gene_kinetics.tsv | 2 |
| ctrl_2 | control | ctrl_2/gene_kinetics.tsv | 2 |
| stress_1 | stress | stress_1/gene_kinetics.tsv | 2 |
| stress_2 | stress | stress_2/gene_kinetics.tsv | 2 |

- `sample`: the sample name.
- `condition`: its condition.
- `path`: the sample's table from step 3 (all of the same feature).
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
    --output-rates rates.tsv \
    --output-comparison comparison.tsv
```

`rates.tsv`, per feature and condition (long format):

- `decay_rate`, `sd_decay_rate`: mean and SD of the samples' decay rates.
- `half_life`: half-life of the mean decay rate.
- `synthesis_rate`, `sd_synthesis_rate`: mean and SD of the samples'
  synthesis rates.

`comparison.tsv`, per feature, treatment vs baseline:

- `log2fc_*`, `var_log2fc_*`, `p_*`, `padj_*`: log2 fold change, its
  variance, p-value and Benjamini-Hochberg adjusted p-value, for:
  - `expression`: DESeq2 test of the read counts.
  - `decay_rate`: binomial model of the labeled reads (complementary
    log-log link) with replicate variation (dispersion moderated across
    genes). Half-lives change by the inverse.
  - `synthesis_rate`: expression plus decay rate fold change.
- `expression_mean`, `expression_baseline`, `expression_treatment`: mean
  normalized read counts, overall and per condition.
- `decay_rate_*`, `half_life_*`: decay rate and half-life per condition,
  from the model.
- `synthesis_rate_*`: per condition, expression times decay rate.
- `dispersion_decay_rate`, `df_decay_rate`: moderated dispersion and
  degrees of freedom of the decay test.

## From Python

The commands wrap `rnakinet.kinetics`:

```python
from rnakinet import kinetics

counts = kinetics.count_reads(
    kinetics.read_predictions('preds.csv'),
    kinetics.read_assignments('assignments.tsv'), 'gene')
genes = kinetics.add_rates(counts, tl=2)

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
