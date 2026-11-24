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

1. `rnakinet-inference`: score the reads of each sample.
2. Align the reads to the transcriptome.
3. `rnakinet-sample-kinetics`: per sample, read counts, fraction labeled,
   decay rate and half-life per transcript and gene.
4. `rnakinet-differential-kinetics`: across samples, synthesis and decay
   rates per condition and their differences between two conditions.

## 1. Predict labeled reads

```sh
rnakinet-inference \
    --path <pod5_file_or_directory> \
    --model-name <model> \
    --output preds.csv
```

- `--path`: one or more POD5 files or directories.
- `--model-name`: a packaged model, e.g. `r10_5EU_v2.0`
  (`rnakinet-inference --help` lists them).

A GPU is recommended. Output columns:

- `read_id`
- `mod_score`: prediction score from 0 (unlabeled) to 1 (labeled).
- `mod_prediction`: True if the read is called labeled.

## 2. Align the reads to the transcriptome

Align the basecalled reads to a transcriptome (cDNA) FASTA, e.g.:

```sh
dorado aligner transcriptome.fa calls.bam | samtools sort -o transcriptome.bam
samtools index transcriptome.bam
```

or `minimap2 -ax map-ont transcriptome.fa reads.fastq`. Each read's
primary alignment is used.

For gene-level results, make a transcript-to-gene table from the matching
annotation:

```sh
rnakinet-transcript-gene-table --gtf annotation.gtf.gz --output transcript_gene.tsv
```

Any tab-separated table with columns `transcript` and `gene` (optionally
`gene_name`) works; transcript ids are matched with or without version.

## 3. Kinetics per sample

```sh
rnakinet-sample-kinetics \
    --predictions preds.csv \
    --transcriptome-bam transcriptome.bam \
    --tl 2 \
    --transcript-gene-table transcript_gene.tsv \
    --output-transcript transcript_kinetics.tsv \
    --output-gene gene_kinetics.tsv
```

- `--tl`: labeling time in hours.
- `--transcript-gene-table`, `--output-gene`: optional, for the gene table.
- `--threshold`: call reads labeled above this score instead of using the
  model's calls.

Output columns (one row per transcript or gene):

- `transcript` or `gene`; `gene`, `gene_name` if known.
- `reads`: number of reads aligned.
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
- `path`: the sample's table from step 3 (all transcript or all gene tables).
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

`rates.tsv`, per transcript or gene and condition (long format):

- `decay_rate`, `sd_decay_rate`: mean and SD of the samples' decay rates.
- `half_life`: half-life of the mean decay rate.
- `synthesis_rate`, `sd_synthesis_rate`: mean and SD of the samples'
  synthesis rates.

`comparison.tsv`, per transcript or gene, treatment vs baseline:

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

reads = kinetics.assign_reads(
    kinetics.read_predictions('preds.csv'),
    kinetics.read_alignments('transcriptome.bam'),
    kinetics.read_transcript_gene_table('transcript_gene.tsv'))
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
