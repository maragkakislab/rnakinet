# RNAkinet

RNAkinet detects reads labeled with a nucleoside analog (5-ethynyluridine, 5EU, or 4-thiouridine, 4SU; 4SU models also apply to 4-thiouracil, 4TU) directly from the raw nanopore sequencing signal. Furthermore, it offers tools to calculate transcript and gene halflives and to compare RNA synthesis and decay rates between conditions.

# Usage

## Installation

```sh
pip install rnakinet
```

RNAkinet requires Python 3.10 or newer.

On older NVIDIA GPUs (e.g. V100), install a CUDA 12 build of PyTorch first: the default PyTorch build uses CUDA 13, which no longer supports them.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install rnakinet
```

## Predict labeled reads in POD5 files

```sh
rnakinet-inference --path <pod5_file_or_directory> --model-name <model_name> --output <predictions_name.csv>
```

This creates a csv file with columns `read_id` - the read id, `mod_score` - the raw prediction score from 0 to 1, `mod_prediction` - Boolean column, True if the read is predicted to be labeled by the model's analog (5EU or 4SU), False otherwise. Earlier versions named these columns `5eu_mod_score` and `5eu_modified_prediction`; `rnakinet-predict-halflives` accepts both.

Nvidia GPU is recommended to run this command. If you want to run inference on a CPU-only machine, use the `--use-cpu` option. This will substantially increase runtime.

FAST5 input is not currently supported. Support will be reimplemented in a future release; for now, inference can still be run by converting Fast5 reads to POD5 first.

Pass one or more POD5 files or directories via `--path`. Use `--model-name` to select a packaged pretrained model for your analog and flow-cell chemistry, for example `r9_5EU_v1.0` or `r10_5EU_v2.0`; `rnakinet-inference --help` lists all packaged models. The packaged models currently detect 5EU; other models (e.g. 4SU) can be used with `--model-path`.

Users who have trained their own RNAkinet models can use `--model-path` (must be used in conjunction with `--arch`) to run inference on custom models in place of `--model-name`.


## RNA kinetics

From the read predictions to half-lives per sample, and to synthesis and
decay rates compared between conditions:

1. `rnakinet-inference` (above): which reads are labeled.
2. Align the reads to the transcriptome.
3. `rnakinet-predict-halflives`, per sample: read counts, fraction labeled
   and half-life per transcript and gene.
4. `rnakinet-differential-kinetics`, all samples: synthesis and decay rates
   per condition and their differences between two conditions.

### Align the reads to the transcriptome

Align the basecalled reads (e.g. from Dorado) to a transcriptome FASTA
(cDNA sequences, e.g. Ensembl `*.cdna.all.fa`), for example:

```sh
dorado aligner transcriptome.fa calls.bam | samtools sort -o transcriptome.bam
samtools index transcriptome.bam
# or, from FASTQ
minimap2 -ax map-ont transcriptome.fa reads.fastq | samtools sort -o transcriptome.bam
```

Each read's primary alignment is used. The read ids must be those of the
POD5 files that `rnakinet-inference` scored.

For gene-level results, make a transcript-to-gene table from the
annotation (GTF) of the same transcriptome:

```sh
rnakinet-transcript-gene-table --gtf annotation.gtf.gz --output transcript_gene.tsv
```

Any tab-separated table with a header and columns `transcript` and `gene`
(optionally `gene_name`) works. Transcript ids are matched as in the BAM
and, failing that, without version suffix (`ENST00000456328.2` ->
`ENST00000456328`).

### Per sample: transcript and gene halflives

```sh
rnakinet-predict-halflives --predictions preds.csv \
    --transcriptome-bam transcriptome.bam --tl 2.0 \
    --transcript-gene-table transcript_gene.tsv \
    --output-transcript transcript_halflives.tsv \
    --output-gene gene_halflives.tsv
```

- `--tl`: the time, in hours, the cells were exposed to the analog (5EU or
  4SU).
- `--transcript-gene-table` and `--output-gene` are optional.
- `--threshold`: call a read labeled if its score is above this value,
  instead of using the calls of the model (`mod_prediction`).

The tables are tab-separated, one row per transcript (or gene):
`transcript` (or `gene`), `gene` and `gene_name` (if known), `reads` -
reads aligned to it, `reads_labeled` - reads called labeled,
`fraction_labeled`, `mean_score` - the mean score of its reads, and
`half_life` - in hours, -tl·ln(2)/ln(1 - fraction_labeled), assuming
steady state; empty when the fraction is 0 or 1. Gene rows pool the reads
of all the gene's transcripts.

The command reports predicted reads without an alignment and aligned
reads without a prediction. Score all reads of a sample if you compare
expression or synthesis between samples: read counts include only
predicted reads.

Halflives are the most reliable for transcripts and genes with high read
count. The following plots show correlation of halflives computed from RNAkinet predictions with experimentaly measured halflives [1] as we increase read count requirement.
We recommend users to acknowledge this and put more confidence in halflife predictions for transcripts with high read count, and less confidence for transcripts with low read count.

<img src="https://github.com/user-attachments/assets/b01b062a-1b64-4de4-b076-fb0c4ebb84e8" width="400" height="400">
<img src="https://github.com/user-attachments/assets/1c2c0dd7-3ee4-4806-81d0-a757b3ac8dcd" width="400" height="400">

[1] Eisen,T.J., Eichhorn,S.W., Subtelny,A.O., Lin,K.S., McGeary,S.E., Gupta,S. and Bartel,D.P. (2020) The Dynamics of Cytoplasmic mRNA Metabolism. Mol. Cell, 77, 786-799.e10.

### Several samples: compare conditions

Write a tab-separated sample sheet, one row per sample:

| sample | condition | path | tl |
|---|---|---|---|
| ctrl_1 | control | ctrl_1/gene_halflives.tsv | 2 |
| ctrl_2 | control | ctrl_2/gene_halflives.tsv | 2 |
| stress_1 | stress | stress_1/gene_halflives.tsv | 2 |
| stress_2 | stress | stress_2/gene_halflives.tsv | 2 |

with columns `sample`, `condition`, `path` (the sample's
`rnakinet-predict-halflives` table; all transcript level or all gene
level), and optionally `tl` (labeling time in hours; or give `--tl` for
all samples) and `norm`, a factor the normalized read counts are
multiplied by (e.g. cell counts per sample).

```sh
rnakinet-differential-kinetics --samples samples.tsv \
    --baseline control --treatment stress \
    --output-rates rates.tsv --output-comparison comparison.tsv
```

For each transcript or gene and sample, with p its fraction of reads
labeled, the decay rate is -ln(1 - p)/tl and the synthesis rate is its
DESeq2-normalized read count (times `norm`) times the decay rate.
Transcripts or genes with fewer than `--min-reads` reads (default 1) in
any sample are left out. Samples of other conditions in the sheet are
used by DESeq2 only.

- `rates.tsv`: per transcript or gene and condition, the mean and SD over
  the samples of the synthesis (`synthrate`, `sd_synth`) and decay rates
  (`decayrate`, `sd_decayrate`).
- `comparison.tsv`: per transcript or gene, the log2 fold change of each
  rate, treatment over baseline (`log2fc_synth`, `log2fc_decayrate`), its
  variance (`varlog2fc_*`), Wald p-value (`p_*`) and Benjamini-Hochberg
  adjusted p-value (`padj_*`); the mean rates in each condition; and the
  DESeq2 results for the read counts (`baseMean`, `log2FoldChange`,
  `lfcSE`, `stat`, `pvalue`, `padj`).

The rate variances are binomial, within each sample: differences between
replicates do not enter the rate tests. Rates are left empty where all
reads of a sample are labeled.

### From Python

The commands are thin wrappers around `rnakinet.kinetics`, which can be
used directly, e.g. to apply your own statistics:

```python
from rnakinet import kinetics

# per sample
reads = kinetics.assign_reads(
    kinetics.read_predictions('preds.csv'),
    kinetics.read_alignments('transcriptome.bam'),
    kinetics.read_transcript_gene_table('transcript_gene.tsv'))
genes = kinetics.add_half_lives(kinetics.count_reads(reads, 'gene'), tl=2)

# several samples: one long table, rates per sample, comparison
long = kinetics.load_samples(kinetics.read_sample_sheet('samples.tsv'))
long, expression = kinetics.expression_test(long, 'control', 'stress')
rates = kinetics.sample_rates(long)
comparison = kinetics.compare(rates, 'control', 'stress')
```

The rate functions (`decay_rate`, `half_life`, `synthesis_rate` and their
variances) take arrays of fractions labeled, read counts and labeling
times.

# Model training

The models are trained and evaluated with a separate Snakemake workflow,
which is not part of this package.

# Cite

Vlastimil Martinek, Jessica Martin, Cedric Belair, Matthew J Payea, Sulochan Malla, Panagiotis Alexiou, Manolis Maragkakis, Deep learning and direct sequencing of labeled RNA captures transcriptome dynamics, NAR Genomics and Bioinformatics, Volume 6, Issue 3, September 2024, lqae116, https://doi.org/10.1093/nargab/lqae116
