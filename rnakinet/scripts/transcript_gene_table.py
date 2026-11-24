"""Transcript-to-gene table for rnakinet-predict-halflives from a GTF
(Ensembl, GENCODE or similar): columns transcript, gene, gene_name, one
row per transcript. Transcript ids get their version appended when the
GTF gives it separately (Ensembl transcript_version), as in Ensembl cDNA
FASTA headers; rnakinet-predict-halflives also matches ids without
versions."""
import argparse
import gzip
import re
import sys

ATTRIBUTE = re.compile(r'(\S+) "([^"]*)"')


def transcripts(lines):
    """(transcript, gene, gene_name) of each transcript or exon line,
    first occurrence of each transcript."""
    seen = set()
    for line in lines:
        if line.startswith('#'):
            continue
        fields = line.rstrip('\n').split('\t')
        if len(fields) < 9 or fields[2] not in ('transcript', 'exon'):
            continue
        attrs = dict(ATTRIBUTE.findall(fields[8]))
        transcript = attrs.get('transcript_id')
        if not transcript or transcript in seen:
            continue
        seen.add(transcript)
        version = attrs.get('transcript_version')
        if version and not transcript.endswith(f'.{version}'):
            transcript = f'{transcript}.{version}'
        yield transcript, attrs.get('gene_id', ''), attrs.get(
            'gene_name', '')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gtf', required=True,
                        help='annotation GTF (optionally gzipped)')
    parser.add_argument('--output', required=True,
                        help='transcript-gene table (tsv)')
    args = parser.parse_args(argv)

    opener = gzip.open if args.gtf.endswith('.gz') else open
    n = 0
    with opener(args.gtf, 'rt') as gtf, open(args.output, 'w') as out:
        out.write('transcript\tgene\tgene_name\n')
        for row in transcripts(gtf):
            out.write('\t'.join(row) + '\n')
            n += 1
    if n == 0:
        sys.exit(f'no transcript_id attributes found in {args.gtf}')
    print(f'{n} transcripts', file=sys.stderr)


if __name__ == '__main__':
    main()
