from Bio import pairwise2
from Bio.pairwise2 import format_alignment

def smith_waterman_biopython(seqA, seqB, match=1, mismatch=-1, gap_open=-2, gap_extend=-2):

    alignments = pairwise2.align.localms(seqA, seqB, match, mismatch, gap_open, gap_extend)

    for alignment in alignments:
        print(format_alignment(*alignment))

    alignment = alignments[0]
    alignment_score = alignment[2]

    print(f"Alignment Score: {alignment_score}")

    return alignments

seqA = 'ATGCT'
seqB = 'AGCT'
alignments = smith_waterman_biopython(seqA, seqB)