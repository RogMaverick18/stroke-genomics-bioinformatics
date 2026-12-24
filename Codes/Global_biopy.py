from Bio import pairwise2
from Bio.pairwise2 import format_alignment

sequence_1 = "ATCGT"
sequence_2 = "ACGT"

match_reward = 1
mismatch_penalty = -1
gap_open = -2
gap_extend = -2

alignments = pairwise2.align.globalms(sequence_1, sequence_2, match_reward, mismatch_penalty, gap_open, gap_extend)

for alignment in alignments:
    print(format_alignment(*alignment))

alignment = alignments[0]
alignment_score = alignment[2]

print(f"Alignment Score: {alignment_score}")