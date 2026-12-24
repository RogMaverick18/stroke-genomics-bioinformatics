from Bio import Align
import numpy as np

def needleman_wunsch_biopython(seq1, seq2, match=1, mismatch=-1, gap_open=-2, gap_extend=-2):
    # Create an aligner object
    aligner = Align.PairwiseAligner()
    
    # Set the scoring parameters
    aligner.match_score = match
    aligner.mismatch_score = mismatch
    aligner.open_gap_score = gap_open
    aligner.extend_gap_score = gap_extend
    
    # Get the lengths of the sequences
    m, n = len(seq1), len(seq2)
    
    # Initialize the score matrix
    score_matrix = np.zeros((m+1, n+1))
    
    # Fill the score matrix
    for i in range(m+1):
        for j in range(n+1):
            if i == 0:
                score_matrix[i][j] = j * gap_open
            elif j == 0:
                score_matrix[i][j] = i * gap_open
            else:
                match_score = score_matrix[i-1][j-1] + (match if seq1[i-1] == seq2[j-1] else mismatch)
                delete = score_matrix[i-1][j] + gap_open
                insert = score_matrix[i][j-1] + gap_open
                score_matrix[i][j] = max(match_score, delete, insert)
    
    # Display the Score Matrix
    print("Score Matrix:")
    print(score_matrix)
    print()
    
    # Traceback matrix
    traceback_matrix = np.full((m+1, n+1), '', dtype=object)
    
    # Traceback
    i, j = m, n
    traceback_matrix[i][j] = '*'
    while i > 0 or j > 0:
        current_score = score_matrix[i][j]
        
        if i > 0 and j > 0 and (score_matrix[i-1][j-1] + (match if seq1[i-1] == seq2[j-1] else mismatch)) == current_score:
            traceback_matrix[i-1][j-1] = '*'
            i -= 1
            j -= 1
        elif i > 0 and (score_matrix[i-1][j] + gap_open) == current_score:
            traceback_matrix[i-1][j] = '*'
            i -= 1
        else:
            traceback_matrix[i][j-1] = '*'
            j -= 1
    
    # Display the Traceback Matrix
    print("Traceback Matrix:")
    print(traceback_matrix)
    print()
    
    # Perform global alignment
    alignments = aligner.align(seq1, seq2)
    
    # Display the best alignment(s)
    print("\nOptimal Global Alignment(s):")
    for alignment in alignments:
        print(alignment)
    
    # Display the alignment score of the best alignment
    best_score = alignments[0].score
    print("Best Alignment Score:", best_score)

seq1 = "ATGCT"
seq2 = "AGCT"
needleman_wunsch_biopython(seq1, seq2)

