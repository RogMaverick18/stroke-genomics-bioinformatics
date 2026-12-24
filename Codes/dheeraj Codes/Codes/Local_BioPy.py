from Bio import Align
import numpy as np

def smith_waterman_biopython(seq1, seq2, match=1, mismatch=-1, gap_open=-2, gap_extend=0):
    # Create an aligner object for local alignment
    aligner = Align.PairwiseAligner()
    aligner.mode = 'local'  # Local alignment for Smith-Waterman
    
    # Set the scoring parameters
    aligner.match_score = match
    aligner.mismatch_score = mismatch
    aligner.open_gap_score = gap_open
    aligner.extend_gap_score = gap_extend
    
    # Get the lengths of the sequences
    m, n = len(seq1), len(seq2)
    
    # Initialize the score matrix
    score_matrix = np.zeros((m+1, n+1))
    
    # Variables to track the highest scoring cell for local alignment
    max_score = 0
    max_pos = (0, 0)
    
    # Fill the score matrix
    for i in range(1, m+1):
        for j in range(1, n+1):
            if seq1[i-1] == seq2[j-1]:
                score = match
            else:
                score = mismatch
            
            # Calculate possible scores
            diagonal = score_matrix[i-1][j-1] + score
            up = score_matrix[i-1][j] + gap_open
            left = score_matrix[i][j-1] + gap_open
            score_matrix[i][j] = max(0, diagonal, up, left)
            
            # Track the max score position
            if score_matrix[i][j] > max_score:
                max_score = score_matrix[i][j]
                max_pos = (i, j)
    
    # Display the Score Matrix
    print("Score Matrix:")
    print(score_matrix)
    print()
    
    # Traceback matrix
    traceback_matrix = np.full((m+1, n+1), '', dtype=object)
    
    # Traceback for local alignment
    i, j = max_pos
    traceback_matrix[i][j] = '*'
    
    while score_matrix[i][j] > 0:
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
    
    # Perform local alignment
    alignments = aligner.align(seq1, seq2)
    
    # Display the best alignment(s)
    print("\nOptimal Local Alignment(s):")
    for alignment in alignments:
        print(alignment)
    
    # Display the highest alignment score
    best_score = alignments[0].score
    print("Highest Alignment Score:", best_score)

# Test the code with sequences
seq1 = "ATGCT"
seq2 = "AGGTGCTA"
smith_waterman_biopython(seq1, seq2)
