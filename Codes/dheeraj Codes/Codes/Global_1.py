import numpy as np

def needleman_wunsch(seq1, seq2, match=1, mismatch=-1, gap=-2):
    m, n = len(seq1), len(seq2)
    
    # Initialize scoring matrix and traceback matrix
    score_matrix = np.zeros((m+1, n+1))
    traceback_matrix = np.full((m+1, n+1), '', dtype=object)
    
    # Initialize gap penalties
    for i in range(m+1):
        score_matrix[i][0] = i * gap
    for j in range(n+1):
        score_matrix[0][j] = j * gap
    
    # Fill the score matrix
    for i in range(1, m+1):
        for j in range(1, n+1):
            match_score = match if seq1[i-1] == seq2[j-1] else mismatch
            diagonal = score_matrix[i-1][j-1] + match_score
            up = score_matrix[i-1][j] + gap
            left = score_matrix[i][j-1] + gap
            score_matrix[i][j] = max(diagonal, up, left)
    
    # Print the Score Matrix
    print("Score Matrix:")
    print(score_matrix)
    print()
    
    # Traceback to find alignment and build traceback matrix
    aligned_seq1, aligned_seq2 = "", ""
    i, j = m, n
    traceback_matrix[i][j] = '*'
    
    while i > 0 or j > 0:
        current_score = score_matrix[i][j]
        
        if i > 0 and j > 0 and (score_matrix[i-1][j-1] + (match if seq1[i-1] == seq2[j-1] else mismatch)) == current_score:
            aligned_seq1 = seq1[i-1] + aligned_seq1
            aligned_seq2 = seq2[j-1] + aligned_seq2
            i -= 1
            j -= 1
        elif i > 0 and (score_matrix[i-1][j] + gap) == current_score:
            aligned_seq1 = seq1[i-1] + aligned_seq1
            aligned_seq2 = "-" + aligned_seq2
            i -= 1
        else:
            aligned_seq1 = "-" + aligned_seq1
            aligned_seq2 = seq2[j-1] + aligned_seq2
            j -= 1
        
        traceback_matrix[i][j] = '*'
    
    # Print Traceback Matrix
    print("Traceback Flow Matrix:")
    print(traceback_matrix)
    print()
    
    # Display optimal alignment and score
    print("\nOptimal Global Alignment:")
    print(aligned_seq1)
    print(aligned_seq2)
    print("Alignment Score:", score_matrix[m][n])

seq1 = "ATGCT"
seq2 = "AGCT"
needleman_wunsch(seq1, seq2)



