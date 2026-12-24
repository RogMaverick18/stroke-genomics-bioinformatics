import numpy as np

def smith_waterman(seq1, seq2, match=1, mismatch=-1, gap=-2):
    m, n = len(seq1), len(seq2)
    
    # Initialize scoring and traceback matrices
    score_matrix = np.zeros((m+1, n+1))
    traceback_matrix = np.full((m+1, n+1), ' ', dtype=object)
    
    # Variables to track the highest scoring cell for local alignment
    max_score = 0
    max_pos = (0, 0)
    
    # Fill the scoring matrix
    for i in range(1, m+1):
        for j in range(1, n+1):
            if seq1[i-1] == seq2[j-1]:
                score = match
            else:
                score = mismatch
            
            # Calculate possible scores
            diagonal = score_matrix[i-1][j-1] + score
            up = score_matrix[i-1][j] + gap
            left = score_matrix[i][j-1] + gap
            score_matrix[i][j] = max(0, diagonal, up, left)
            
            # Track the max score position
            if score_matrix[i][j] > max_score:
                max_score = score_matrix[i][j]
                max_pos = (i, j)
    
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
    
    # Display optimal local alignment and score
    print("\nOptimal Local Alignment:")
    print(aligned_seq1)
    print(aligned_seq2)
    print("Highest Alignment Score:", max_score)

# Test the code with sequences
seq1 = "ATGCT"
seq2 = "AGGTGCTA"
smith_waterman(seq1, seq2)

