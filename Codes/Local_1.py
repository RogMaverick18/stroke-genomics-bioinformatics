import numpy as np

def smith_waterman(seq1, seq2, match=1, mismatch=-1, gap=-2):
    m, n = len(seq1), len(seq2)
    
    # Initialize scoring matrix
    score_matrix = np.zeros((m+1, n+1))
    
    # Fill the matrix
    for i in range(1, m+1):
        for j in range(1, n+1):
            if seq1[i-1] == seq2[j-1]:
                score = match
            else:
                score = mismatch
            
            score_matrix[i][j] = max(
                0,  # Start a new alignment (local alignment)
                score_matrix[i-1][j-1] + score,  # Match/Mismatch
                score_matrix[i-1][j] + gap,      # Deletion
                score_matrix[i][j-1] + gap       # Insertion
            )
    print("Score Matrix:")
    print(score_matrix)

    # Find the maximum score in the matrix
    max_score = np.max(score_matrix)
    max_pos = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)
    
    # Traceback to find the optimal local alignment
    aligned_seq1 = ""
    aligned_seq2 = ""
    i, j = max_pos
    
    print("\nTraceback Path:")
    while i > 0 and j > 0 and score_matrix[i][j] > 0:
        print(f"Position: ({i}, {j})")
        current_score = score_matrix[i][j]
        if score_matrix[i-1][j-1] + (match if seq1[i-1] == seq2[j-1] else mismatch) == current_score:
            aligned_seq1 = seq1[i-1] + aligned_seq1
            aligned_seq2 = seq2[j-1] + aligned_seq2
            i -= 1
            j -= 1
        elif score_matrix[i-1][j] + gap == current_score:
            aligned_seq1 = seq1[i-1] + aligned_seq1
            aligned_seq2 = "-" + aligned_seq2
            i -= 1
        else:
            aligned_seq1 = "-" + aligned_seq1
            aligned_seq2 = seq2[j-1] + aligned_seq2
            j -= 1
    
    return aligned_seq1, aligned_seq2, max_score

seq1 = "ATGCT"
seq2 = "AGGTGCTA"
alignment1, alignment2, score = smith_waterman(seq1, seq2)

print("\nOptimal Local Alignment:")
print(alignment1)
print(alignment2)
print("Alignment Score:", score)