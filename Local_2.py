import numpy as np

def smith_waterman(seq1, seq2, match=1, mismatch=-1, gap=-2):
    m, n = len(seq1), len(seq2)
    score_matrix = np.zeros((m+1, n+1))
    
    max_score = 0
    max_pos = (0, 0)
    
    for i in range(1, m+1):
        for j in range(1, n+1):
            score = match if seq1[i-1] == seq2[j-1] else mismatch
            score_matrix[i][j] = max(0, score_matrix[i-1][j-1] + score, score_matrix[i-1][j] + gap, score_matrix[i][j-1] + gap)
            if score_matrix[i][j] > max_score:
                max_score = score_matrix[i][j]
                max_pos = (i, j)
    
    i, j = max_pos
    aligned_seq1, aligned_seq2 = "", ""
    while i > 0 and j > 0 and score_matrix[i][j] > 0:
        if score_matrix[i][j] == score_matrix[i-1][j-1] + (match if seq1[i-1] == seq2[j-1] else mismatch):
            aligned_seq1 = seq1[i-1] + aligned_seq1
            aligned_seq2 = seq2[j-1] + aligned_seq2
            i -= 1
            j -= 1
        elif score_matrix[i][j] == score_matrix[i-1][j] + gap:
            aligned_seq1 = seq1[i-1] + aligned_seq1
            aligned_seq2 = "-" + aligned_seq2
            i -= 1
        else:
            aligned_seq1 = "-" + aligned_seq1
            aligned_seq2 = seq2[j-1] + aligned_seq2
            j -= 1
    
    return aligned_seq1, aligned_seq2, max_score

seq1, seq2 = "GAATTCAT", "CCTCAT"
alignment1, alignment2, score = smith_waterman(seq1, seq2)
print("Optimal Local Alignment:")
print(alignment1)
print(alignment2)
print("Alignment Score:", score)
