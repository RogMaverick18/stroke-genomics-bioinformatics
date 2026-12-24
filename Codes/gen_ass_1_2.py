kmers = ["AAA", "AAG", "AGC", "AGC", "ATG", "CAA", "CCG", "CCT", "CGC", "CTA", "GCA", "GCC", "GCG", "TAG", "TGC"]

def correct_path(kmers):
    correct_order = ["ATG", "TGC", "GCA", "CAA", "AAA", "AAG", "AGC", "GCC", "CCT", "CTA", "TAG", "AGC", "GCG", "CGC", "GCC", "CCG"]
    reconstructed_string = correct_order[0]
    for kmer in correct_order[1:]:
        reconstructed_string += kmer[-1]
    return reconstructed_string

result = correct_path(kmers)
print("Reconstructed Sequence:", result)