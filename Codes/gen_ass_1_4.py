def find_starting_kmer(kmers):
    suffixes = {kmer[1:] for kmer in kmers}  # Collect all suffixes
    for kmer in kmers:
        if kmer[:-1] not in suffixes:  # Find k-mer whose prefix isn't a suffix
            return kmer
    return kmers[0]  # Fallback in case no explicit start is found

def find_correct_order(kmers):
    from itertools import permutations
    
    for perm in permutations(kmers):
        sequence = perm[0]
        valid = True
        for i in range(1, len(perm)):
            if sequence[-2:] == perm[i][:-1]:
                sequence += perm[i][-1]
            else:
                valid = False
                break
        if valid:
            return list(perm)
    return []

def reconstruct_string(kmers):
    correct_order = find_correct_order(kmers)
    if not correct_order:
        print("Error: Could not find a valid path using all k-mers.")
        return ""
    
    print("Overlapping pairs used:")
    for i in range(len(correct_order) - 1):
        print(correct_order[i] + " -> " + correct_order[i + 1])
    
    reconstructed_string = correct_order[0]
    for kmer in correct_order[1:]:
        reconstructed_string += kmer[-1]
    
    print("Reconstructed Sequence:", reconstructed_string)
    return reconstructed_string

kmers = ["AAA", "AAG", "AGC", "AGC", "ATG", "CAA", "CCG", "CCT", "CGC", "CTA", "GCA", "GCC", "GCG", "TAG", "TGC"]
result = reconstruct_string(kmers)
