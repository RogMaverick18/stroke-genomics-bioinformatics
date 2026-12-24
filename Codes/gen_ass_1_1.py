def find_starting_kmer(kmers):
    suffixes = {kmer[1:] for kmer in kmers}  # Collect all suffixes
    for kmer in kmers:
        if kmer[:-1] not in suffixes:  # Find k-mer whose prefix isn't a suffix
            return kmer
    return kmers[0]  # Fallback in case no explicit start is found

def reconstruct_string(kmers):
    kmers = sorted(kmers)  # Sort to maintain order
    start_kmer = find_starting_kmer(kmers)
    used_kmers = set()
    sequence = start_kmer
    used_kmers.add(start_kmer)
    
    print("Overlapping pairs used:")
    while len(used_kmers) < len(kmers):
        for kmer in kmers:
            if kmer not in used_kmers and sequence[-2:] == kmer[:-1]:
                print(sequence[-2:] + " -> " + kmer)  # Print overlapping pairs
                sequence += kmer[-1]
                used_kmers.add(kmer)
                break
    
    return sequence

kmers = ["AAA", "AAG", "AGC", "AGC", "ATG", "CAA", "CCG", "CCT", "CGC", "CTA", "GCA", "GCC", "GCG", "TAG", "TGC"]
result = reconstruct_string(kmers)
print("Reconstructed Sequence:", result)
