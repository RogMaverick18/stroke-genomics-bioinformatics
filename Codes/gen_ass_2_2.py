def find_starting_kmer(kmers):
    suffixes = {kmer[1:] for kmer in kmers}  
    for kmer in kmers:
        if kmer[:-1] not in suffixes:  
            return kmer
    return kmers[0]  

def reconstruct_string(kmers):
    kmers = sorted(kmers)  
    start_kmer = find_starting_kmer(kmers)
    used_kmers = set()
    sequence = start_kmer
    used_kmers.add(start_kmer)
    
    print("Overlapping pairs used:")
    while len(used_kmers) < len(kmers):
        for kmer in kmers:
            if kmer not in used_kmers and sequence[-2:] == kmer[:-1]:
                print(sequence[-2:] + " -> " + kmer)  
                sequence += kmer[-1]
                used_kmers.add(kmer)
                break
    
    return sequence

kmers = ["AAT", "ATG", "GTT", "TAA", "TGT"]
result = reconstruct_string(kmers)
print("Reconstructed Sequence:", result)
