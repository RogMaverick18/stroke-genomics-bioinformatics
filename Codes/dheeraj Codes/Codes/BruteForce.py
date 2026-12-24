nucleotide_mass_table = {
    'G': 57, 'A': 71, 'S': 87, 'P': 97, 'V': 99, 'T': 101,
    'C': 103, 'L': 113, 'N': 114, 'D': 115, 'Q': 128, 'E': 129,
    'M': 131, 'H': 137, 'F': 147, 'R': 156, 'Y': 163, 'W': 186,
    'I': 113, 'K': 128
}

def get_mass(sequence):
    return sum(nucleotide_mass_table[amino] for amino in sequence)

spectrum = [0, 97, 97, 99, 101, 103, 196, 198, 198, 200, 202, 295, 297, 299, 299, 301, 394, 396, 398, 400, 400, 497]

k_mers = {}
k_mers[1] = sorted([x for x in nucleotide_mass_table.keys() if get_mass(x) in spectrum])

# Generate higher-length k-mers
k = 1
while k_mers[k]:  # Continue until no new consistent k-mers are found
    temp = []
    for mer in k_mers[k]:
        for amino in k_mers[1]:  # Extend only with known consistent 1-mers
            new_mer = mer + amino
            if get_mass(new_mer) in spectrum:  # Check if mass is consistent
                temp.append(new_mer)
    k += 1
    k_mers[k] = sorted(set(temp))  # Avoid duplicates

    if k_mers[k]:  # Print only if there are valid k-mers
        print(f"Consistent {k}-mers:")
        print(f"Length of {k}-mer: {len(k_mers[k])}")
        print(k_mers[k])
        print()


