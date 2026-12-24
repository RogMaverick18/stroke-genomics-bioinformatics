mass_table = {
    'G': 57, 'A': 71, 'S': 87, 'P': 97, 'V': 99, 'T': 101,
    'C': 103, 'L': 113, 'N': 114, 'D': 115, 'Q': 128, 'E': 129,
    'M': 131, 'H': 137, 'F': 147, 'R': 156, 'Y': 163, 'W': 186
}

def calculate_mass(sequence):
    return sum([mass_table[amino] for amino in sequence])

def generate_spectrum(peptide):
    substrings = sorted([peptide[i:j] for i in range(len(peptide)) for j in range(i+1, len(peptide)+1)], key=lambda x: calculate_mass(x))
   
    spectrum_values = [0]
    for sub in substrings:
        spectrum_values.append(calculate_mass(sub))
    spectrum_values.sort()
   
    return spectrum_values

target_spectrum = [0, 97, 97, 99, 101, 103, 196, 198, 198, 200, 202, 295, 297, 299, 299, 301, 394, 396, 398, 400, 400, 497]
kmers = {}
kmers[1] = list(filter(lambda x: calculate_mass(x) in target_spectrum, mass_table.keys()))

while True:
    temp = []
    max_length = max(kmers.keys())
    for seq in kmers[max_length]:
        amino_acids = kmers[1]
        for acid in amino_acids:
            if seq[-1] == acid:
                continue
            combination = seq + acid
            if set(generate_spectrum(combination)).issubset(set(target_spectrum)):
                temp.append(combination)
    temp.sort()
    kmers[max_length+1] = temp    

    if kmers[max(kmers.keys())] == []:
        break

for i in range(1, len(kmers)):
    print(f"Consistent {i}-mers:")
    print(f"Length of {i}-mer: {len(kmers[i])}")
    print(kmers[i])
    print()