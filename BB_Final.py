from itertools import product

def mass(peptide, amino_acid_masses):
    return sum(amino_acid_masses[aa] for aa in peptide)

def cyclospectrum(peptide, amino_acid_masses):
    prefix_mass = [0]
    for aa in peptide:
        prefix_mass.append(prefix_mass[-1] + amino_acid_masses[aa])
    
    peptide_mass = prefix_mass[-1]
    spectrum = [0]
    for i in range(len(peptide)):
        for j in range(i+1, len(peptide)+1):
            spectrum.append(prefix_mass[j] - prefix_mass[i])
            if i > 0 and j < len(peptide):
                spectrum.append(peptide_mass - (prefix_mass[j] - prefix_mass[i]))
    
    return sorted(spectrum)

def expand(peptides, amino_acid_masses):
    return [peptide + aa for peptide in peptides for aa in amino_acid_masses.keys()]

def is_consistent(peptide, spectrum, amino_acid_masses):
    peptide_spectrum = cyclospectrum(peptide, amino_acid_masses)
    return all(x in spectrum for x in peptide_spectrum)

def branch_and_bound_cyclopeptide_sequencing(spectrum, amino_acid_masses):
    parent_mass = max(spectrum)
    peptides = {""}
    results = []
    consistent_kmers = {}
    
    while peptides:
        peptides = set(expand(peptides, amino_acid_masses))
        to_remove = set()
        
        for peptide in peptides:
            peptide_mass = mass(peptide, amino_acid_masses)
            length = len(peptide)
            
            if length not in consistent_kmers:
                consistent_kmers[length] = []
            
            if is_consistent(peptide, spectrum, amino_acid_masses):
                consistent_kmers[length].append(peptide)
            
            if peptide_mass == parent_mass:
                if cyclospectrum(peptide, amino_acid_masses) == sorted(spectrum):
                    results.append(peptide)
                to_remove.add(peptide)
            elif not is_consistent(peptide, spectrum, amino_acid_masses):
                to_remove.add(peptide)
        
        peptides = peptides - to_remove

    for length, kmers in sorted(consistent_kmers.items()):
        print(f"length of {length}-mers: {len(kmers)}")
        print(f"{length}-mers: {kmers}")
    
    return results

amino_acid_masses = {
    'G': 57, 'A': 71, 'S': 87, 'P': 97, 'V': 99,
    'T': 101, 'C': 103, 'I': 113, 'L': 113, 'N': 114,
    'D': 115, 'K': 128, 'Q': 128, 'E': 129, 'M': 131,
    'H': 137, 'F': 147, 'R': 156, 'Y': 163, 'W': 186
}

spectrum = [0, 97, 97, 99, 101, 103, 196, 198, 198, 200, 202, 295, 297, 299, 299, 301, 394, 396, 398, 400, 400, 497]
print(branch_and_bound_cyclopeptide_sequencing(spectrum, amino_acid_masses))