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

def generate_candidate_peptides(amino_acid_masses, max_mass):
    peptides = [""]
    valid_peptides = []
    
    while peptides:
        new_peptides = []
        for peptide in peptides:
            for aa in amino_acid_masses.keys():
                new_peptide = peptide + aa
                peptide_mass = mass(new_peptide, amino_acid_masses)
                
                if peptide_mass == max_mass:
                    valid_peptides.append(new_peptide)
                elif peptide_mass < max_mass:
                    new_peptides.append(new_peptide)
                    
        peptides = new_peptides
    
    return valid_peptides

def brute_force_cyclopeptide_sequencing(spectrum, amino_acid_masses):
    parent_mass = max(spectrum)
    candidate_peptides = generate_candidate_peptides(amino_acid_masses, parent_mass)
    
    results = []
    print(f"Number of candidate peptides: {len(candidate_peptides)}")
    for peptide in candidate_peptides:
        if cyclospectrum(peptide, amino_acid_masses) == sorted(spectrum):
            results.append(peptide)
    
    return results

amino_acid_masses = {
    'G': 57, 'A': 71, 'S': 87, 'P': 97, 'V': 99,
    'T': 101, 'C': 103, 'I': 113, 'L': 113, 'N': 114,
    'D': 115, 'K': 128, 'Q': 128, 'E': 129, 'M': 131,
    'H': 137, 'F': 147, 'R': 156, 'Y': 163, 'W': 186
}

spectrum = [0, 97, 97, 99, 101, 103, 196, 198, 198, 200, 202, 295, 297, 299, 299, 301, 394, 396, 398, 400, 400, 497]

valid_peptides = brute_force_cyclopeptide_sequencing(spectrum, amino_acid_masses)
print("Valid Peptides Matching Spectrum:")
print(valid_peptides)
