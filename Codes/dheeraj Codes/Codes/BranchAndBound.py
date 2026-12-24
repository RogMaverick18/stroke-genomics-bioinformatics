
nucleotide_mass_table = {
    'G': 57, 'A': 71, 'S': 87, 'P': 97, 'V': 99, 'T': 101, 
    'C': 103, 'L': 113, 'N': 114, 'D': 115, 'Q': 128, 'E': 129, 
    'M': 131, 'H': 137, 'F': 147, 'R': 156, 'Y': 163, 'W': 186,
    'I': 113, 'K': 128
}

def get_mass(sequence):
    return sum([nucleotide_mass_table[aa] for aa in sequence])

def cyclic_spectrum(peptide):
    """Generate cyclic spectrum of a peptide."""
    prefix_mass = [0] + [get_mass(peptide[:i]) for i in range(1, len(peptide) + 1)]
    peptide_mass = prefix_mass[-1]
    
    spectrum = [0]
    for i in range(len(peptide)):
        for j in range(i + 1, len(peptide) + 1):
            spectrum.append(prefix_mass[j] - prefix_mass[i])
            if i > 0 and j < len(peptide):
                spectrum.append(peptide_mass - (prefix_mass[j] - prefix_mass[i]))
    
    return sorted(spectrum)

def branch_and_bound(spectrum):
    """Branch and Bound Cyclopeptide Sequencing"""
    candidates = list(nucleotide_mass_table.keys())  # Start with single amino acids
    valid_peptides = []
    target_mass = max(spectrum)
    
    while candidates:
        new_candidates = []
        for peptide in candidates:
            peptide_mass = get_mass(peptide)

            if peptide_mass == target_mass:
                if cyclic_spectrum(peptide) == sorted(spectrum):
                    valid_peptides.append(peptide)  # Store valid peptides
            elif peptide_mass < target_mass:
                for aa in nucleotide_mass_table.keys():
                    new_candidates.append(peptide + aa)  # Expand only valid peptides
        
        candidates = new_candidates  # Continue expanding

    return valid_peptides

# Example spectrum
spectrum = [0, 97, 97, 99, 101, 103, 196, 198, 198, 200, 202, 295, 297, 299, 299, 301, 394, 396, 398, 400, 400, 497]

# Get matching peptides
matching_peptides = branch_and_bound(spectrum)

# Print results
if matching_peptides:
    print("Matching Peptides:")
    for peptide in matching_peptides:
        print(peptide)
else:
    print("No matching peptides found.")
