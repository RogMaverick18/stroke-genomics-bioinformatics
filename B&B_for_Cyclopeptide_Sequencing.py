def branch_and_bound_cyclopeptide(spectrum, amino_acid_masses):
    """
    Branch and Bound algorithm to find all cyclopeptides whose theoretical spectra match the given spectrum.

    Args:
        spectrum (list): Observed spectrum (sorted list of masses).
        amino_acid_masses (list): List of integer masses for all amino acids.

    Returns:
        list: All peptides whose theoretical spectra match the input spectrum.
    """
    def expand(peptides):
        return [peptide + [mass] for peptide in peptides for mass in amino_acid_masses]

    def calculate_linear_spectrum(peptide):
        prefix_masses = [0]
        for i in range(len(peptide)):
            prefix_masses.append(prefix_masses[-1] + peptide[i])
        return sorted(prefix_masses)

    def calculate_cyclic_spectrum(peptide):
        n = len(peptide)
        prefix_masses = [0]
        for i in range(len(peptide)):
            prefix_masses.append(prefix_masses[-1] + peptide[i])
        total_mass = prefix_masses[-1]
        spectrum = [0, total_mass]
        for i in range(n):
            for j in range(i + 1, n + 1):
                spectrum.append(prefix_masses[j] - prefix_masses[i])
                if i > 0 and j < n:  # Include cyclic subpeptides
                    spectrum.append(total_mass - (prefix_masses[j] - prefix_masses[i]))
        return sorted(spectrum)

    def is_consistent(peptide, spectrum):
        peptide_spectrum = calculate_linear_spectrum(peptide)
        for mass in peptide_spectrum:
            if peptide_spectrum.count(mass) > spectrum.count(mass):
                return False
        return True

    def matches_cyclic_spectrum(peptide, spectrum):
        return calculate_cyclic_spectrum(peptide) == spectrum

    candidates = [[]]  
    results = []

    while candidates:
        print(f"Current candidates: {candidates}")  
        candidates = expand(candidates)
        print(f"Expanded candidates: {candidates}")  
        next_candidates = []
        for peptide in candidates:
            peptide_mass = sum(peptide)
            print(f"Checking peptide: {peptide} with mass {peptide_mass}")  
            if peptide_mass == max(spectrum):  
                if matches_cyclic_spectrum(peptide, spectrum):
                    print(f"Match found: {peptide}")  # Debug
                    results.append(peptide)
            elif peptide_mass < max(spectrum):  
                if is_consistent(peptide, spectrum):
                    next_candidates.append(peptide)
        candidates = next_candidates

    return results

if __name__ == "__main__":
    spectrum = [0, 113, 128, 186, 241, 299, 314, 427]

    amino_acid_masses = [57, 71, 87, 97, 99, 101, 103, 113, 114, 128, 
                         129, 131, 137, 147, 156, 163, 186]

    results = branch_and_bound_cyclopeptide(spectrum, amino_acid_masses)

    print("Possible Peptides (Mass Representation):")
    for peptide in results:
        print(peptide)