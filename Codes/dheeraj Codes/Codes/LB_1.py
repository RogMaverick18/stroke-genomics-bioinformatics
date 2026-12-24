from collections import Counter

def mass(peptide, aa_masses):
    return sum(aa_masses[aa] for aa in peptide)

def expand(peptides, aa_masses):
    return [peptide + aa for peptide in peptides for aa in aa_masses]

def linear_spectrum(peptide, aa_masses):
    prefix_mass = [0]
    for aa in peptide:
        prefix_mass.append(prefix_mass[-1] + aa_masses[aa])
    spectrum = [0]
    for i in range(len(peptide)):
        for j in range(i + 1, len(peptide) + 1):
            spectrum.append(prefix_mass[j] - prefix_mass[i])
    return sorted(spectrum)

def score(peptide, spectrum, aa_masses):
    exp_spectrum = linear_spectrum(peptide, aa_masses)
    exp_counter, spec_counter = Counter(exp_spectrum), Counter(spectrum)
    return sum(min(exp_counter[m], spec_counter[m]) for m in exp_counter)

def trim(leaderboard, spectrum, N, aa_masses):
    scored_peptides = [(peptide, score(peptide, spectrum, aa_masses)) for peptide in leaderboard]
    scored_peptides.sort(key=lambda x: x[1], reverse=True)

    if len(scored_peptides) <= N:
        return [p[0] for p in scored_peptides]

    cutoff_score = scored_peptides[N - 1][1]
    trimmed = [p[0] for p in scored_peptides if p[1] >= cutoff_score]
    
    print("\nPeptides After Trimming:")
    print(trimmed)
    return trimmed

def leaderboard_cyclopeptide_sequencing(spectrum, N, aa_masses):
    leaderboard = [""]
    leader_peptide = ""
    parent_mass = max(spectrum)
    
    iteration = 1
    while leaderboard:
        print(f"\n--- Iteration {iteration} ---")
        
        # Expand Peptides
        leaderboard = expand(leaderboard, aa_masses)
        print("\nExpanded Leaderboard:")
        print(leaderboard)

        # Keep track of peptides before trimming
        new_leaderboard = []
        
        print("\nPeptides Before Trimming:")
        
        for peptide in leaderboard:
            peptide_mass = mass(peptide, aa_masses)
            if peptide_mass == parent_mass:
                if score(peptide, spectrum, aa_masses) > score(leader_peptide, spectrum, aa_masses):
                    leader_peptide = peptide
            if peptide_mass <= parent_mass:
                new_leaderboard.append(peptide)
        
        print(new_leaderboard)  # Printing peptides before trimming

        # Trim the leaderboard
        leaderboard = trim(new_leaderboard, spectrum, N, aa_masses)
        iteration += 1
    
    print("\nBest Peptide Sequence:", leader_peptide)
    return leader_peptide

# Amino Acid Masses
amino_acid_masses = {
    'G': 57, 'A': 71, 'S': 87, 'P': 97, 'V': 99,
    'T': 101, 'C': 103, 'I': 113, 'L': 113, 'N': 114,
    'D': 115, 'K': 128, 'Q': 128, 'E': 129, 'M': 131,
    'H': 137, 'F': 147, 'R': 156, 'Y': 163, 'W': 186
}

# Spectrum and N value
spectrum = [0, 97, 99, 101, 103, 196, 198, 198, 200, 202, 295, 297, 299, 299, 301, 394, 396, 398, 400, 400, 497]
N = 10  # Number of top peptides to keep

# Run the algorithm
result = leaderboard_cyclopeptide_sequencing(spectrum, N, amino_acid_masses)

print("\nFinal Best Peptide Sequence:", result)
