from Bio. Seq import Seq

# Define the DNA sequence
my_dna = Seq("AGTACACTGGT")

# Transcribe the DNA sequence to RNA
rna_sequence = my_dna.transcribe()

# Print both the original DNA sequence and its transcribed RNA sequence
print("Original DNA Sequence:", my_dna)
print("Transcribed RNA Sequence:", rna_sequence)