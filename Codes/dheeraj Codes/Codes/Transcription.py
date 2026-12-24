from Bio.Seq import Seq

my_dna=Seq("ACGTACACTCGT")

rna_sequence =my_dna.transcribe()
print("original DNA sequence:", my_dna)
print("Transcribed RNA sequence:", rna_sequence)