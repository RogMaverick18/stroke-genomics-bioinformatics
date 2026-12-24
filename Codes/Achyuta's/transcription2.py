from Bio.Seq import Seq

dna = "ACGTACGTACGT"
seq = Seq(dna)
rna = seq.transcribe()

print("Original DNA Sequence:", dna)
print("Transcribed RNA Sequence:", rna)