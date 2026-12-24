from Bio.Seq import Seq
dna = "ACGTACGTACGT"
seq = Seq(dna)
revComp = seq.complement()
print("Original DNA Sequence: ", dna)
print("Reverse Complement DNA Sequence: ", revComp)