from Bio.Seq import Seq

my_dna=Seq("ACGTACACTCGT")

complement =my_dna.complement()
print("original DNA sequence:", my_dna)
print("Complement sequence:", complement)