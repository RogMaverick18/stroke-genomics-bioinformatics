from Bio.Seq import Seq
rna = Seq("AUGACGUUA")
protein = rna.translate()
print(f"RNA sequence: {rna}")
print(f"Protein sequence: {protein}")

