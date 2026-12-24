from Bio.Seq import Seq
messenger_rna= Seq("AUGGCCAUUGUAAGUGGGCCGUGA")
protein_sequence=messenger_rna.translate()
print("Protein Sequence",protein_sequence)