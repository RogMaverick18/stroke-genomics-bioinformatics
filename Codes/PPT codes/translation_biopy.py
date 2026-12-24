from Bio. Seq import Seq

# Define an mRNA sequence
messenger_rna = Seq("AUGGCCAUUGUAAUGGGCCGCUGAAAGGGUGCCCGAUAG")

# Perform translation
protein_sequence = messenger_rna.translate()

#PRINT THE SEQUENCE
print("Protein Sequence:", protein_sequence)