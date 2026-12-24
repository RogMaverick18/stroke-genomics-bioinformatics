def transcription(dna_sequence) :
    transcription = ""
    for base in dna_sequence:
        if base == "T":
           transcription += "U"
        elif base == "A":
           transcription += "A"
        elif base == "T":
           transcription += "T"
        elif base == "C":
           transcription += "C"
        elif base == "G":
           transcription += "G"
    return transcription

dna_sequence = "ACGTACGTACGT"
print(transcription(dna_sequence))