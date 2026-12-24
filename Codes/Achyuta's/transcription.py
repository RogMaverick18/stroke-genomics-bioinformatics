def trans(dna):
    transcribed = ""
    for base in dna:
        if base == "A":
            transcribed += "U"
        elif base == "T":
            transcribed += "A" 
        elif base == "G":
            transcribed += "C"
        elif base == "C":
            transcribed += "G"
    return transcribed

dnaSeq = "ACGTACGTACGT"
print(trans(dnaSeq))
