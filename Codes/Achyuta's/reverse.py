def reverse(dna):
    rev = ""
    for base in dna:
        if base == "A":
            rev += "T"
        elif base == "T":
            rev += "A"
        elif base == "C":
            rev += "G"
        elif base == "G":
            rev += "C"
    return rev

dnaSeq="ACGTACGTACGT"
print(reverse(dnaSeq))
