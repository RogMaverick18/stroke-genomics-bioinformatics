def branch_and_bound(sequence, pattern):
    pattern_length = len(pattern)
    sequence_length = len(sequence)
    result = []
    
    print(f"Searching for pattern '{pattern}' in sequence '{sequence}'")
    
    for i in range(sequence_length - pattern_length + 1):
        match = True
        print(f"Checking position {i}: comparing '{sequence[i:i+pattern_length]}' with '{pattern}'")
        
        for j in range(pattern_length):
            if sequence[i + j] != pattern[j]:
                match = False
                print(f"Mismatch at position {i + j}, pruning further comparisons.")
                break
        
        if match:
            result.append(i)
            print(f"Match found at position {i}")
    
    return result

sequence = "ACGTACGTGACG"
pattern = "ACG"
matches = branch_and_bound(sequence, pattern)
print(f"Pattern found at positions: {matches}")
