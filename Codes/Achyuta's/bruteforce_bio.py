from Bio.Seq import Seq

def bruteforce_bio(sequence, pattern):
    pattern_length = len(pattern)
    sequence_length = len(sequence)
    result = []
    
    print(f"Searching for pattern '{pattern}' in sequence '{sequence}'")
    
    for i in range(sequence_length - pattern_length + 1):
        match = True
        current_substring = sequence[i:i+pattern_length]
        print(f"Checking position {i}: comparing '{current_substring}' with '{pattern}'")
        
        for j in range(pattern_length):
            if sequence[i + j] != pattern[j]:
                match = False
                break
        if match:
            result.append(i)
            print(f"Match found at position {i}")
    
    return result

# Test the function
sequence = Seq("ACGTACGTGACG")
pattern = Seq("ACG")
matches = bruteforce_bio(sequence, pattern)
print(f"Pattern found at positions: {matches}")
