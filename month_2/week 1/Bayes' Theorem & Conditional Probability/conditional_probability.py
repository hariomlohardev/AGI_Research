# Verify the die conditional by brute force
outcomes = [1, 2, 3, 4, 5, 6]
A = {2, 4, 6}  # even
B_set = {4, 5, 6}  # > 3
p_B = len(B_set) / 6
p_A_and_B = len(A & B_set) / 6
p_A_given_B = p_A_and_B / p_B
print(f"P(A|B) = {p_A_and_B:.4f} / {p_B:.4f} = {p_A_given_B:.4f}")  # expect 0.6667

# Second check: P(roll is 6 | roll is even)
A2 = {6}
p_A2_and_B = len(A2 & A) / 6
p_A2_given_even = p_A2_and_B / (len(A) / 6)
print(f"P(6 | even) = {p_A2_given_even:.4f}")  # expect 0.3333
