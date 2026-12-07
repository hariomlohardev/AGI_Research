# Disease test — hand arithmetic verified in code
p_D = 0.01
p_not_D = 0.99
p_pos_given_D = 0.99
p_pos_given_not_D = 0.01

p_pos = p_pos_given_D * p_D + p_pos_given_not_D * p_not_D
p_D_given_pos = (p_pos_given_D * p_D) / p_pos

print(f"P(+)    = {p_pos:.4f}")           # expect 0.0198
print(f"P(D|+)  = {p_D_given_pos:.4f}")   # expect 0.5000

# Counting intuition: population of 10,000
N = 10000
n_sick = N * p_D
n_healthy = N * p_not_D
true_positives = n_sick * p_pos_given_D
false_positives = n_healthy * p_pos_given_not_D
print(f"True positives:  {true_positives:.0f}")
print(f"False positives: {false_positives:.0f}")
print(f"Posterior by counting: {true_positives / (true_positives + false_positives):.4f}")
