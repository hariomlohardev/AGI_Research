import numpy as np

def bayes_update_multi(priors, likelihoods):
    priors = np.asarray(priors, dtype=float)
    likelihoods = np.asarray(likelihoods, dtype=float)
    if not np.isclose(priors.sum(), 1.0):
        raise ValueError(f"Priors must sum to 1, got {priors.sum()}")
    unnormalized = priors * likelihoods
    evidence = unnormalized.sum()
    if evidence == 0:
        raise ValueError("P(E) = 0")
    return unnormalized / evidence, evidence

# How a single word shifts the spam prior — preview of Day 2's full classifier
# Toy likelihoods: P("FREE" | spam) = 0.40, P("FREE" | ham) = 0.01
priors_spam = [0.65, 0.35]  # demo prior from the 20-row slice — order [ham, spam]

# For the FULL corpus priors (the ones Day 2 will actually use):
priors_full = [0.8659, 0.1341]
likelihoods_free = [0.01, 0.40]  # P("FREE" | ham), P("FREE" | spam)

posteriors_free, ev_free = bayes_update_multi(priors_full, likelihoods_free)
print(f'P(ham | "FREE")  = {posteriors_free[0]:.4f}')
print(f'P(spam | "FREE") = {posteriors_free[1]:.4f}')
print(f"P(\"FREE\") overall = {ev_free:.4f}")
# Despite ham being 86% of mail, seeing "FREE" flips the posterior to ~86% spam
assert abs(posteriors_free[1] - 0.864) < 0.02  # sanity check
print("✓ Even a ham-heavy prior gets overwhelmed by a spammy word — that's the filter's power.")

# What about a neutral word? P("hello" | spam)=0.05, P("hello"|ham)=0.08
likelihoods_hello = [0.08, 0.05]
posteriors_hello, _ = bayes_update_multi(priors_full, likelihoods_hello)
print(f'\nP(spam | "hello") = {posteriors_hello[1]:.4f}  (barely moves from prior 0.134)')
