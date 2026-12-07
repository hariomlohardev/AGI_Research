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

# Factory — hand arithmetic verified by bayes_update_multi
priors_factory = [0.20, 0.30, 0.50]       # P(M1), P(M2), P(M3)
likelihoods_factory = [0.01, 0.02, 0.03]  # P(defect | Mi)

posteriors_factory, evidence_factory = bayes_update_multi(priors_factory, likelihoods_factory)

print(f"P(defect) = {evidence_factory:.4f}")  # expect 0.0230
for i, p in enumerate(posteriors_factory, 1):
    print(f"P(M{i} | defect) = {p:.4f}")
print(f"Sum of posteriors: {posteriors_factory.sum():.4f}")  # must be 1.0

# Hard assertions — the screening audit will test this tightly
assert abs(evidence_factory - 0.023) < 1e-9
assert abs(posteriors_factory[2] - 0.6521739130) < 1e-6
assert abs(posteriors_factory.sum() - 1.0) < 1e-9
print("✓ Factory posteriors verified — matches hand computation.")
