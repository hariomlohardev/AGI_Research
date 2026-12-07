import math


def normalizer(probs_priors:dict):
    norm  = sum(probs_priors.keys())
    for key in probs_priors:
        probs_priors[key] = probs_priors[key] / norm
    return probs_priors

def expected_value(pmf_dict):
    expected_val = 0 
    for key in pmf_dict:
        expected_val += key * pmf_dict[key]
    return expected_value