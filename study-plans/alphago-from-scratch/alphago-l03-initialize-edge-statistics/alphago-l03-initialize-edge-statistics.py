import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
    n = len(policy_logits)

    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    logits = policy_logits.astype(np.float64)
    legal_logits = logits[legal_mask]

    shifted = legal_logits - np.max(legal_logits)
    exp_logits = np.exp(shifted)

    P[legal_mask] = exp_logits / np.sum(exp_logits)

    return {
        "N": N,
        "W": W,
        "Q": Q,
        "P": P
    }