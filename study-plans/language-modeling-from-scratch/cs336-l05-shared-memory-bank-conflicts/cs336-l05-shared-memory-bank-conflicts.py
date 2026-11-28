import numpy as np

def bank_conflict_analysis(byte_addresses: np.ndarray, num_banks: int = 32, bank_width_bytes: int = 4) -> dict:
    """
    Returns a dict of int64 arrays: bank_ids and conflict_degree.
    """
    bank_ids = (byte_addresses // bank_width_bytes) % num_banks
    bank_ids = bank_ids.astype(np.int64)

    conflict_degree = np.zeros(len(byte_addresses), dtype=np.int64)

    for bank in np.unique(bank_ids):
        indices = np.where(bank_ids == bank)[0]
        unique_addresses = np.unique(byte_addresses[indices])
        degree = len(unique_addresses)
        conflict_degree[indices] = degree

    return {
        "bank_ids": bank_ids,
        "conflict_degree": conflict_degree
    }