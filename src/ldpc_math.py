"""Matrix construction copied verbatim from the archived LDPC codec."""
import numpy as np
from scipy import sparse

def to_systematic_form(G):
    """
    Convert a binary LDPC generator matrix G (scipy.sparse.csr_matrix)
    to systematic form [I | P] over GF(2).

    Returns:
        G_sys (csr_matrix): Systematic form of G.
        col_order (list): List of column indices. G_sys[:,i] is the original G[:,col_order[i]].
    """
    # Convert to LIL for efficient row/col manipulation
    G = G.copy().tolil()
    k, n = G.shape
    col_order = list(range(n))
    
    for i in range(k):
        # Find a pivot in or after column i in row i
        found_pivot = False
        for j in range(i, n):
            if G[i, j] % 2 == 1:
                # Swap columns i and j
                if j != i:
                    G[:, [i, j]] = G[:, [j, i]]
                    col_order[i], col_order[j] = col_order[j], col_order[i]
                found_pivot = True
                break
        if not found_pivot:
            raise ValueError(f"Cannot convert to systematic form: no pivot in row {i}")

        # Eliminate 1s in column i (other rows)
        for row in range(k):
            if row != i and G[row, i] % 2 == 1:
                G.rows[row] = np.setxor1d(G.rows[row], G.rows[i], assume_unique=True).tolist()
                G.data[row] = [1]*len(G.rows[row])

    # Convert back to CSR for efficient arithmetic/storage
    return G.tocsr(), col_order

def generate_ldpc_parity_check(m, n, weight_per_row=6, min_col_weight=2, seed=None):
    """
    Generate a sparse (m x n) binary parity-check matrix for LDPC codes.
    Each row has approx `weight_per_row` ones.
    Each column has at least `min_col_weight` ones.
    """
    rng = np.random.default_rng(seed)
    H = sparse.lil_matrix((m, n), dtype=np.int8)
    
    # Step 1: Assign ones row by row
    for i in range(m):
        ones_positions = rng.choice(n, size=weight_per_row, replace=False)
        H.rows[i] = list(np.unique(np.array(H.rows[i] + list(ones_positions))))
        H.data[i] = [1]*len(H.rows[i])
    
    # Step 2: Ensure every column has at least min_col_weight ones
    col_weights = np.array(H.sum(axis=0)).ravel()
    for j in range(n):
        while col_weights[j] < min_col_weight:
            # Add a '1' in a random row (avoid duplicating existing ones)
            available_rows = np.where(H[:, j].toarray().ravel() == 0)[0]
            if available_rows.size == 0:
                break  # column is already full
            chosen_row = rng.choice(available_rows)
            H[chosen_row, j] = 1
            col_weights[j] += 1

    # Step 3: Remove any all-zero rows (very unlikely, but check)
    row_weights = np.array(H.sum(axis=1)).ravel()
    rows_to_fix = np.where(row_weights == 0)[0]
    for i in rows_to_fix:
        ones_positions = rng.choice(n, size=weight_per_row, replace=False)
        H.rows[i] = list(ones_positions)
        H.data[i] = [1]*weight_per_row
    
    return H.tocsr()
