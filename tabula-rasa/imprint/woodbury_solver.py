import torch

def solve_delta(K, R, B=None, P=None, lam=1., eta=1., mu=.02):
    """Column-oriented keys and residuals; reference ridge solver."""
    if mu <= 0 or min(lam, eta) < 0:
        raise ValueError('invalid regularization')
    if K.ndim != 2 or R.ndim != 2 or K.shape[1] != R.shape[1]:
        raise ValueError('incompatible keys and residuals')
    keys, targets = [K], [R]
    for X, weight in ((B, lam), (P, eta)):
        if X is not None and weight:
            keys.append(X * weight**.5)
            targets.append(R.new_zeros(R.shape[0], X.shape[1]))
    A, T = torch.cat(keys, 1), torch.cat(targets, 1)
    if A.shape[0] <= A.shape[1]:
        M = A @ A.T + mu * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
        return torch.linalg.solve(M, A @ T.T).T
    M = A.T @ A + mu * torch.eye(A.shape[1], device=A.device, dtype=A.dtype)
    return torch.linalg.solve(M, T.T).T @ A.T
