import numpy as np

def forward_solve_square(A:np.ndarray, b:np.ndarray) -> ndarray:
    """
    A: nxn matrix, b: column vector of length n
    Returns: column vector x of length n such that Ax = b 
    """
    