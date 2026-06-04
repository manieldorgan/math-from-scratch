import numpy as np

# Given a matrix A and column vector x, we want Ax.
# There are two main pictures, the row picture and column picture.

# REDO THE SIMPLE DOT PRODUCT IN BASIC TOOLS WITH NUMPY OBJECTS SO I CAN CALL MY OWN DOT PRODUCT HERE

def matVecMult(A: np.ndarray, x: np.ndarray, alg: str = "col") -> np.ndarray:
    """
    A: mxn matrix, x: vector of length n 
    Returns: vector of length m, the product A @ x
    """
    assert A.shape[1] == x.shape[0], "number of columns of A must equal the length of x" 
    
    Ax = np.zeros((A.shape[0],), dtype=np.float64)

    if alg.lower() == "row":   # Row Picture: the ith element of Ax is the dot product of the ith row in A and x.
        for i in range(A.shape[0]):
            Ax[i] = np.dot(A[i],x)
    elif alg.lower() == "col":   # Column Picture: 
        ...
    else:
        raise ValueError(f"unknown choice of algorithm: {alg}")
    
    return Ax

# Test cases
A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)   # testing non square
x = np.array([1, 1, 1], dtype=float)
print(np.allclose(matVecMult(A, x, "row"), A @ x))   # True if correct