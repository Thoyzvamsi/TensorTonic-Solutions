import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    rows,cols = len(A),len(A[0])
    new_arr = np.zeros((cols,rows))
    for i in range(rows):
        for j in range(cols):
           new_arr[j,i] = A[i][j]
            
    return new_arr