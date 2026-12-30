import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    m ,input_size = np.shape(X)
    w = np.array(np.zeros((input_size,)))
    b = 0.0

    for epoch in range(steps):
        dw, db = grad(X,y,w,b,m)
        w = w - lr * dw
        b = b - lr * db
    return (w,b)

def model(x,w,b):
    x = np.array(x,dtype=np.float64)
    return 1/(1+np.exp(-(x @ w + b)))
    
def loss(X,Y,w,b):
    n = X.shape[-1]
    for i in range(n):
        p = model(X[i],w,b)
        loss_ += Y[i] @ np.log(p) + (1 - Y[i]) @ np.log(1-p)
    return -loss_/n

def grad(X,y,w,b,m):
    y_hat = model(X,w,b)
    error = y_hat - y
    dw = (X.T @ error) / m
    db = np.mean(error)
    return dw,db
        