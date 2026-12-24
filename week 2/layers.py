import numpy as np

# ======== Paste your finished Dense class here ========
class Dense:
    """Fully-connected layer:  out = x @ W + b"""

    def __init__(self, n_in, n_out,weight_init_mult=0.01):
        self.W = np.random.randn(n_in, n_out) * weight_init_mult   # initialize random weights
        self.b = np.zeros((1, n_out))                  # initialize zero bias
        self.dW = np.zeros_like(self.W)                # change in weights, will be filled by backward()
        self.db = np.zeros_like(self.b)                # change in bias, will be filled by backward()
        self.x = None                                  # input remembered by forward()

    def forward(self, x):
        self.x = x                       # remember the input: backward() needs it
        return x @ self.W + self.b       # (N, n_in) @ (n_in, n_out) + (1, n_out) -> (N, n_out)

    def backward(self, grad_out):
        # TODO: set self.dW, set self.db, compute grad_x, and return grad_x (formulas in the table above)
        self.dW=self.x.T@grad_out
        self.db=grad_out.sum(axis=0,keepdims=True)
        grad_x=grad_out@self.W.T
        return grad_x

# ======== Paste your finished MSELoss class here ========
class MSELoss:
    """Mean squared error: L = mean((pred - target)^2)"""

    def forward(self, pred, target):
        assert pred.shape == target.shape, (
            f"Shape mismatch: pred {pred.shape} vs target {target.shape}. Reshape y with y.reshape(-1, 1).")
        self.pred, self.target = pred, target      # remembered for backward()
        # TODO: return the loss
        return np.mean((pred-target)**2)

    def backward(self):
        # TODO: return the gradient (same shape as self.pred)
        a=np.shape(self.pred)
        c=a[0]*a[1]
        return (self.pred-self.target)*2/c


# ======== Paste your finished Step class here ========
class Step:
    """Outputs 1 if the input is positive, else 0."""

    def forward(self, x):
        # TODO: return a float array, 1.0 where x > 0 and 0.0 elsewhere
        return np.array(x>0)

    def backward(self, grad_out):
        return np.zeros_like(grad_out)      # GIVEN


# ======== Paste your finished Sigmoid class here ========
class Sigmoid:
    """Squashes values into (0, 1)."""

    def forward(self, x):
        # TODO: compute the sigmoid, store it in self.out, and return it
        self.out=1/(1+np.exp(-x))
        return self.out

    def backward(self, grad_out):
        # TODO: return grad_out * out * (1 - out), using the stored output
        return grad_out*self.out*(1-self.out)

# ======== Paste your finished BinaryCrossEntropy class here ========
class BinaryCrossEntropy:
    def forward(self, pred, target):
        self.p = np.clip(pred, 1e-7, 1 - 1e-7)     # GIVEN: keep p away from exactly 0 and 1
        self.target = target
        # TODO: return the loss
        return -np.mean(target*np.log(self.p)+(1-target)*np.log(1-self.p))

    def backward(self):
        # TODO: return the gradient (same shape as self.p)
        y=self.target
        p=self.p
        return (-y/p+(1-y)/(1-p))/y.size
