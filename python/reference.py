import numpy as np

X=np.array([[2,3]], dtype=np.float64)

W1= np.array([
    [1,-1,2],
    [2,1,-2]
], np.float64)

B1= np.array([[1,0,1]],dtype=np.float64)

W2=np.array([
    [2],
    [-1],
    [3]
], dtype=np.float64)

B2=np.array([[1]],dtype=np.float64)

Z1=X@W1+B1
H=np.maximum(0,Z1)

Y=H@W2+B2

print("Linear 1: ", Z1)
print("ReLu:",H)
print("Final Output:",Y)