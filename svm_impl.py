#!/usr/bin/env python3
"""Linear SVM — sub-gradient descent on hinge loss."""
import random

class LinearSVM:
    def __init__(self, lr=0.01, C=1.0, epochs=1000):
        self.lr=lr; self.C=C; self.epochs=epochs
    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.w = [0]*d; self.b = 0
        for epoch in range(self.epochs):
            lr = self.lr / (1 + epoch*0.001)
            for i in range(n):
                margin = y[i] * (sum(self.w[j]*X[i][j] for j in range(d)) + self.b)
                if margin < 1:
                    for j in range(d): self.w[j] += lr * (self.C*y[i]*X[i][j] - self.w[j]/n)
                    self.b += lr * self.C * y[i]
                else:
                    for j in range(d): self.w[j] -= lr * self.w[j] / n
    def predict(self, x):
        return 1 if sum(self.w[j]*x[j] for j in range(len(x))) + self.b >= 0 else -1

def main():
    X = [[0,0],[1,0],[0,1],[2,2],[3,2],[2,3]]; y = [-1,-1,-1,1,1,1]
    svm = LinearSVM(lr=0.01, C=1.0, epochs=500); svm.fit(X, y)
    for x, label in zip(X, y): print(f"{x}: pred={svm.predict(x)}, true={label}")

if __name__ == "__main__": main()
