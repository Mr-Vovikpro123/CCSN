import numpy as np
import math

dr = 0.01
N = 50000
n = 3
gamma = (n + 1) / n

def sedov_taylor():
    radius = np.arange(dr / 2, N + dr / 2, dr)
    rho = np.ones(N + 4)
    p = 1e-5 * np.ones(N + 4)
    rho_v = np.zeros(N + 4)
    e = p / (gamma - 1)
    e[2:27] += 50
    vol = np.ones(N + 4)

    return rho, rho_v, e, radius, vol, dr