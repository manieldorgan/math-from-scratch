import numpy as np

def diff_quotient(f, x, h = 1e-8):
    return (f(x + h) - f(x)) / h

def central_diff(f, x, h=1e-5):
    return ((f(x + h) - f(x - h)) / (2 * h))

# computing the effective step as the difference of actual floating-point evaluation points 
# (instead of just a small h) reduces error
def good_diff(f, x, h=1e-6):
    xp = x + h
    xm = x - h
    dx = xp - xm
    return (f(xp) - f(xm)) / dx

print(diff_quotient(lambda x: x**2, 2), diff_quotient(np.sin, 0))
print(central_diff(lambda x: x**2, 2), central_diff(np.sin, 0))
print(central_diff(lambda x: x**2, 2), good_diff(np.sin, 0))

# NEED TO: sweep h across many orders of magnitude
# plot the error against the true derivative on a log-log scale
# find optimal h values