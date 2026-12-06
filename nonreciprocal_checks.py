"""Reproduce the nonreciprocal network example and its contraction certificate."""
from itertools import product, combinations
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

p = np.array([.8,.5,.6]); a = np.array([.2,.2,.3]); A=p+a
B = np.array([[0.,2.,1.],[1.,0.,3.],[.5,1.5,0.]])
w = np.array([1.,2.,3.])
imbalance = w[:,None]*B/w[None,:] - B.T
margins = A - np.maximum(imbalance,0).sum(axis=0)
eta = margins.min()
assert np.allclose(margins,[.5,.7,.4])
cycles = B[0,1]*B[1,2]*B[2,0], B[1,0]*B[2,1]*B[0,2]
assert not np.isclose(*cycles)
def f(t,x): return p-A*x-x*(B@x)
def jac(x): return -np.diag(A+B@x)-x[:,None]*B

def lognorm(x):
    M=w[:,None]*jac(x)/w[None,:]
    return np.max(np.diag(M)+np.sum(np.abs(M),axis=0)-np.abs(np.diag(M)))
vertices=list(product([0.,1.],repeat=3))
vertex_max=max(lognorm(np.array(x)) for x in vertices)
assert np.isclose(vertex_max,-eta)
r=root(lambda x:f(0,x),[.4,.3,.4]); assert r.success
assert np.max(abs(f(0,r.x)))<1e-10 and np.all((r.x>0)&(r.x<1))
t=np.linspace(0,20,1001); sols=[]
for x0 in vertices:
    s=solve_ivp(f,(0,20),x0,t_eval=t,rtol=1e-10,atol=1e-12)
    assert s.success and np.all(s.y>=-1e-10) and np.all(s.y<=1+1e-10)
    sols.append(s.y)
max_excess=-np.inf
for X,Y in combinations(sols,2):
    E=w@abs(X-Y); bound=E[0]*np.exp(-eta*t)
    max_excess=max(max_excess,np.max(E-bound)); assert np.all(E<=bound+1e-9)
print('Cycle products:',cycles)
print('Margins:',margins,'rate:',eta)
print('Maximum logarithmic norm at cube vertices:',vertex_max)
print('Equilibrium:',r.x)
print('Maximum stationary residual:',np.max(abs(f(0,r.x))))
print('Pairs checked:',len(list(combinations(sols,2))))
print('Maximum sampled excess over envelope:',max_excess)
print('All nonreciprocal checks passed.')
