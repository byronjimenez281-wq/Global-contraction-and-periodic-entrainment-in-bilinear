import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
import matplotlib.pyplot as plt
from pathlib import Path
out=Path(__file__).resolve().parent
w=np.array([1.,2.,4.]); p=np.array([.8,.5,.6]); a=np.array([.2,.2,.3]); B=np.array([[0,2,1],[1,0,3],[.25,1.5,0]])
assert np.allclose(w[:,None]*B,(w[:,None]*B).T)
def f(t,x): return p-(p+a)*x-x*(B@x)
r=root(lambda x:f(0,x),[.4,.3,.4]); assert r.success and np.max(abs(f(0,r.x)))<1e-10
xstar=r.x; t=np.linspace(0,15,601); mu=min(p+a)
fig,ax=plt.subplots(1,2,figsize=(9,3.6)); starts=[[0,0,0],[1,1,1],[3,2,1],[.9,.1,.6]]; maxE=0
for k,z in enumerate(starts):
 s=solve_ivp(f,(0,15),z,t_eval=t,rtol=1e-10,atol=1e-12); assert s.success
 E=w@abs(s.y-xstar[:,None]); assert np.all(E<=E[0]*np.exp(-mu*t)+1e-8); maxE=max(maxE,E[0]);
 for i in range(3): ax[0].plot(t,s.y[i],color=['C0','C1','C2'][i],alpha=.65,label=f'x{i+1}' if k==0 else None)
 ax[1].semilogy(t,E,label=f'Initial {k+1}')
ax[0].legend(fontsize=12); ax[0].set(xlabel='Time',ylabel='State'); ax[1].semilogy(t,maxE*np.exp(-mu*t),'k--',label='Envelope'); ax[1].legend(fontsize=11); ax[1].set(xlabel='Time',ylabel='Weighted error')
for axis in ax:
 axis.xaxis.label.set_size(14); axis.yaxis.label.set_size(14); axis.tick_params(axis='both',labelsize=12)
fig.tight_layout(); fig.savefig(out/'network.pdf')
def eq(v):
 p,q,a,c,b,d=v; A=p+a; C=q+c; R=A*C+b*q-p*d; x=2*p*C/(R+np.sqrt(R*R+4*A*d*p*C)); return np.array([x,q/(C+d*x)])
v=np.array([.8,.5,.2,.2,.7,1.1]); x,y=eq(v); p,q,a,c,b,d=v; L=p+a+b*y; M=q+c+d*x; delta=L*M-b*d*x*y
S=np.array([[M*(1-x),-b*x*(1-y),-M*x,b*x*y,-M*x*y,b*x*x*y],[-d*y*(1-x),L*(1-y),d*x*y,-L*y,d*x*y*y,-L*x*y]])/delta
h=1e-5; fd=np.column_stack([(eq(v+h*e)-eq(v-h*e))/(2*h) for e in np.eye(6)]); assert np.max(abs(S-fd))<1e-8; assert np.max(abs(S@v))<1e-12
print('Network equilibrium:',xstar); print('Maximum sensitivity discrepancy:',np.max(abs(S-fd))); print('Scaling residual:',S@v); print('All extension checks passed.')
