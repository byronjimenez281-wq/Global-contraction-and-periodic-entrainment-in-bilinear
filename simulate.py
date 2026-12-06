import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from pathlib import Path
out=Path(__file__).resolve().parent
p,q,a,c,b,d=.8,.5,.2,.2,.7,1.1
A,C=p+a,q+c
r=A*C+b*q-p*d
xs=2*p*C/(r+np.sqrt(r*r+4*A*d*p*C)); ys=q/(C+d*xs)
def f(t,z):
 x,y=z; return [p-A*x-b*x*y,q-C*y-d*x*y]
t=np.linspace(0,15,601); starts=[(0,0),(1,1),(1,0),(0,1),(.9,.2)]
fig,ax=plt.subplots(figsize=(6,4)); fig2,ax2=plt.subplots(figsize=(6,4))
for z in starts:
 s=solve_ivp(f,(0,15),z,t_eval=t,rtol=1e-10,atol=1e-12).y
 ax.plot(*s,label=str(z)); E=d*abs(s[0]-xs)+b*abs(s[1]-ys); ax2.semilogy(t,E,label=str(z)); bound=E[0]*np.exp(-min(A,C)*t); assert np.all(E<=bound+1e-9)
ax.scatter(xs,ys,c='black',marker='*',s=100); ax.set(xlabel='x',ylabel='y',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'phase.pdf')
ax2.semilogy(t,(b+d)*np.exp(-min(A,C)*t),'k--',label='Uniform bound'); ax2.set(xlabel='Time',ylabel='Weighted distance'); ax2.legend(fontsize=8); fig2.tight_layout(); fig2.savefig(out/'convergence.pdf')
print(xs,ys, f(0,[xs,ys])); print(np.linalg.eigvals([[-A-b*ys,-b*xs],[-d*ys,-C-d*xs]]))
from itertools import product
from scipy.integrate import solve_ivp
max_ratio=0.0
max_after_one=(-1.0,None)
max_final=(-1.0,None)
for B,D in product([.01,.7,10,100],repeat=2):
 R=A*C+B*q-p*D
 root=np.sqrt(R*R+4*A*D*p*C)
 X=2*p*C/(R+root) if R>=0 else (root-R)/(2*A*D)
 Y=q/(C+D*X)
 def g(t,z):
  x,y=z;return [p-A*x-B*x*y,q-C*y-D*x*y]
 for z in [(0,0),(1,1),(3,2)]:
  sol=solve_ivp(g,(0,15),z,t_eval=t,method='Radau',rtol=1e-10,atol=1e-12); assert sol.success
  E=D*abs(sol.y[0]-X)+B*abs(sol.y[1]-Y)
  assert np.all(E<=E[0]*np.exp(-min(A,C)*t)+1e-7)
  ratio=E/(E[0]*np.exp(-min(A,C)*t))
  max_ratio=max(max_ratio,float(np.max(ratio[1:])))
  k=np.flatnonzero(t>=1)[np.argmax(ratio[t>=1])]
  if ratio[k]>max_after_one[0]: max_after_one=(float(ratio[k]),(B,D,z,float(t[k])))
  if ratio[-1]>max_final[0]: max_final=(float(ratio[-1]),(B,D,z,float(t[-1])))
 print('sweep',B,D,X,Y)
print(f"Maximum positive-time sweep ratio: {max_ratio:.8f}")
print(f"Maximum sweep ratio for t >= 1: {max_after_one[0]:.8f}; b,d,initial,t = {max_after_one[1]}")
print(f"Maximum sweep ratio at t = 15: {max_final[0]:.8f}; b,d,initial,t = {max_final[1]}")
def forced(t,z):
 P=.8+.25*np.sin(2*np.pi*t/5);Q=.5+.15*np.cos(2*np.pi*t/5);x,y=z
 return [P*(1-x)-a*x-b*x*y,Q*(1-y)-c*y-d*x*y]
tt=np.linspace(0,25,1001); fig,(ax,axfull)=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw={'width_ratios':[1,1.35]}); sols=[]
from matplotlib.lines import Line2D
styles=['-','--',':']
initials=[(0,0),(1,1),(3,2)]
for z,style in zip(initials,styles):
 sol=solve_ivp(forced,(0,25),z,t_eval=tt,rtol=1e-10,atol=1e-12);assert sol.success;sols.append(sol.y)
 for panel in (ax,axfull):
  panel.plot(tt,sol.y[0],color='tab:blue',linestyle=style,linewidth=1.8);panel.plot(tt,sol.y[1],color='tab:orange',linestyle=style,linewidth=1.8)
  panel.scatter([0,0],sol.y[:,0],c=['tab:blue','tab:orange'],s=12,zorder=4)
for S in sols[1:]:
 E=d*abs(S[0]-sols[0][0])+b*abs(S[1]-sols[0][1]);assert np.all(E<=E[0]*np.exp(-.55*tt)+1e-8)
ax.set(xlabel='Time',ylabel='State',xlim=(-.06,3),title='Initial transient'); axfull.set(xlabel='Time',xlim=(-.3,25),title='Full response')
handles=[Line2D([0],[0],color='tab:blue',label=r'$x(t)$'),Line2D([0],[0],color='tab:orange',label=r'$y(t)$')]
handles += [Line2D([0],[0],color='0.25',linestyle=style,label=f'Initial {z}') for z,style in zip(initials,styles)]
fig.legend(handles=handles,loc='upper center',fontsize=8,ncol=3,frameon=False)
fig.tight_layout(rect=(0,0,1,.84));fig.savefig(out/'periodic.pdf')
print('All numerical assertions passed.')
