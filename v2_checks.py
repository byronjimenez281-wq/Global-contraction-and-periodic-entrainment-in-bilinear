"""Reproduce version 2 experiments. Fixed seed; sampled numerical checks, not proofs."""
from pathlib import Path
import csv, json, platform, time
import numpy as np
import scipy
from scipy import sparse
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import linprog, root
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
DATA=OUT/'data'; DATA.mkdir(exist_ok=True)
SEED=20261205
rng=np.random.default_rng(SEED)
RTOL=1e-9; ATOL=1e-11; LP_TOL=1e-7
plt.rcParams.update({'font.size':10,'axes.labelsize':11,'legend.fontsize':9,'pdf.fonttype':42})

def margin(B,A,w,L=None,U=None):
    n=len(A); L=np.zeros(n) if L is None else L; U=np.ones(n) if U is None else U
    B=B.toarray() if sparse.issparse(B) else B
    C=w[:,None]*B/w[None,:]-B.T
    return A-(np.maximum(C,0)*U[:,None]+np.minimum(C,0)*L[:,None]).sum(axis=0)

def optimal(B,A,L=None,U=None,steps=21):
    """Sparse LP; numerical bisection, returns achieved margin and upper search bracket.
    A positive directly evaluated margin, not solver status alone, is the numerical certificate.
    """
    n=len(A); L=np.zeros(n) if L is None else L; U=np.ones(n) if U is None else U
    B=B.toarray() if sparse.issparse(B) else B
    i,j=np.nonzero((B+B.T)>0); m=len(i); k=np.arange(m); N=n+m+1
    # s >= 0, s >= w_i b_ij - w_j b_ji; w_i >= delta
    row=np.r_[k,k,k,m+np.arange(n),m+np.arange(n)]
    col=np.r_[i,j,n+k,np.arange(n),np.full(n,N-1)]
    val=np.r_[B[i,j],-B[j,i],-np.ones(m),-np.ones(n),np.ones(n)]
    base=sparse.coo_matrix((val,(row,col)),shape=(m+n,N)).tocsr()
    # sum_i (L_i c_ij + (U_i-L_i)s_ij) <= (A_j-gamma) w_j
    col2=np.r_[i,j,n+k]; row2=np.r_[j,j,j]; val2=np.r_[L[i]*B[i,j],-L[i]*B[j,i],U[i]-L[i]]
    block=sparse.coo_matrix((val2,(row2,col2)),shape=(n,N)).tocsr()
    eq=sparse.csr_matrix((np.ones(n),(np.zeros(n,dtype=int),np.arange(n))),shape=(1,N))
    cost=np.zeros(N);cost[-1]=-1
    w=np.ones(n)/n; lo=float(min(margin(B,A,w,L,U))); hi=float(min(A)) if not np.any(L) else float(max(A)+np.max(B)*n)
    # General box upper bound from trace: max decay of a diagonal entry across the box.
    if np.any(L): hi=float(np.min(A+B@L)) # column measure >= diagonal at x=L
    upper=max(hi,lo)
    for _ in range(steps):
        gam=(lo+upper)/2
        diag=sparse.coo_matrix((gam-A,(np.arange(n),np.arange(n))),shape=(n,N)).tocsr()
        mat=sparse.vstack([base,block+diag],format='csr')
        res=linprog(cost,A_ub=mat,b_ub=np.zeros(m+2*n),A_eq=eq,b_eq=[1],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if res.success and res.x[-1]>1e-9 and min(res.x[:n])>1e-9:
            wc=res.x[:n]; achieved=float(min(margin(B,A,wc,L,U)))
            if achieved>=gam-LP_TOL:
                if achieved>lo: lo=achieved; w=wc
                else: upper=gam # numerical stagnation; bracket not rigorous
                continue
        upper=gam
        if upper<lo: upper=lo;break
    return w,float(min(margin(B,A,w,L,U))),upper

def f_factory(B,p,a):
    return lambda t,x:p-(p+a)*x-x*(B@x)

def jac_factory(B,p,a):
    return lambda t,x:-sparse.diags(p+a+B@x)-sparse.diags(x)@B

def eq_solve(B,p,a):
    # Alternating fixed-point enclosure iteration, then root solve in log coordinates.
    A=p+a; x=p/A
    for _ in range(2000):
        y=p/(A+B@x)
        if np.max(abs(np.log(y/x)))<1e-13: x=y;break
        x=np.sqrt(x*y)
    F=f_factory(B,p,a); resid=float(np.max(abs(F(0,x)/x)))
    assert resid<1e-8,(len(p),resid)
    return x,resid

def logE(Y,x):
    return np.expm1(np.max(np.abs(np.log(Y/x[:,None])),axis=0))

def run_network(name,B,p,a,case_seed):
    n=len(p); A=p+a; alpha=float(min(A)); B=sparse.csr_matrix(B)
    x,resid=eq_solve(B,p,a); L=x/1.1;U=np.minimum(1,1.1*x)
    lower=p-L*(A+B@U); upper=p-U*(A+B@L)
    assert min(lower)>0 and max(upper)<0
    t0=time.perf_counter(); w,eta,ub=optimal(B,A); lp_seconds=time.perf_counter()-t0
    plain=float(min(margin(B,A,np.ones(n))))
    refined=float(min(margin(B,A,np.ones(n),L,U)))
    wr,er,ur=optimal(B,A,L,U)
    assert eta>=plain-1e-7 and er>=refined-1e-7
    rr=np.random.default_rng(case_seed); z=np.exp(rr.uniform(-3,1.2,n)); z2=np.exp(rr.uniform(-3,1.2,n)); t=np.linspace(0,12,241)
    F=f_factory(B,p,a); J=jac_factory(B,p,a); now=time.perf_counter(); checks=[]; tail=[]; sols=[]; evals=0
    for init in (z,z2):
        sol=solve_ivp(F,(0,12),init,t_eval=t,method='BDF',jac=J,rtol=RTOL,atol=ATOL)
        assert sol.success and np.all(sol.y>0);evals+=sol.nfev;sols.append(sol.y)
        E=logE(sol.y,x); bound=E[0]*np.exp(-alpha*t)
        checks.append(float(np.max(E-bound))); assert np.all(E<=bound+2e-7)
        tail.append(float(E[-1]));
    seconds=time.perf_counter()-now
    # Validate incremental estimates from two trajectories initialized in the box.
    local=[]
    for init in (L,U):
        sol=solve_ivp(F,(0,12),init,t_eval=t,method='BDF',jac=J,rtol=RTOL,atol=ATOL)
        assert sol.success and np.all(sol.y>=L[:,None]-1e-8) and np.all(sol.y<=U[:,None]+1e-8)
        local.append(sol.y)
    dist=wr@abs(local[0]-local[1])
    if er>0: assert np.all(dist<=dist[0]*np.exp(-er*t)+2e-7)
    # Explicit local relative-infinity certificate, always positive on a sufficiently small log box.
    S=B@x; msmall=1+min(.1,alpha/(4*max(float(max(S)),alpha)))
    Lin=x/msmall; Uin=x*msmall
    eta_inf=float(min(A-(msmall-1/msmall)*S)); assert eta_inf>0
    assert min(p-Lin*(A+B@Uin))>0 and max(p-Uin*(A+B@Lin))<0
    loc_inf=[]
    for init in (Lin,Uin):
        sol=solve_ivp(F,(0,12),init,t_eval=t,method='BDF',jac=J,rtol=RTOL,atol=ATOL);assert sol.success
        loc_inf.append(sol.y)
    dinf=np.max(abs(loc_inf[0]-loc_inf[1])/x[:,None],axis=0)
    assert np.all(dinf<=dinf[0]*np.exp(-eta_inf*t)+2e-7)
    np.savez(DATA/f'{name}_trajectories.npz',t=t,first=sols[0],second=sols[1],box_first=local[0],box_second=local[1])
    # A second tolerance on the same initial state, independent stiff solver for small cases.
    method='Radau' if n<=50 else 'BDF'
    tight=solve_ivp(F,(0,12),z,t_eval=t,method=method,jac=J,rtol=RTOL/10,atol=ATOL/10)
    assert tight.success
    difference=float(np.max(abs(tight.y-sols[0]))); assert difference<2e-6
    sparse.save_npz(DATA/f'{name}_B.npz',B)
    np.savez_compressed(DATA/f'{name}_parameters.npz',p=p,a=a,xstar=x,w=w,L=L,U=U,w_refined=wr,initial=z,initial2=z2)
    return dict(case=name,n=n,edges=B.nnz,alpha=alpha,plain=plain,optimized=eta,lp_upper=ub,condition=float(max(w)/min(w)),box_plain=refined,box_optimized=er,box_lp_upper=ur,local_infty_rate=eta_inf,local_infty_M=msmall,observed_log_rate_1_to_5=float(np.log(logE(sols[0],x)[20]/logE(sols[0],x)[100])/4),residual=resid,log_excess=max(checks),terminal_E=max(tail),lp_seconds=lp_seconds,ode_seconds=seconds,nfev=evals,tolerance_difference=difference,seed=case_seed)

def cycle(n,k):
    B=np.zeros((n,n)); B[np.arange(n),(np.arange(n)+1)%n]=k; return B

def random_network(n,kind):
    if kind=='cycle': return cycle(n,4)
    if kind=='complete':
        B=rng.uniform(.2,2,(n,n)); np.fill_diagonal(B,0);return B
    if kind=='hierarchy':
        B=np.zeros((n,n));
        for i in range(1,n): B[i,(i-1)//2]=rng.uniform(1,8)
        return B
    if kind=='partial':
        C=np.zeros((n,n));
        for i in range(n):
            j=(i+1)%n;C[i,j]=C[j,i]=rng.uniform(.5,3)
        C[0,2]=6;return C
    B=np.zeros((n,n))
    for i in range(n):
        for j in rng.choice(np.delete(np.arange(n),i),size=min(4,n-1),replace=False):
            B[i,j]=10**rng.uniform(-2,2) if kind=='stress' else rng.uniform(.1,4)
    return B

# Analytic regression cases: cycle, refined cycle, and nonattainment.
B=cycle(3,4); A=np.ones(3); w,eta,_=optimal(B,A);assert abs(eta+3)<1e-7
_,eta_box,_=optimal(B,A,np.full(3,.2),np.full(3,.3));assert abs(eta_box-.6)<1e-7
_,eta_deg,_=optimal(np.array([[0.,1.],[0.,0.]]),np.ones(2));assert .999<eta_deg<=1
# Test the exact sharpness state, using derivative of the active upper coordinate.
xstar=np.full(3,.25); M=2.; z=xstar*np.array([M,1/M,1/M]); F=f_factory(B,np.full(3,.5),np.full(3,.5)); assert abs(M*F(0,z)[0]/z[0]+(M-1))<1e-12
# Ring plot and quantitative comparison.
t=np.linspace(0,12,481); starts=[np.array([.5,.125,.125]),np.array([3.,.08,1.]),np.array([.01,2.,.2])]
fig,axs=plt.subplots(1,2,figsize=(8.5,3.4));
for k,z in enumerate(starts):
    s=solve_ivp(F,(0,12),z,t_eval=t,rtol=1e-11,atol=1e-13); assert s.success
    E=logE(s.y,xstar);assert np.all(E<=E[0]*np.exp(-t)+1e-8)
    axs[1].semilogy(t,np.maximum(E/E[0],1e-14),['-','--','-.'][k],label=f'Initial {k+1}')
    if k==1:
        for i in range(3): axs[0].plot(t,s.y[i],['-','--',':'][i],label=f'$x_{i+1}$')
axs[0].axhline(.25,color='k',lw=.8); axs[0].axhspan(.2,.3,color='0.85',alpha=.6);axs[0].set(xlabel='Time',ylabel='State',xlim=(0,6));axs[0].legend()
axs[1].semilogy(t,np.exp(-t),'k:',lw=2,label='Certified envelope');axs[1].set(xlabel='Time',ylabel='$E(t)/E(0)$');axs[1].legend();fig.tight_layout();fig.savefig(OUT/'directed_cycle.pdf');plt.close(fig)

# Mean contraction: same directed ring; frequency and amplitude sweep.
period_rows=[];fig,ax=plt.subplots(1,2,figsize=(8.5,3.4))
for amp in (.25,2.,3.5):
    for freq in (.5,1.,2.):
        T=2*np.pi/freq; tt=np.linspace(0,4*T,1201)
        def f(t,x):
            p=4+amp*np.sin(freq*t);return p-(p+.5)*x-x*(B@x)
        sol=[solve_ivp(f,(0,4*T),z,t_eval=tt,rtol=1e-10,atol=1e-12) for z in ([0,0,0],[1,.5,.2])]
        assert all(s.success for s in sol)
        D=np.sum(abs(sol[0].y-sol[1].y),axis=0); expo=-.5*tt+amp/freq*(np.cos(freq*tt)-1)
        assert np.all(D<=D[0]*np.exp(expo)+1e-8)
        period_rows.append(dict(amplitude=amp,frequency=freq,period=T,peak_measure=amp-.5,mean_measure=-.5,period_factor=np.exp(-.5*T),observed_first_period_ratio=D[300]/D[0]))
        if amp==2 and freq==1:
            tx=tt[:301]; measure=-.5-amp*np.sin(tx);ax[0].plot(tx,measure,'k-');ax[0].axhline(0,color='0.5',ls='--');ax[0].fill_between(tx,0,measure,where=measure>0,color='0.8');ax[0].set(xlabel='Time within period',ylabel='Worst column measure')
            ax[1].semilogy(tt,np.maximum(D/D[0],1e-15),label='Pair distance');ax[1].semilogy(tt,np.exp(expo),'k--',label='Integrated bound');ax[1].set(xlabel='Time',ylabel='Normalized distance');ax[1].legend()
fig.tight_layout();fig.savefig(OUT/'average_periodic.pdf');plt.close(fig)

# Additive disturbance on the strictly invariant [0.2,0.3]^3 ring box.
t=np.linspace(0,12,481); perturb=np.array([.01,-.005,.008]); nominal=solve_ivp(F,(0,12),[.2,.3,.25],t_eval=t,rtol=1e-10,atol=1e-12)
perturbed=solve_ivp(lambda t,x:F(t,x)+perturb,(0,12),[.2,.3,.25],t_eval=t,rtol=1e-10,atol=1e-12)
assert nominal.success and perturbed.success and np.all(perturbed.y>=.2-1e-9) and np.all(perturbed.y<=.3+1e-9)
err=np.sum(abs(perturbed.y-nominal.y),axis=0); env=np.sum(abs(perturb))/.6*(1-np.exp(-.6*t));assert np.all(err<=env+1e-8)
np.savetxt(OUT/'robustness_results.csv',np.c_[t,err,env],delimiter=',',header='t,l1_error,certified_bound',comments='')
print('Ring perturbation terminal error',err[-1],'asymptotic bound',np.sum(abs(perturb))/.6)
cases=[(3,'cycle'),(10,'complete'),(10,'hierarchy'),(25,'partial'),(25,'sparse'),(50,'complete'),(50,'stress'),(100,'cycle'),(100,'sparse'),(500,'stress')]
rows=[]
for k,(n,kind) in enumerate(cases):
    B=random_network(n,kind)
    if kind=='cycle': p=np.full(n,.5);a=np.full(n,.5)
    elif kind=='stress':p=10**rng.uniform(-1,1,n);a=10**rng.uniform(-1,1,n)
    else:p=rng.uniform(.4,1.2,n);a=rng.uniform(.3,.8,n)
    print('Running',n,kind,flush=True)
    rows.append(run_network(f'n{n}_{kind}',B,p,a,SEED+k))

def write_csv(name,rows):
    with open(OUT/name,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
write_csv('network_results.csv',rows);write_csv('periodic_results.csv',period_rows)
fig,ax=plt.subplots(figsize=(8.6,4.1));x=np.arange(len(rows));width=.23
for idx,key in enumerate(('plain','optimized','box_optimized')):
    ax.bar(x+(idx-1)*width,[r[key] for r in rows],width,label={'plain':'Unit cube, equal weights','optimized':'Unit cube, LP weights','box_optimized':'Refined box, LP weights'}[key],hatch=['','//','..'][idx])
ax.axhline(0,color='k',lw=.8);ax.set_yscale('symlog',linthresh=1);ax.set_xticks(x,[f"{r['n']}\n{r['case'].split('_')[1]}" for r in rows],rotation=30,ha='right');ax.set(ylabel='Signed contraction margin');ax.legend(loc='lower left',fontsize=8);fig.tight_layout();fig.savefig(OUT/'certificate_comparison.pdf');plt.close(fig)
with open(OUT/'environment.json','w') as f:json.dump(dict(seed=SEED,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),rtol=RTOL,atol=ATOL,lp_steps=21),f,indent=2)
print('All version 2 checks passed. Max residual',max(r['residual'] for r in rows),'max tolerance discrepancy',max(r['tolerance_difference'] for r in rows))
