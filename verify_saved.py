"""Verify the saved numerical results without rerunning optimization or integration."""
import csv, pathlib, numpy as np
from scipy import sparse
p=pathlib.Path(__file__).resolve().parent
rows=list(csv.DictReader(open(p/'network_results.csv')))
assert len(rows)==10 and max(int(r['n']) for r in rows)==500
for r in rows:
    stem=r['case']; B=sparse.load_npz(p/'data'/f'{stem}_B.npz')
    z=np.load(p/'data'/f'{stem}_parameters.npz'); t=np.load(p/'data'/f'{stem}_trajectories.npz'); n=int(r['n'])
    assert B.shape==(n,n) and B.nnz==int(r['edges']); assert t['first'].shape==(n,241)
    x=z['xstar']; A=z['p']+z['a']; br=B.toarray()
    assert np.max(abs(z['p']-A*x-x*(B@x))/x)<1e-8
    W=z['w']; c=W[:,None]*br/W[None,:]-br.T
    assert abs(min(A-np.maximum(c,0).sum(axis=0))-float(r['optimized']))<1e-7
    wr=z['w_refined']; cr=wr[:,None]*br/wr[None,:]-br.T; L=z['L']; U=z['U']
    assert abs(min(A-(np.maximum(cr,0)*U[:,None]+np.minimum(cr,0)*L[:,None]).sum(axis=0))-float(r['box_optimized']))<1e-7
    assert np.all(z['p']-L*(A+B@U)>0) and np.all(z['p']-U*(A+B@L)<0)
    for key in ('first','second'):
        y=t[key]; E=np.expm1(np.max(abs(np.log(y/x[:,None])),axis=0))
        assert np.all(E<=E[0]*np.exp(-min(A)*t['t'])+2e-7)
    dist=wr@abs(t['box_first']-t['box_second']); rate=float(r['box_optimized'])
    if rate>0: assert np.all(dist<=dist[0]*np.exp(-rate*t['t'])+2e-7)
print('Independent check of all 10 retained data cases and weights passed.')
