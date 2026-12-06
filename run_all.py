"""Reproduce the numerical evidence and vector figures."""
import os, subprocess, sys
from pathlib import Path
p=Path(__file__).resolve().parent
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
for script,log in [('simulate.py','numerical_results.txt'),('extended_checks.py','extended_results.txt'),('nonreciprocal_checks.py','nonreciprocal_results.txt'),('v2_checks.py','v2_results.txt')]:
    print('Running',script,flush=True)
    with open(p/log,'w',encoding='utf-8') as f:
        subprocess.run([sys.executable,script],cwd=p,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('Finished. All numerical programs exited successfully.')
