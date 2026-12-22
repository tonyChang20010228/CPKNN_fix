"""List test queries by plaintext vote margin (k=5, global-index tie-break as in multicloud.py). Plaintext only; used to
choose near-tie queries for the encrypted run, so those queries are a deliberate selection, not a random sample."""
import numpy as np, simd_topk as T
from collections import Counter
X,y,Q,yq=T.load();k=5;R=[]
for q in range(len(Q)):
    d=((X-Q[q])**2).sum(1);nn=np.argsort(d*2048+np.arange(len(X)))[:k]
    v=np.bincount(y[nn],minlength=10);s=np.sort(v)[::-1];R.append((s[0]-s[1],q,v.tolist(),int(v.argmax()),int(yq[q])))
print("margin (top1-top2) -> number of queries:",dict(sorted(Counter(int(r[0]) for r in R).items())))
for r in sorted(R):
    if r[0]<=1:print(f"margin {r[0]} q{r[1]} votes {r[2]} pred {r[3]} truth {r[4]}")
