"""Count homomorphic operations of the real pipelines (simd_topk / enc_dist / multicloud code, unchanged).
Wraps the CryptoContext in a counting proxy, so every EvalRotate / EvalMult / EvalBootstrap / ReEncrypt that the
real code issues is counted, per phase. Bootstrap / sign decisions depend only on ciphertext levels (public), so the
counts are the same for every query and for every ring dimension with the same depth; one query is enough.
EvalMult is split into ct x ct (needs relinearisation = key switching), ct x plaintext and ct x scalar.
A bootstrap is one entry (its internal rotations are not counted). No decryption is done here.
  python3 count_ops.py single --kout 8 16 32        one cloud, N = 2048, encrypted distance + one-hot filter
  python3 count_ops.py multi  --clouds 2 --k 5      2 clouds + coordinator (merge, sort, vote + ArgMax), PRE
Output: out/ops_single.csv, out/ops_multi.csv (one row per phase), per-layer-kind lines in the log."""
import argparse,csv,os,time
from collections import Counter
import numpy as np
import simd_topk as T

KEYS=["layers","f3","boot","rot","mult_ct","mult_pt","mult_scalar","add","pre","seconds"]
CUR=[None]
NCT=10                     # one-hot label ciphertexts sent with D by each cloud

class Count:
    """proxy around a CryptoContext; counts per phase"""
    def __init__(s,cc):s._cc=cc;s.phase="setup";s.c={};s.t={};s.t0=time.time();CUR[0]=s
    def set(s,ph):
        now=time.time();s.t[s.phase]=s.t.get(s.phase,0)+now-s.t0;s.t0=now;s.phase=ph
    def add(s,k,n=1):s.c.setdefault(s.phase,Counter())[k]+=n
    def __getattr__(s,name):
        f=getattr(s._cc,name)
        if not callable(f) or not name.startswith(("Eval","ReEncrypt")):return f
        def g(*x,**kw):
            if name=="EvalMult":
                kind=type(x[1]).__name__
                s.add("mult_ct" if "Ciphertext" in kind else "mult_pt" if "Plaintext" in kind else "mult_scalar")
            elif name in("EvalAdd","EvalSub"):s.add("add")
            else:s.add({"EvalRotate":"rot","EvalBootstrap":"boot","ReEncrypt":"pre"}.get(name,name))
            r=f(*x,**kw)
            if name=="ReEncrypt":           # all 1+C ciphertexts of a cloud re-encrypted -> coordinator's merge; coordinator PRE -> querist
                if not s.phase.startswith("cloud"):s.set("querist")
                elif s.c[s.phase]["pre"]%(1+NCT)==0:s.set("coordinator:merge")
            return r
        return g

_f3=T.HE.f3
def f3(s,x):CUR[0].add("f3");return _f3(s,x)
T.HE.f3=f3

def write(path,rows):
    os.makedirs("out",exist_ok=True)
    with open(path,"w",newline="") as fh:
        w=csv.DictWriter(fh,["setting","phase"]+KEYS);w.writeheader();[w.writerow(r) for r in rows]
    for r in rows:print("ROW",r,flush=True)

def rows_of(cnt,setting):
    cnt.set("end");out=[]
    for ph,v in cnt.c.items():
        if ph in("setup","end"):continue
        r=dict(setting=setting,phase=ph,seconds=round(cnt.t.get(ph,0),1));r.update({k:v[k] for k in KEYS if k not in r});out.append(r)
    return out

def cmd_single(a):
    import enc_dist as E
    rows=[]
    for K in a.kout:
        sch=T.schedule(a.n,K);he=T.HE(a,{l[0] for l in sch});cnt=Count(he.cc);he.cc=cnt
        _,_,Ys=T.instance(a,0)
        cnt.set("distance");eD,_,_=E.enc_distance(he,a,0)
        cnt.set("encrypt labels");eY=[he.enc(v) for v in Ys]
        cnt.set("filter");per={}
        for l in sch:
            before=Counter(cnt.c.get("filter",Counter()));eD,eY=he.layer(eD,eY,l);cnt.add("layers")
            per.setdefault(l[3],[]).append(cnt.c["filter"]-before)
        rows+=rows_of(cnt,f"single N={a.n} K_out={K} onehot");write("out/ops_single.csv",rows)   # after every K_out
        for kind,L in per.items():
            print(f"K{K} {kind:5s} x{len(L):2d} "+"  ".join(f"{k} {min(d[k] for d in L)}-{max(d[k] for d in L)} (sum {sum(d[k] for d in L)})" for k in("boot","rot","mult_ct","f3")),flush=True)
        del he
    write("out/ops_single.csv",rows)

def cmd_multi(a):
    import multicloud as MC
    ctx=MC.context
    MC.context=lambda a_,N:Count(ctx(a_,N))
    lay,enc=T.HE.layer,T.HE.enc
    def layer(s,*x):
        c=CUR[0];c.set(f"{s.name}:{'sort' if s.name=='coordinator' else 'filter'}");c.add("layers")
        r=lay(s,*x);c.set(f"{s.name}:{'vote+argmax' if s.name=='coordinator' else 'mask+PRE'}");return r
    def enc_(s,v):
        c=CUR[0]
        if s.name.startswith("cloud") and not c.phase.startswith(s.name):c.set(f"{s.name}:distance")
        return enc(s,v)
    MC.Party.layer=layer;MC.Party.enc=enc_
    a.queries=[0];a.check=False;MC.cmd_run(a)
    write("out/ops_multi.csv",rows_of(CUR[0],f"multi clouds={a.clouds} k={a.k} K_out={a.kout}"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["single","multi"]);p.add_argument("--n",type=int,default=2048)
    p.add_argument("--kout",type=int,nargs="+",default=[8]);p.add_argument("--clouds",type=int,default=2);p.add_argument("--k",type=int,default=5)
    p.add_argument("--logring",type=int,default=13);p.add_argument("--depth",type=int,default=36);p.add_argument("--scale",type=int,default=59)
    p.add_argument("--prec",type=int,default=18);p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    a=p.parse_args();a.secure=False;a.onehot=True;a.clean=True;a.fill="random"
    if a.mode=="multi":a.kout=a.kout[0]
    {"single":cmd_single,"multi":cmd_multi}[a.mode](a)
