"""Does the constant 0.5 in unused slots bias the bootstrapping inside sign?  (same parameters as simd_topk.py)
Compares two public fillers for the unused slots of the sign input: constant 0.5 (current) vs random +-0.5 (seeded).
Input = the exact plaintext sign input of --query at --layers, after k f3 steps (sign bootstraps at k = 1, 5, 9, ...),
encrypted fresh at level depth-2, then EvalBootstrap(ct, 2, prec). Decryption is only used to measure the error.
  bias  = mean signed error over all slots (a shift common to every slot);  spread = std around that shift
  flips = used slots whose sign is wrong after bootstrapping
  python3 boot_fill.py --logring 13 --prec 18        quick check (non-secure)
  python3 boot_fill.py --secure --prec 17"""
import argparse,time
import numpy as np
import simd_topk as T

def f3(x):return x*(35-35*x**2+21*x**4-5*x**6)/16

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n",type=int,default=2048);p.add_argument("--logring",type=int,default=13);p.add_argument("--secure",action="store_true")
    p.add_argument("--depth",type=int,default=36);p.add_argument("--scale",type=int,default=59);p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    p.add_argument("--prec",type=int,default=17);p.add_argument("--reps",type=int,default=2);p.add_argument("--query",type=int,default=2)
    p.add_argument("--layers",type=int,nargs="+",default=[14,35]);p.add_argument("--steps",type=int,nargs="+",default=[0,1,5])
    a=p.parse_args();a.onehot=False;a.kout=[8];he=T.HE(a,{1});cc=he.cc
    alt=np.random.default_rng(0).choice([-1.,1.],a.n)                      # public random signs
    key,S,Ys=T.instance(a,a.query);D=key/S;print(f"q{a.query} prec {a.prec} min gap {1/S:.2e} reps {a.reps}",flush=True)
    for n,l in enumerate(T.schedule(a.n,8)):
        if n+1 in a.layers:
            h,lo,_,_=l;d=(D-np.roll(D,-h))*lo;used=lo>0
            for k in a.steps:
                for name,fill in(("const",0.5),("random",0.5*alt)):
                    x=d+fill*(1-lo)
                    for _ in range(k):x=f3(x)
                    E=[];fl=[];t=time.time()
                    for _ in range(a.reps):
                        c=cc.Encrypt(he.kp.publicKey,cc.MakeCKKSPackedPlaintext([float(v) for v in x],1,a.depth-2))
                        y=he.dec(cc.EvalBootstrap(c,2,a.prec));E.append(y-x);fl.append(int((y*x<0)[used].sum()))
                    E=np.array(E);print(f"layer {n+1} unused {100*(1-lo.mean()):.1f}% f3x{k} {name:6s} mean(x) {x.mean():+.4f} min|x| {abs(x).min():.1e}  bias {E.mean(1)} spread {E.std(1).max():.1e} max|err| {abs(E).max():.1e}  flips {fl}/{used.sum()} (smallest used |x|: {np.sum(x[used]>0)} pos {np.sum(x[used]<0)} neg)  {time.time()-t:.0f}s",flush=True)
        D,Ys=T.check(D,Ys,l)
    print(f"RSS {T.rss():.2f} GB")

if __name__=="__main__":main()
