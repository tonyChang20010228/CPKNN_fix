"""Measure CKKS bootstrapping precision to pick the `prec` argument of EvalBootstrap(ct, iters, prec).
Same crypto parameters as simd_topk.py (imports its HE class); only bootstrapping is run, keys are shared.
  python3 boot_prec.py --logring 13                       quick check (non-secure)
  python3 boot_prec.py --secure --precs 16 17 18 19 20    ring chosen by OpenFHE (expected 2^17)
Input = the query-0 distance vector of simd_topk.py, encrypted at level depth-2 (same as `probe`).
OpenFHE supports only 1 or 2 iterations. Decryption is only used to measure error."""
import argparse,time
import numpy as np
from simd_topk import HE,instance,rss

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n",type=int,default=2048);p.add_argument("--logring",type=int,default=13)
    p.add_argument("--secure",action="store_true");p.add_argument("--depth",type=int,default=36)
    p.add_argument("--scale",type=int,default=59);p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    p.add_argument("--precs",type=int,nargs="+",default=[16,17,18,19,20],help="prec values tried with 2 iterations")
    p.add_argument("--reps",type=int,default=2,help="repetitions per setting (fresh encryption each time)")
    a=p.parse_args();a.prec=18;a.onehot=False;a.kout=[8]
    he=HE(a,{1});key,S,_=instance(a,0);D=key/S;gap=1/S;cc=he.cc
    def run(iters,prec):
        errs=[];secs=[];lv=None
        for _ in range(a.reps):
            c=cc.Encrypt(he.kp.publicKey,cc.MakeCKKSPackedPlaintext([float(x) for x in D],1,a.depth-2))
            t=time.time();b=cc.EvalBootstrap(c) if iters==1 else cc.EvalBootstrap(c,iters,prec)
            secs.append(time.time()-t);lv=he.rem(b)
            try:errs.append(abs(he.dec(b)-D).max())
            except RuntimeError:print(f"iters {iters} prec {prec}: decryption failed (error too high)",flush=True);return
        e=max(errs)
        print(f"iters {iters} prec {prec if iters>1 else '-':>2}  err max {e:.1e} (-log2 {-np.log2(e):.1f} bits)  "
              f"err/gap {e/gap:.1e}  levels left {lv}  {np.mean(secs):.1f}s  RSS {rss():.2f} GB",flush=True)
    print(f"min gap {gap:.2e}, reps {a.reps}",flush=True)
    run(1,0)
    for q in a.precs:run(2,q)

if __name__=="__main__":main()
