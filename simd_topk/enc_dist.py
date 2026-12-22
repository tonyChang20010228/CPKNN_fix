"""Encrypted distance + SIMD bitonic top-K_out filter (uses HE / layer from simd_topk.py unchanged).
Input: 64 encrypted feature columns (one ciphertext per feature, slot j = point j) and 64 encrypted query features
(replicated in every slot). Nothing is decrypted between these inputs and the filter output.
  key_j/S = sum_f (c*X_jf - c*q_f)^2 + j/S,   c^2 = N/S   (S, N, dummies as in simd_topk.make_key)
The scale c is applied before encryption, so the distance costs 1 level, +1 for the public mask that clears dummy
slots (dummies then get the public bound). Column/query pairs are encrypted one feature at a time to save memory;
encryption time is reported separately from the homomorphic distance time.
  python3 enc_dist.py plain                                          design check, all 500 queries, no OpenFHE
  python3 enc_dist.py dist --queries 0 1 2                           distance only, error against the exact key
  python3 enc_dist.py run  --queries 0 --clean --onehot --prec 18    distance + full filter -> out/results_encdist.csv
Decryption is only used for checking and is never fed back."""
import argparse,csv,os,time
import numpy as np
import simd_topk as T

BOUND=64*256

def parts(n,qi):
    X,y,Q,_=T.load();X=X[:n];m=len(X);S=(BOUND+1)*n/0.9;c=np.sqrt(n/S)
    P=np.zeros((n,64));P[:m]=X
    valid=(np.arange(n)<m).astype(float);off=np.arange(n)/S+(1-valid)*BOUND*n/S     # public: index + dummy bound
    return P*c,Q[qi]*c,valid,off,S

def cmd_plain(a):
    _,_,Q,_=T.load();worst=0;same=0
    for qi in range(len(Q)):
        P,q,valid,off,S=parts(a.n,qi);key,S0,_=T.instance(a,qi);assert S==S0
        d=((P-q)**2).sum(1)*valid+off;worst=max(worst,abs(d-key/S).max());same+=np.array_equal(np.rint(d*S).astype(np.int64),key)
    print(f"plain: {same}/{len(Q)} queries give the same integer keys; max |d - key/S| {worst:.1e}; max |c*(x-q)| {16*np.sqrt(a.n/S):.4f}; min gap {1/S:.2e}")

def enc_distance(he,a,qi):
    P,q,valid,off,S=parts(a.n,qi);cc=he.cc;acc=None;te=td=0.
    for f in range(64):
        t=time.time();x=he.enc(P[:,f]);y=he.enc(np.full(a.n,q[f]));te+=time.time()-t
        t=time.time();d=cc.EvalSub(x,y);d=cc.EvalMult(d,d);acc=d if acc is None else cc.EvalAdd(acc,d);td+=time.time()-t
    t=time.time();D=cc.EvalAdd(cc.EvalMult(acc,he.pt(valid)),he.pt(off));td+=time.time()-t
    return D,te,td

def cmd_dist(a):
    he=T.HE(a,{1})
    for qi in a.queries:
        key,S,_=T.instance(a,qi);D,te,td=enc_distance(he,a,qi);e=abs(he.dec(D)-key/S)
        print(f"q{qi} distance err max {e.max():.1e} ({e.max()*S:.1e} gap) levels left {he.rem(D)}  encrypt {te:.1f}s  homomorphic {td:.1f}s  RSS {T.rss():.2f} GB",flush=True)

def traced(he,slot,fn):
    """run fn() while logging every bootstrap / f3 (value at `slot`, error over all slots); results are not changed"""
    boot,f3=he.boot,he.f3
    def dec(c):
        try:return he.dec(c)
        except RuntimeError:return None
    def log(name,x,y,ref):
        if x is None or y is None:print(f"    trace {name}: decryption failed",flush=True);return
        e=abs(y-ref(x));j=int(e.argmax())
        print(f"    trace {name:4s} slot {slot}: {x[slot]:+.6e} -> {y[slot]:+.6e}  err slot {e[slot]:.1e} max {e[j]:.1e} (slot {j}, in {x[j]:+.3e})  max|in| {abs(x).max():.9f}",flush=True)
    def b(c):x=dec(c);r=boot(c);log("boot",x,dec(r),lambda v:v);return r
    def g(c):x=dec(c);r=f3(c);log("f3",x,dec(r),lambda v:v*(35-35*v**2+21*v**4-5*v**6)/16);return r
    he.boot,he.f3=b,g
    try:return fn()
    finally:del he.boot,he.f3

def cmd_run(a):
    os.makedirs("out",exist_ok=True);K=a.kout[0];sch=T.schedule(a.n,K);he=T.HE(a,{l[0] for l in sch});_,y,_,_=T.load();y=y[:a.n]
    for qi in a.queries:
        key,S,Ys=T.instance(a,qi);D=key/S;gap=1/S
        eD,te,td=enc_distance(he,a,qi);ed=abs(he.dec(eD)-D).max();left=he.rem(eD)
        print(f"q{qi} distance err {ed:.1e} levels left {left} encrypt {te:.1f}s homomorphic {td:.1f}s",flush=True)
        eY=[he.enc(v) for v in Ys];he.boots=0;he.tboot=0;tot=0;bad=0                # bad = first layer with a wrong swap
        for n,l in enumerate(sch):
            t=time.time()
            eD,eY=traced(he,a.trace[1],lambda:he.layer(eD,eY,l)) if a.trace and n+1==a.trace[0] else he.layer(eD,eY,l)
            dt=time.time()-t;tot+=dt;D,Ys=T.check(D,Ys,l)
            e=abs(he.dec(eD)-D);eYm=max(abs(he.dec(c)-v).max() for c,v in zip(eY,Ys))
            print(f"q{qi} K{K} layer {n+1}/{len(sch)} {l[3]} h={l[0]} {dt:.1f}s boots {he.boots} errD {e.max():.1e} errY {eYm:.1e}",flush=True)
            if not bad and (e.max()>gap/2 or eYm>0.1):
                bad=n+1;w=np.where(e>gap/2)[0][:8];print("  WRONG SWAP at slots",w,"expected dist",np.rint(D[w]*S).astype(int)//a.n,"idx",np.rint(D[w]*S).astype(int)%a.n,flush=True)
        r=he.dec(eD);got=np.rint(r[:K]*S).astype(np.int64);ok=set(got)==set(np.sort(key)[:K])
        row=dict(query=qi,N=a.n,Kout=K,layers=len(sch),ring=he.ring,secure=a.secure,onehot=a.onehot,prec=a.prec,clean=a.clean,correct=bool(ok))
        if a.onehot:                                                                  # label of slot i must belong to the key in slot i
            L=np.array([he.dec(c)[:K] for c in eY]);row["labels_ok"]=bool(ok and all(L[:,i].argmax()==(y[g%a.n]) for i,g in enumerate(got)))
        row.update(first_wrong_layer=bad,err_input=f"{ed:.2e}",err_dist=f"{abs(r-D).max():.2e}",err_label=f"{eYm:.2e}",min_gap=f"{gap:.2e}",
                   enc_seconds=round(te,1),dist_seconds=round(td,1),filter_seconds=round(tot,1),boots=he.boots,rss_gb=round(T.rss(),2))
        f="out/results_encdist.csv"
        if a.fill!="const":row["fill"]=a.fill;f="out/results_encdist_fill.csv"          # extra column -> separate file
        new=not os.path.exists(f)
        with open(f,"a",newline="") as fh:
            w=csv.DictWriter(fh,row.keys());new and w.writeheader();w.writerow(row)
        print("RESULT",row,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["plain","dist","run"]);p.add_argument("--n",type=int,default=2048)
    p.add_argument("--kout",type=int,nargs=1,default=[8]);p.add_argument("--queries",type=int,nargs="+",default=[0])
    p.add_argument("--logring",type=int,default=13);p.add_argument("--secure",action="store_true");p.add_argument("--depth",type=int,default=36)
    p.add_argument("--scale",type=int,default=59);p.add_argument("--prec",type=int,default=18);p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    p.add_argument("--onehot",action="store_true");p.add_argument("--clean",action="store_true")
    p.add_argument("--fill",choices=["const","random"],default="const",help="filler of unused sign slots (see simd_topk.py)")
    p.add_argument("--trace",type=int,nargs=2,metavar=("LAYER","SLOT"),help="log the comparator steps of one layer (adds decryption time to that layer)")
    a=p.parse_args();{"plain":cmd_plain,"dist":cmd_dist,"run":cmd_run}[a.mode](a)
