"""SIMD bitonic top-K_out local filter for CP-kNN (OpenFHE CKKS).
  python3 simd_topk.py plain  --kout 8 16 32                 plaintext check, 500 queries, exact + soft comparator
  python3 simd_topk.py probe  --logring 13                   keys, bootstrapping precision/levels, ONE layer
  python3 simd_topk.py probe  --secure                       same with HEStd_128_classic (ring chosen by OpenFHE)
  python3 simd_topk.py run    --queries 0 1 2 --kout 8       full encrypted filter; appends to out/results.csv
  --clean      refresh the swap bit after sign (bootstrap + one f3) so D/labels keep their levels and are not
               bootstrapped every layer
  --fill random  fill unused sign slots with public random +-0.5 instead of 0.5; removes the common bootstrapping shift
               found by boot_fill.py (rows go to out/results_fill.csv)
  --layers L   run only the first L layers, per-layer errors only (diagnostic)
  rows with --clean or --prec != 18 go to out/results_v2.csv (extra columns prec, clean)
Decryption inside `run` is only used for checking and is never fed back (disable with --nocheck)."""
import argparse,csv,os,resource,time
import numpy as np
from sklearn.datasets import load_digits

IT=28                      # f3 compositions per comparison (3 levels each)

def load():
    X,y=load_digits(return_X_y=True);p=np.random.RandomState(0).permutation(len(X))
    X=X[p].astype(np.int64);y=y[p];return X[:1297],y[:1297],X[1297:],y[1297:]

def make_key(d,N,bound):
    """unique integer key = dist*N + index (tie-break), dummies use dist = bound; scaled into [0,0.9)"""
    k=np.full(N,bound,dtype=np.int64);k[:len(d)]=d
    return k*N+np.arange(N),(bound+1)*N/0.9

def schedule(N,K):
    """public list of layers (h, lo-mask, direction, kind). lo slot i is compared with slot i+h."""
    assert N&(N-1)==0 and K&(K-1)==0 and 1<=K<=N//2
    L=[];s=2
    while s<=K:                                   # Phase 1: sort K-blocks in alternating directions
        h=s//2
        while h>=1:
            lo=np.zeros(N);dr=np.ones(N)
            for i in range(N):
                if (i//h)%2==0:
                    up=(i//K)%2==0
                    if ((i%K)//s)%2==1:up=not up
                    lo[i]=1;dr[i]=1 if up else -1
            L.append((h,lo,dr,'sort'));h//=2
        s*=2
    g,q=1,N//K
    while q>1:                                    # Phase 2: keep the smaller half of each block pair
        lo=np.zeros(N)
        for p in range(q//2):lo[2*p*g*K:2*p*g*K+K]=1
        L.append((g*K,lo,np.ones(N),'elim'));q//=2;g*=2
        if q>1:
            h=K//2
            while h>=1:
                lo=np.zeros(N);dr=np.ones(N)
                for p in range(q):
                    for i in range(K):
                        if (i//h)%2==0:lo[p*g*K+i]=1;dr[p*g*K+i]=1 if p%2==0 else -1
                L.append((h,lo,dr,'merge'));h//=2
    return L                                      # answer = slots 0..K-1 (unsorted)

def plain_layer(D,Y,l,sgn=np.sign):
    """D,Y: (...,N). sgn=np.sign is the exact comparator"""
    h,lo,dr,_=l;i=np.where(lo>0)[0];df=D[...,i]-D[...,i+h];w=(1+dr[i]*sgn(df))/2
    D=D.copy();Y=Y.copy();dy=Y[...,i]-Y[...,i+h]
    D[...,i]-=w*df;D[...,i+h]+=w*df;Y[...,i]-=w*dy;Y[...,i+h]+=w*dy
    return D,Y

def soft(x):
    for _ in range(IT):x=x*(35-35*x**2+21*x**4-5*x**6)/16
    return x

def cmd_plain(a):
    X,y,Q,yq=load();N=a.n;bound=64*256
    d=((Q[:,None,:]-X[None])**2).sum(2)
    for K in a.kout:
        ks=[make_key(r,N,bound) for r in d];S=ks[0][1];key=np.array([k for k,_ in ks])
        Y0=np.zeros((len(Q),N));Y0[:,:len(y)]=(y+1)/16
        for name,f in(("exact",np.sign),(f"f3^{IT}",soft)):
            D,Y=key/S,Y0
            for l in schedule(N,K):D,Y=plain_layer(D,Y,l,f)
            got=np.sort(np.round(D[:,:K]*S).astype(np.int64),1);true=np.sort(key,1)[:,:K]
            ids=np.round(D[:,:K]*S).astype(np.int64)%N
            yerr=np.abs(Y[:,:K]-np.take_along_axis(Y0,ids,1)).max()
            print(f"N={N} Kout={K} layers={len(schedule(N,K))} {name:6s} top-Kout correct {(got==true).all(1).sum()}/{len(Q)}  max label err {yerr:.1e}",flush=True)

class HE:
    def __init__(s,a,hs):
        from openfhe import (CCParamsCKKSRNS,GenCryptoContext,PKESchemeFeature as F,SecurityLevel,ScalingTechnique,SecretKeyDist)
        s.N=a.n;s.depth=a.depth;s.prec=a.prec;s.clean=getattr(a,"clean",False);p=CCParamsCKKSRNS()
        # public filler of unused sign slots. "random" = +-0.5 with fixed public signs: mean ~0, so bootstrapping inside sign has no common shift
        s.fill=0.5*(np.random.default_rng(0).choice([-1.,1.],a.n) if getattr(a,"fill","const")=="random" else np.ones(a.n))
        p.SetMultiplicativeDepth(a.depth);p.SetScalingModSize(a.scale);p.SetFirstModSize(60);p.SetBatchSize(a.n)
        if a.secure:p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
        else:p.SetSecurityLevel(SecurityLevel.HEStd_NotSet);p.SetRingDim(1<<a.logring)
        p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO);p.SetSecretKeyDist(SecretKeyDist.UNIFORM_TERNARY)
        s.cc=GenCryptoContext(p);s.ring=s.cc.GetRingDimension();s.boots=0;s.tboot=0.
        print(f"ring 2^{int(np.log2(s.ring))} depth {a.depth} scale {a.scale} secure={a.secure}",flush=True)
        for f in(F.PKE,F.KEYSWITCH,F.LEVELEDSHE,F.ADVANCEDSHE,F.FHE):s.cc.Enable(f)
        t=time.time();s.cc.EvalBootstrapSetup(a.budget,[0,0],a.n);s.kp=s.cc.KeyGen();s.cc.EvalMultKeyGen(s.kp.secretKey)
        s.cc.EvalRotateKeyGen(s.kp.secretKey,[x for h in sorted(hs) for x in(h,-h)]);s.cc.EvalBootstrapKeyGen(s.kp.secretKey,a.n)
        print(f"keygen {time.time()-t:.1f}s RSS {rss():.2f} GB",flush=True)
    def pt(s,v):return s.cc.MakeCKKSPackedPlaintext([float(x) for x in v])
    def enc(s,v):return s.cc.Encrypt(s.kp.publicKey,s.pt(v))
    def dec(s,c):
        r=s.cc.Decrypt(c,s.kp.secretKey);r.SetLength(s.N);return np.array(r.GetRealPackedValue())
    def rem(s,c):return s.depth-c.GetLevel()-(c.GetNoiseScaleDeg()-1)
    def boot(s,c):
        t=time.time();r=s.cc.EvalBootstrap(c,2,s.prec);s.boots+=1;s.tboot+=time.time()-t
        if s.rem(r)<4:raise SystemExit(f"only {s.rem(r)} levels left after bootstrapping: raise --depth")
        return r
    def f3(s,x):
        m,add=s.cc.EvalMult,s.cc.EvalAdd
        x2=m(x,x);x4=m(x2,x2)
        return add(add(m(x,35/16),m(m(x,-35/16),x2)),m(add(m(x,21/16),m(m(x,-5/16),x2)),x4))
    def sign(s,x):
        for _ in range(IT):
            if s.rem(x)<4:x=s.boot(x)
            x=s.f3(x)
        return x
    def layer(s,D,Ys,l):
        """Ys: list of label ciphertexts, all moved with the same swap bit as the distance"""
        h,lo,dr,_=l;cc=s.cc;M=s.pt(lo);V=[D]+list(Ys)
        if s.clean:
            # --clean (same result in exact arithmetic, fewer bootstrappings of D/labels):
            #  * t uses the UNmasked difference (w already carries the lo mask), so D/labels lose 1 level per layer, not 2;
            #  * the swap bit is refreshed (bootstrap + one f3, which removes the bootstrapping error near +-1) whenever
            #    it would otherwise drag t=w*diff below the level of D/labels.
            V=[s.boot(v) if s.rem(v)<3 else v for v in V]
            df=[cc.EvalSub(v,cc.EvalRotate(v,h)) for v in V]
            g=s.sign(cc.EvalAdd(cc.EvalMult(df[0],M),s.pt(s.fill*(1-lo))))   # unused slots get 0.5 (or +-0.5), never 0
            if s.rem(g)<=min(s.rem(v) for v in V):g=s.f3(s.boot(g))
        else:
            V=[s.boot(v) if s.rem(v)<4 else v for v in V]
            df=[cc.EvalMult(cc.EvalSub(v,cc.EvalRotate(v,h)),M) for v in V]
            g=s.sign(cc.EvalAdd(df[0],s.pt(s.fill*(1-lo))))       # unused slots get 0.5 (or +-0.5), never 0
            if s.rem(g)<3:g=s.boot(g)
        w=cc.EvalAdd(cc.EvalMult(g,s.pt(0.5*lo*dr)),s.pt(0.5*lo));out=[]
        for v,f in zip(V,df):
            t=cc.EvalMult(f,w);out.append(cc.EvalAdd(cc.EvalSub(v,t),cc.EvalRotate(t,-h)))
        return out[0],out[1:]

def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6

def labels(y,N,onehot):
    if not onehot:
        v=np.zeros(N);v[:len(y)]=(y+1)/16;return [v]
    R=[]
    for c in range(10):
        v=np.zeros(N);v[:len(y)]=(y==c);R.append(v)
    return R

def instance(a,qi):
    X,y,Q,_=load();X,y=X[:min(a.n,len(X))],y[:min(a.n,len(y))]
    d=((X-Q[qi])**2).sum(1);key,S=make_key(d,a.n,64*256);return key,S,labels(y,a.n,a.onehot)

def check(D,Ys,l):
    h=None
    P=[plain_layer(D,Y,l) for Y in Ys];return P[0][0],[p[1] for p in P]

def cmd_probe(a):
    K=a.kout[0];sch=schedule(a.n,K);he=HE(a,{l[0] for l in sch});key,S,Ys=instance(a,0);D=key/S
    c=he.cc.Encrypt(he.kp.publicKey,he.cc.MakeCKKSPackedPlaintext([float(x) for x in D],1,a.depth-2))
    t=time.time();b=he.boot(c);print(f"bootstrap {time.time()-t:.1f}s levels left {he.rem(b)} err {abs(he.dec(b)-D).max():.1e} (must be well below min gap {1/S:.1e}) RSS {rss():.2f} GB",flush=True)
    eY=[he.cc.Encrypt(he.kp.publicKey,he.cc.MakeCKKSPackedPlaintext([float(x) for x in v],1,a.depth-2)) for v in Ys]
    l=sch[0];he.boots=0;he.tboot=0;t=time.time();eD,eY=he.layer(c,eY,l);dt=time.time()-t;D,Ys=check(D,Ys,l)
    print(f"steady-state layer {dt:.1f}s boots {he.boots} ({he.tboot:.1f}s) errD {abs(he.dec(eD)-D).max():.1e} errY {max(abs(he.dec(e)-v).max() for e,v in zip(eY,Ys)):.1e}")
    print(f"estimate for a full query: {len(sch)} layers x {dt:.0f}s = {len(sch)*dt/60:.0f} min")

def cmd_run(a):
    os.makedirs('out',exist_ok=True)
    for K in a.kout:
        sch=schedule(a.n,K);he=HE(a,{l[0] for l in sch})
        for qi in a.queries:
            key,S,Y0=instance(a,qi);D,Ys=key/S,Y0;eD=he.enc(D);eY=[he.enc(v) for v in Ys];he.boots=0;he.tboot=0;tot=0
            for n,l in enumerate(sch):
                if a.layers and n>=a.layers:break
                t=time.time();eD,eY=he.layer(eD,eY,l);dt=time.time()-t;tot+=dt;D,Ys=check(D,Ys,l);msg=""
                if not a.nocheck:msg=f"errD {abs(he.dec(eD)-D).max():.1e} errY {max(abs(he.dec(e)-v).max() for e,v in zip(eY,Ys)):.1e}"
                print(f"q{qi} K{K} layer {n+1}/{len(sch)} {l[3]} h={l[0]} {dt:.1f}s boots {he.boots} {msg}",flush=True)
            if a.layers and a.layers<len(sch):
                print(f"q{qi} K{K} stopped after {a.layers}/{len(sch)} layers (--layers): no correctness check, nothing written to csv",flush=True);continue
            r=he.dec(eD);got=np.round(r[:K]*S).astype(np.int64);ok=set(got)==set(np.sort(key)[:K])
            eD_=abs(r-D).max();eY_=max(abs(he.dec(e)-v).max() for e,v in zip(eY,Ys))
            row=dict(query=qi,N=a.n,Kout=K,layers=len(sch),ring=he.ring,depth=a.depth,scale=a.scale,secure=a.secure,onehot=a.onehot,correct=bool(ok),err_dist=f"{eD_:.2e}",err_label=f"{eY_:.2e}",min_gap=f"{1/S:.2e}",seconds=round(tot,1),boots=he.boots,boot_seconds=round(he.tboot,1),rss_gb=round(rss(),2),threads=os.environ.get("OMP_NUM_THREADS","default"))
            f='out/results.csv'
            if a.clean or a.prec!=18:row.update(prec=a.prec,clean=a.clean);f='out/results_v2.csv'   # extra columns -> separate file
            if a.fill!="const":row.update(prec=a.prec,clean=a.clean,fill=a.fill);f='out/results_fill.csv'
            new=not os.path.exists(f)
            with open(f,'a',newline='') as fh:
                w=csv.DictWriter(fh,row.keys());new and w.writeheader();w.writerow(row)
            print("RESULT",row,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["plain","probe","run"]);p.add_argument("--n",type=int,default=2048)
    p.add_argument("--kout",type=int,nargs="+",default=[8]);p.add_argument("--queries",type=int,nargs="+",default=[0])
    p.add_argument("--logring",type=int,default=13);p.add_argument("--secure",action="store_true")
    p.add_argument("--depth",type=int,default=36);p.add_argument("--scale",type=int,default=59);p.add_argument("--prec",type=int,default=18)
    p.add_argument("--budget",type=int,nargs=2,default=[3,3]);p.add_argument("--onehot",action="store_true");p.add_argument("--nocheck",action="store_true")
    p.add_argument("--clean",action="store_true",help="refresh the swap bit after sign (bootstrap + one f3) so D/labels are not bootstrapped every layer")
    p.add_argument("--fill",choices=["const","random"],default="const",help="filler of unused sign slots: 0.5 everywhere, or public random +-0.5")
    p.add_argument("--layers",type=int,default=0,help="run only the first L layers (diagnostic; no csv row)")
    a=p.parse_args();{"plain":cmd_plain,"probe":cmd_probe,"run":cmd_run}[a.mode](a)
