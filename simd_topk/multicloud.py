"""Multi-cloud CP-kNN prototype: per-cloud encrypted distance + SIMD bitonic top-K_out, PRE to the coordinator,
coordinator merge + full bitonic sort + encrypted one-hot vote, PRE to the querist.  (OpenFHE CKKS, PRE mode INDCPA:
OpenFHE's CKKS only supports INDCPA; the HRA modes exist for BGV only.)

  python3 multicloud.py plain --clouds 2 --k 5            design check over all 500 queries, no OpenFHE
  python3 multicloud.py run   --clouds 2 --k 5 --queries 0 1 2 --clean --onehot --fill random
                                                          encrypted, ring 2^13 (NOT 128-bit secure) unless --secure

Parties (one CryptoContext, one key pair each):
  cloud m      : holds its share of the database encrypted under pk_m (64 feature ciphertexts), the querist encrypts the
                 query features under pk_m. Distance + filter under sk_m's evaluation keys, then keeps ONLY slots
                 0..K_out-1 (public mask) and re-encrypts D and the 10 one-hot labels with rk_{m -> coordinator}.
  coordinator  : shifts cloud m's block to slots m*K_out.., adds, sorts the M*K_out candidates (full bitonic sort),
                 sums the first k one-hot labels, one-hot ArgMax (ties -> lowest class), re-encrypts with
                 rk_{coordinator -> querist}.
  querist      : decrypts the one-hot class vector.
Keys use GLOBAL indices: key = dist * NG + global index, NG = 2048, so the min gap 1/S and the f3^28 comparator are
the same as in the single-cloud runs. Every party uses the cloud's slot count; the coordinator's masks are padded
with zeros so unused sign slots still get the public filler. Decryption is only used for checking."""
import argparse,csv,os,time
import numpy as np
import simd_topk as T

C,NG,BOUND=10,2048,64*256
S=(BOUND+1)*NG/0.9                       # same scale as simd_topk.make_key with N = 2048

def p2(n):return 1<<(n-1).bit_length()

def split(M):
    """public random split of the 1297 database records (global ids) over M clouds"""
    X,y,Q,yq=T.load();perm=np.random.default_rng(0).permutation(len(X));parts=[np.sort(p) for p in np.array_split(perm,M)]
    return X,y,Q,yq,parts

def cloud_keys(d,gid,n):
    """integer keys of one cloud: real = dist*NG + global id; dummies = BOUND*NG + unused ids >= 1297"""
    k=np.empty(n,dtype=np.int64);k[:len(d)]=d*NG+gid;k[len(d):]=BOUND*NG+1297+np.arange(n-len(d));return k

def full_sort(n,N):
    """public layers of a full ascending bitonic sort of slots 0..n-1, masks padded to N slots"""
    L=[];s=2
    while s<=n:
        h=s//2
        while h>=1:
            lo=np.zeros(N);dr=np.ones(N)
            for i in range(n):
                if (i//h)%2==0:lo[i]=1;dr[i]=1 if (i//s)%2==0 else -1
            L.append((h,lo,dr,'sort'));h//=2
        s*=2
    return L

def pads(m):
    """m DISTINCT values in [0.91,0.95] for empty coordinator slots, above every key. Before 2026-12-24 all were 0.95: pairs of
    empty slots then gave the comparator the input 0 and the 128-bit Letter run stopped decrypting (see README.md)."""
    return np.linspace(0.91,0.95,m)

def vote_it(k):
    """f3 compositions for the vote comparator: inputs are +-(0.5..k+0.5)/(k+1); smallest t with 1-f3^t(min) < 1e-12"""
    x,t=0.5/(k+1),0
    while 1-x>1e-12:x=x*(35-35*x**2+21*x**4-5*x**6)/16;t+=1
    return t

def argmax_plain(V,k,sgn):
    """V: (..., C) votes. Same algebra as the encrypted ArgMax (rotations of the vote block)."""
    sig=k+1;out=np.ones(V.shape)
    for s in range(1,C):
        r=np.roll(V,-s,axis=-1);off=np.where(np.arange(C)+s<C,0.5,-0.5)
        out=out*(0.5+0.5*sgn((V-r+off)/sig))
    return out

def cmd_plain(a):
    X,y,Q,yq,parts=split(a.clouds);n=p2(max(len(p) for p in parts));K=a.kout;nc=p2(a.clouds*K);it=vote_it(a.k)
    def soft(x):
        for _ in range(it):x=x*(35-35*x**2+21*x**4-5*x**6)/16
        return x
    d=((Q[:,None,:]-X[None])**2).sum(2);exact_keys=d*NG+np.arange(len(X))
    for name,f,g in(("exact",np.sign,np.sign),(f"f3^{T.IT} / f3^{it}",T.soft,soft)):
        cand=[];lab=[]
        for p in parts:
            key=np.array([cloud_keys(r[p],p,n) for r in d]);Y=np.zeros((len(Q),n,C));Y[:,:len(p)]=np.eye(C)[y[p]]
            D=key/S;Yt=np.moveaxis(Y,2,0)
            for l in T.schedule(n,K):
                D2,_=T.plain_layer(D,Yt[0],l,f);Yt=np.stack([T.plain_layer(D,Yc,l,f)[1] for Yc in Yt]);D=D2
            cand.append(D[:,:K]);lab.append(Yt[:,:,:K])
        D=np.zeros((len(Q),nc));D[:,:a.clouds*K]=np.concatenate(cand,1);D[:,a.clouds*K:]=pads(nc-a.clouds*K)   # empty slots: above every key
        Yt=np.zeros((C,len(Q),nc));Yt[:,:,:a.clouds*K]=np.concatenate(lab,2)
        for l in full_sort(nc,nc):
            D2,_=T.plain_layer(D,Yt[0],l,f);Yt=np.stack([T.plain_layer(D,Yc,l,f)[1] for Yc in Yt]);D=D2
        got=np.rint(D[:,:a.k]*S).astype(np.int64);true=np.sort(exact_keys,1)[:,:a.k].astype(np.int64)
        V=Yt[:,:,:a.k].sum(2).T;out=argmax_plain(V,a.k,g);pred=out.argmax(1)
        tv=np.stack([(y[np.argsort(exact_keys,1)[:,:a.k]]==c).sum(1) for c in range(C)],1);tp=tv.argmax(1)
        print(f"{name:14s} clouds={a.clouds} cloud N={n} layers={len(T.schedule(n,K))} coord n={nc} layers={len(full_sort(nc,nc))} "
              f"k={a.k}: global top-k keys exact {(got==true).all(1).sum()}/{len(Q)}, vote = exact kNN {(pred==tp).sum()}/{len(Q)}, "
              f"accuracy {100*(pred==yq).mean():.2f}% (exact kNN {100*(tp==yq).mean():.2f}%), max |onehot - e| {abs(out-np.eye(C)[pred]).max():.1e}",flush=True)

class Party(T.HE):
    """one key pair inside a shared CryptoContext; reuses HE.layer / sign / boot unchanged"""
    def __init__(s,cc,a,N,rots,name):
        s.cc=cc;s.N=N;s.depth=a.depth;s.prec=a.prec;s.clean=a.clean;s.boots=0;s.tboot=0.;s.name=name;s.ring=cc.GetRingDimension()
        s.fill=0.5*(np.random.default_rng(0).choice([-1.,1.],N) if a.fill=="random" else np.ones(N))
        t=time.time();s.kp=cc.KeyGen();cc.EvalMultKeyGen(s.kp.secretKey)
        if rots:cc.EvalRotateKeyGen(s.kp.secretKey,sorted(rots))
        cc.EvalBootstrapKeyGen(s.kp.secretKey,N);s.keygen=time.time()-t
        print(f"{name}: keygen {s.keygen:.1f}s RSS {T.rss():.2f} GB",flush=True)

def context(a,N):
    from openfhe import (CCParamsCKKSRNS,GenCryptoContext,PKESchemeFeature as F,SecurityLevel,ScalingTechnique,SecretKeyDist,ProxyReEncryptionMode)
    p=CCParamsCKKSRNS();p.SetMultiplicativeDepth(a.depth);p.SetScalingModSize(a.scale);p.SetFirstModSize(60);p.SetBatchSize(N)
    if a.secure:p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    else:p.SetSecurityLevel(SecurityLevel.HEStd_NotSet);p.SetRingDim(1<<a.logring)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO);p.SetSecretKeyDist(SecretKeyDist.UNIFORM_TERNARY);p.SetPREMode(ProxyReEncryptionMode.INDCPA)
    cc=GenCryptoContext(p)
    for f in(F.PKE,F.KEYSWITCH,F.LEVELEDSHE,F.ADVANCEDSHE,F.FHE,F.PRE):cc.Enable(f)
    cc.EvalBootstrapSetup(a.budget,[0,0],N)
    print(f"ring 2^{int(np.log2(cc.GetRingDimension()))} slots {N} depth {a.depth} scale {a.scale} secure={a.secure} PRE=INDCPA",flush=True)
    return cc

def cmd_run(a):
    os.makedirs("out",exist_ok=True);X,y,Q,yq,parts=split(a.clouds);M=a.clouds;K=a.kout;n=p2(max(len(p) for p in parts))
    nc=p2(M*K);assert nc<=n;sch=T.schedule(n,K);cs=full_sort(nc,n);it=vote_it(a.k);cc=context(a,n)
    clouds=[Party(cc,a,n,{x for l in sch for x in(l[0],-l[0])},f"cloud{m}") for m in range(M)]
    coord=Party(cc,a,n,{x for l in cs for x in(l[0],-l[0])}|{-K*m for m in range(1,M)}|{1,2,4,8,16,32}|set(range(1,C))|{-c for c in range(1,C+1)},"coordinator")
    querist=Party(cc,a,n,set(),"querist")
    t=time.time();rk=[cc.ReKeyGen(c.kp.secretKey,coord.kp.publicKey) for c in clouds];rkq=cc.ReKeyGen(coord.kp.secretKey,querist.kp.publicKey)
    print(f"ReKeyGen x{M+1} {time.time()-t:.1f}s RSS {T.rss():.2f} GB",flush=True)
    for qi in a.queries:
        d=((X-Q[qi])**2).sum(1);row=dict(query=qi,clouds=M,k=a.k,Kout=K,cloud_N=n,ring=cc.GetRingDimension(),secure=a.secure,prec=a.prec,fill=a.fill)
        cand=[];stat=[]
        for m,(c,p) in enumerate(zip(clouds,parts)):
            # ---- cloud m: encrypted distance (columns and query under pk_m), filter, keep K slots, PRE
            key=cloud_keys(d[p],p,n);cfac=np.sqrt(NG/S);P=np.zeros((n,64));P[:len(p)]=X[p]*cfac
            valid=(np.arange(n)<len(p)).astype(float);off=(np.where(valid>0,np.r_[p,np.zeros(n-len(p))],1297+np.arange(n)-len(p))+(1-valid)*BOUND*NG)/S
            te=td=0.;acc=None
            for f in range(64):
                t=time.time();xc=c.enc(P[:,f]);qc=c.enc(np.full(n,Q[qi][f]*cfac));te+=time.time()-t
                t=time.time();df=cc.EvalSub(xc,qc);df=cc.EvalMult(df,df);acc=df if acc is None else cc.EvalAdd(acc,df);td+=time.time()-t
            t=time.time();eD=cc.EvalAdd(cc.EvalMult(acc,c.pt(valid)),c.pt(off));td+=time.time()-t
            Dp=key/S;ed=abs(c.dec(eD)-Dp).max()
            Yp=[np.r_[(y[p]==cl).astype(float),np.zeros(n-len(p))] for cl in range(C)];eY=[c.enc(v) for v in Yp]
            c.boots=0;t=time.time();bad=0
            for i,l in enumerate(sch):
                eD,eY=c.layer(eD,eY,l);Dp,Yp=T.check(Dp,Yp,l)
                if a.check:
                    e=abs(c.dec(eD)-Dp).max()
                    if not bad and e>0.5/S:bad=i+1;print(f"  q{qi} cloud{m} WRONG at layer {i+1}: errD {e:.1e}",flush=True)
            tf=time.time()-t;keep=c.pt(np.r_[np.ones(K),np.zeros(n-K)])
            t=time.time();out=[cc.EvalMult(v,keep) for v in [eD]+eY];tm=time.time()-t
            t=time.time();out=[cc.ReEncrypt(v,rk[m]) for v in out];tr=time.time()-t
            got=np.rint(coord.dec(out[0])[:K]*S).astype(np.int64);okc=set(got)==set(np.sort(key)[:K])
            print(f"q{qi} cloud{m}: n={len(p)}/{n} dist err {ed:.1e} encrypt {te:.1f}s dist {td:.1f}s filter {tf:.1f}s ({len(sch)} layers, {c.boots} boots) "
                  f"mask {tm:.2f}s PRE {tr:.2f}s top-{K} ok={okc} first_wrong_layer={bad}",flush=True)
            cand.append((out,np.sort(key)[:K]));stat.append(dict(filter=tf,boots=c.boots,ok=okc,bad=bad,enc=te,dist=td,pre=tr))
        # ---- coordinator: merge, full sort, vote, ArgMax, PRE to querist
        o=coord;o.boots=0;t0=time.time()
        V=[None]*(1+C)
        for m,(out,_) in enumerate(cand):
            for j,v in enumerate(out):
                v=v if m==0 else cc.EvalRotate(v,-K*m);V[j]=v if V[j] is None else cc.EvalAdd(V[j],v)
        pad=np.r_[np.zeros(M*K),pads(nc-M*K),np.zeros(n-nc)]                  # empty candidate slots: above every key
        eD=cc.EvalAdd(V[0],o.pt(pad)) if nc>M*K else V[0];eY=V[1:]
        t=time.time()
        for l in cs:eD,eY=o.layer(eD,eY,l)
        tsort=time.time()-t
        r=o.dec(eD);got=np.rint(r[:a.k]*S).astype(np.int64);true=np.sort(d*NG+np.arange(len(X)))[:a.k].astype(np.int64)
        okk=np.array_equal(np.sort(got),true)
        t=time.time();mk=o.pt(np.r_[np.ones(a.k),np.zeros(n-a.k)]);e0=o.pt(np.r_[1.,np.zeros(n-1)]);votes=None
        for cl,v in enumerate(eY):
            if o.rem(v)<3:v=o.boot(v)                                          # two masks follow; the sum must still have a level left
            v=cc.EvalMult(v,mk);s_=1
            while s_<nc:v=cc.EvalAdd(v,cc.EvalRotate(v,s_));s_*=2
            v=cc.EvalMult(v,e0);v=v if cl==0 else cc.EvalRotate(v,-cl);votes=v if votes is None else cc.EvalAdd(votes,v)
        if o.rem(votes)<4:votes=o.boot(votes)
        u=cc.EvalAdd(votes,cc.EvalRotate(votes,-C));sig=a.k+1;mC=np.r_[np.ones(C),np.zeros(n-C)];prod=[]
        for s_ in range(1,C):
            offs=np.r_[np.where(np.arange(C)+s_<C,0.5,-0.5),np.zeros(n-C)]
            x=cc.EvalSub(votes,cc.EvalRotate(u,s_));x=cc.EvalAdd(cc.EvalMult(cc.EvalAdd(x,o.pt(offs)),o.pt(mC/sig)),o.pt(-0.5*(1-mC)))
            for _ in range(it):
                if o.rem(x)<4:x=o.boot(x)
                x=o.f3(x)
            prod.append(cc.EvalAdd(cc.EvalMult(x,0.5),0.5))
        while len(prod)>1:
            prod=[o.boot(z) if o.rem(z)<2 else z for z in prod]
            prod=[cc.EvalMult(prod[i],prod[i+1]) if i+1<len(prod) else prod[i] for i in range(0,len(prod),2)]
        tvote=time.time()-t;t=time.time();res=cc.ReEncrypt(prod[0],rkq);tpre=time.time()-t;tco=time.time()-t0
        # ---- querist
        oh=querist.dec(res)[:C];pred=int(oh.argmax())
        tv=np.array([(y[np.argsort(d*NG+np.arange(len(X)))[:a.k]]==cl).sum() for cl in range(C)]);tp=int(tv.argmax())
        vdec=o.dec(votes)[:C]
        print(f"q{qi} coordinator: sort {tsort:.1f}s ({len(cs)} layers) vote+argmax {tvote:.1f}s ({it} f3/compare) PRE {tpre:.2f}s boots {o.boots} "
              f"global top-{a.k} ok={okk} votes {np.round(vdec,3).tolist()} (exact {tv.tolist()}) onehot err {abs(oh-np.eye(C)[pred]).max():.1e}",flush=True)
        row.update(cloud_ok=all(s_["ok"] for s_ in stat),cloud_first_wrong=max(s_["bad"] for s_ in stat),global_topk_ok=okk,pred=pred,exact_knn=tp,truth=int(yq[qi]),
                   vote_ok=pred==tp,onehot_err=f"{abs(oh-np.eye(C)[pred]).max():.2e}",cloud_filter_s=";".join(f"{s_['filter']:.1f}" for s_ in stat),
                   cloud_boots=";".join(str(s_["boots"]) for s_ in stat),cloud_pre_s=";".join(f"{s_['pre']:.2f}" for s_ in stat),
                   coord_sort_s=round(tsort,1),coord_vote_s=round(tvote,1),coord_pre_s=round(tpre,2),coord_boots=o.boots,coord_total_s=round(tco,1),rss_gb=round(T.rss(),2))
        f="out/results_multicloud.csv";new=not os.path.exists(f)
        with open(f,"a",newline="") as fh:
            w=csv.DictWriter(fh,row.keys());new and w.writeheader();w.writerow(row)
        print("RESULT",row,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["plain","run"]);p.add_argument("--clouds",type=int,default=2);p.add_argument("--k",type=int,default=5)
    p.add_argument("--kout",type=int,default=8);p.add_argument("--queries",type=int,nargs="+",default=[0])
    p.add_argument("--logring",type=int,default=13);p.add_argument("--secure",action="store_true");p.add_argument("--depth",type=int,default=36)
    p.add_argument("--scale",type=int,default=59);p.add_argument("--prec",type=int,default=18);p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    p.add_argument("--onehot",action="store_true",help="(always one-hot here; accepted for symmetry)");p.add_argument("--clean",action="store_true")
    p.add_argument("--fill",choices=["const","random"],default="const");p.add_argument("--check",action="store_true",help="decrypt after every cloud layer (checking only)")
    a=p.parse_args();{"plain":cmd_plain,"run":cmd_run}[a.mode](a)
