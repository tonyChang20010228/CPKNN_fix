"""multicloud_split.py generalised with --data letter | isolet | digits (2026-12-23); multicloud_split.py itself is unchanged.
Rows go to out/results_multicloud_split_data.csv. --nrec truncates the database (smoke tests only). `pick` is digits-only: use the original.

Multi-cloud CP-kNN with every party in its own process and all ciphertexts exchanged through files, so that only one
party's bootstrapping keys are in memory at a time (needed for 128-bit on a 32 GB machine). Same circuit as multicloud.py
(HE.layer / full_sort / vote are the same algebra); the coordinator sorts once and can vote for several k.
  python3 multicloud_split.py run --clouds 2 --k 3 5 7 --queries 0 --clean --fill random [--secure --prec 17] --dir DIR
  python3 multicloud_split.py run ... --stage cloud --party 0            one stage only (`run` without --stage does all, in order)
Stages (one process each):
  keys     Key Manager: key pairs of all parties + re-encryption keys. Written once per --dir.
  query    querist: encrypts the 64 query features under every cloud's public key          (64 files per cloud)
  cloud m  reads the query ciphertexts, encrypted distance + top-K_out filter, mask, PRE   (11 files to the coordinator)
  coord    merge, full sort, one-hot vote + ArgMax for every k, PRE to the querist         (1 file per k)
  final    querist: decrypts the class vectors, compares with plaintext kNN, writes out/results_multicloud_split.csv
Two options added 2026-12-26 (default off; rows with either go to out/results_multicloud_split_v2.csv):
  --packed-query  the query is ONE ciphertext per cloud (one per n features) instead of one per feature. It is encrypted
                  with only the levels it needs, and the cloud splits it: one rotation per split, no extra keys (expand).
  --merge         the coordinator merges the clouds' blocks, which arrive bitonic, instead of sorting all candidates from
                  scratch (coordinator_schedule); also bootstraps the votes once before the C-1 comparisons.
  --dist-only     stage cloud stops after the encrypted distances: no bootstrapping keys, no filter, prints one line.
SIMPLIFICATION: evaluation / rotation / bootstrapping keys (~30 GB per party at 128-bit) are generated inside the party's
process from its secret key instead of being sent by the Key Manager as files. The secret key is otherwise only used to
check results; no decrypted value is fed back. A cloud saves its state every --ckpt layers and resumes from it."""
import argparse,csv,glob,json,os,subprocess,sys,time
from types import SimpleNamespace as NS
import numpy as np
import simd_topk as T, multicloud_data as MC
from multicloud_data import p2

def query_vector(v,n):
    """slots of one query ciphertext: the features v in slots 0,1,.. of a block of P = p2(len(v)) slots, block repeated"""
    P=p2(len(v));return np.tile(np.r_[v,np.zeros(P-len(v))],n//P)

def query_levels(count):
    """levels such a ciphertext needs: log2 P for expand, 2 for the distance, 1 because the first layer bootstraps the distances"""
    return p2(count).bit_length()-1+3

def expand(c,ct,count,leaf):
    """calls leaf(f, ciphertext with feature f in every slot) for f = 0..count-1 in this order. Each step splits one ciphertext
    into the lower and upper half of its period P: r = rot(x,P/2), left = r + lower*(x-r), right = x + r - left. Rotations by
    powers of two only, for which the filter has keys anyway. Depth first: at most log2 P + 1 ciphertexts wait in memory."""
    cc=c.cc;lower={};todo=[(ct,p2(count),0,count)]
    while todo:
        x,P,f,m=todo.pop();h=P//2
        if P==1:leaf(f,x);continue
        if P not in lower:lower[P]=cc.MakeCKKSPackedPlaintext([float(s%P<h) for s in range(c.N)],1,x.GetLevel()+x.GetNoiseScaleDeg()-1)
        r=cc.EvalRotate(x,h);left=cc.EvalAdd(r,cc.EvalMult(cc.EvalSub(x,r),lower[P]))
        if m>h:todo.append((cc.EvalSub(cc.EvalAdd(x,r),left),h,f+h,m-h))
        todo.append((left,h,f,min(m,h)))

def coordinator_schedule(n,K,N):
    """layers for slots 0..n-1 holding n/K bitonic blocks (outputs of T.schedule, or ascending empty slots): continues the local
    filter at its first merge, then sorts the last block. Afterwards slots 0..K-1 hold the K smallest keys in ascending order."""
    r=K.bit_length()-1;L=T.schedule(n,K)[r*(r-1)//2:] if n>K else []
    for i in range(r):h=K>>(i+1);L.append((h,np.r_[(np.arange(K)//h)%2==0,np.zeros(n-K)].astype(float),np.ones(n),"merge"))
    return [(h,np.r_[lo,np.zeros(N-n)],np.r_[dr,np.ones(N-n)],kind) for h,lo,dr,kind in L]

def ctx(a,N,boot):
    import openfhe as o
    p=o.CCParamsCKKSRNS();p.SetMultiplicativeDepth(a.depth);p.SetScalingModSize(a.scale);p.SetFirstModSize(60);p.SetBatchSize(N)
    if a.secure:p.SetSecurityLevel(o.SecurityLevel.HEStd_128_classic)
    else:p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet);p.SetRingDim(1<<a.logring)
    p.SetScalingTechnique(o.ScalingTechnique.FLEXIBLEAUTO);p.SetSecretKeyDist(o.SecretKeyDist.UNIFORM_TERNARY)
    p.SetPREMode(o.ProxyReEncryptionMode.INDCPA);cc=o.GenCryptoContext(p);F=o.PKESchemeFeature
    for f in(F.PKE,F.KEYSWITCH,F.LEVELEDSHE,F.ADVANCEDSHE,F.FHE,F.PRE):cc.Enable(f)
    if boot:cc.EvalBootstrapSetup(a.budget,[0,0],N)
    print(f"ring 2^{int(np.log2(cc.GetRingDimension()))} slots {N} depth {a.depth} scale {a.scale} secure={a.secure} prec={a.prec} PRE=INDCPA",flush=True)
    return cc

def put(path,x):
    import openfhe as o
    if not o.SerializeToFile(path+".tmp",x,o.BINARY):raise SystemExit("cannot write "+path)
    os.replace(path+".tmp",path);return os.path.getsize(path)
def get(path,kind="Ciphertext"):
    import openfhe as o
    x,ok=getattr(o,"Deserialize"+kind)(path,o.BINARY)
    if not ok:raise SystemExit("cannot read "+path)
    return x

class Party(T.HE):
    def __init__(s,a,cc,N,name,rots=None,boot=True):
        s.cc=cc;s.N=N;s.depth=a.depth;s.prec=a.prec;s.clean=a.clean;s.boots=0;s.tboot=0.;s.name=name;s.ring=cc.GetRingDimension()
        s.fill=0.5*(np.random.default_rng(0).choice([-1.,1.],N) if a.fill=="random" else np.ones(N))
        s.kp=NS(publicKey=get(f"{a.dir}/{name}.pk","PublicKey"),secretKey=get(f"{a.dir}/{name}.sk","PrivateKey"))
        if rots is not None:
            t=time.time();cc.EvalMultKeyGen(s.kp.secretKey);cc.EvalRotateKeyGen(s.kp.secretKey,sorted(rots))
            if boot:cc.EvalBootstrapKeyGen(s.kp.secretKey,N)
            print(f"{name}: evaluation keys {time.time()-t:.1f}s RSS {T.rss():.2f} GB",flush=True)

    def load(s,path):
        """read a ciphertext and add a fresh encryption of 0: same value, but the result uses this process' own parameter objects.
        Without it every later operation on a ciphertext read from a file was about 4 times slower (measured at ring 2^13)."""
        x=get(path);z=s.cc.Encrypt(s.kp.publicKey,s.cc.MakeCKKSPackedPlaintext([0.]*s.N,1,x.GetLevel()));return s.cc.EvalAdd(z,x)

def setup(a):
    X,y,Q,yq,parts=MC.split(a.clouds);n=p2(max(len(p) for p in parts));nc=p2(a.clouds*a.kout);assert nc<=n and max(a.k)<=a.kout
    return X,y,Q,yq,parts,n,nc

def st_keys(a):
    *_,n,_=setup(a);os.makedirs(a.dir,mode=0o700,exist_ok=True)
    tag=dict(data=a.data,nrec=a.nrec,clouds=a.clouds,n=n,secure=a.secure,logring=None if a.secure else a.logring,depth=a.depth,scale=a.scale);f=a.dir+"/setting.json"
    if os.path.exists(f):
        assert json.load(open(f))==tag,"--dir holds keys of another setting";print("keys: reused",flush=True);return
    cc=ctx(a,n,False);names=[f"cloud{m}" for m in range(a.clouds)]+["coordinator","querist"];kp={x:cc.KeyGen() for x in names}
    for x in names:put(f"{a.dir}/{x}.pk",kp[x].publicKey);put(f"{a.dir}/{x}.sk",kp[x].secretKey)
    for x in names[:-1]:
        z=put(f"{a.dir}/{x}.rk",cc.ReKeyGen(kp[x].secretKey,kp["coordinator" if x!="coordinator" else "querist"].publicKey))
    json.dump(tag,open(f,"w"));print(f"keys: {len(names)} parties, re-encryption key {z/1e6:.1f} MB",flush=True)

def st_query(a,qi):
    X,y,Q,yq,parts,n,_=setup(a);cc=ctx(a,n,False);t=time.time();z=0
    for m in (range(a.clouds) if a.party is None else [a.party]):
        P=Party(a,cc,n,f"cloud{m}");tc=time.time();zc=z
        if a.packed_query:
            for f in range(0,NF,n):
                v=Q[qi][f:f+n]*np.sqrt(NG/S);z+=put(f"{a.dir}/q{qi}_c{m}_f{f}.ct",cc.Encrypt(P.kp.publicKey,cc.MakeCKKSPackedPlaintext(query_vector(v,n).tolist(),1,a.depth-query_levels(len(v)))))
        else:
            for f in range(NF):z+=put(f"{a.dir}/q{qi}_c{m}_f{f}.ct",P.enc(np.full(n,Q[qi][f]*np.sqrt(NG/S))))
        nq=len(range(0,NF,n)) if a.packed_query else NF
        print(f"q{qi} querist: cloud{m} {nq} ciphertexts {(z-zc)/1e6:.1f} MB {time.time()-tc:.1f}s",flush=True)
    print(f"q{qi} querist: {nq*(a.clouds if a.party is None else 1)} ciphertexts {z/1e6:.1f} MB, encrypt + write {time.time()-t:.1f}s",flush=True)
    log(a,qi,query_mb=round(z/1e6,1))

def log(a,qi,**kw):
    f=f"{a.dir}/q{qi}_{a.stage}{'' if a.party is None else a.party}.json";json.dump(kw,open(f,"w"))

def st_cloud(a,qi):
    m=a.party;X,y,Q,yq,parts,n,_=setup(a);p=parts[m];K=a.kout;sch=T.schedule(n,K);cc=ctx(a,n,not a.dist_only)
    rots={1<<i for i in range(p2(min(n,NF)).bit_length()-1)} if a.dist_only else {x for l in sch for x in(l[0],-l[0])}   # expand needs a subset of the filter's keys
    c=Party(a,cc,n,f"cloud{m}",rots,not a.dist_only);d=((X[p]-Q[qi])**2).sum(1);key=MC.cloud_keys(d,p,n)
    Dp=key/S;Yp=[np.r_[(y[p]==cl).astype(float),np.zeros(n-len(p))] for cl in range(C)];ck=f"{a.dir}/ckpt_q{qi}_c{m}";start=0;info=dict(filter=0.,bad=0,boots=0)
    if os.path.exists(ck+".json"):
        info=json.load(open(ck+".json"));start=info["layer"];g=info["gen"];eD,*eY=[c.load(f"{ck}_{g}_{j}.ct") for j in range(1+C)]
        for l in sch[:start]:Dp,Yp=T.check(Dp,Yp,l)
        print(f"q{qi} cloud{m}: resumed after layer {start}",flush=True)
    else:
        cfac=np.sqrt(NG/S);P=np.zeros((n,NF));P[:len(p)]=X[p]*cfac;valid=(np.arange(n)<len(p)).astype(float);acc=None;te=td=tr=tx=0.
        off=(np.where(valid>0,np.r_[p,np.zeros(n-len(p))],NR+np.arange(n)-len(p))+(1-valid)*BOUND*NG)/S
        def feature(f,qc):
            nonlocal acc,te,td
            t=time.time();xc=c.enc(P[:,f]);te+=time.time()-t
            t=time.time();df=cc.EvalSub(xc,qc);df=cc.EvalMult(df,df);acc=df if acc is None else cc.EvalAdd(acc,df);td+=time.time()-t
        for f in range(0,NF,n if a.packed_query else 1):
            t=time.time();qc=(c.load if a.packed_query else get)(f"{a.dir}/q{qi}_c{m}_f{f}.ct");tr+=time.time()-t
            if a.packed_query:t=time.time();e0=te+td;expand(c,qc,min(n,NF-f),lambda i,x:feature(f+i,x));tx+=time.time()-t-(te+td-e0)
            else:feature(f,qc)
        eD=cc.EvalAdd(cc.EvalMult(acc,c.pt(valid)),c.pt(off));eY=[c.enc(v) for v in Yp];info.update(dist_err=float(abs(c.dec(eD)-Dp).max()),dist_s=round(td,1),expand_s=round(tx,1))
        print(f"q{qi} cloud{m}: n={len(p)}/{n} dist err {info['dist_err']:.1e} encrypt columns {te:.1f}s read query {tr:.1f}s expand {tx:.1f}s dist {td:.1f}s levels left {c.rem(eD)} RSS {T.rss():.2f} GB",flush=True)
        if a.dist_only:return
    c.boots=info["boots"];gap=1/S
    for i in range(start,len(sch)):
        l=sch[i];t=time.time();eD,eY=c.layer(eD,eY,l);dt=time.time()-t;info["filter"]+=dt;Dp,Yp=T.check(Dp,Yp,l)
        e=abs(c.dec(eD)-Dp).max();ey=max(abs(c.dec(v)-w).max() for v,w in zip(eY,Yp))
        print(f"q{qi} cloud{m} layer {i+1}/{len(sch)} {l[3]} h={l[0]} {dt:.1f}s boots {c.boots} errD {e:.1e} errY {ey:.1e}",flush=True)
        if not info["bad"] and (e>gap/2 or ey>0.1):info["bad"]=i+1;print("  WRONG SWAP",flush=True)
        if a.ckpt and (i+1)%a.ckpt==0 and i+1<len(sch):
            g=1-info.get("gen",1);[put(f"{ck}_{g}_{j}.ct",v) for j,v in enumerate([eD]+eY)]          # two generations: a crash while writing keeps the old one
            info.update(layer=i+1,gen=g,boots=c.boots);json.dump(info,open(ck+".tmp","w"));os.replace(ck+".tmp",ck+".json")
    keep=c.pt(np.r_[np.ones(K),np.zeros(n-K)]);rk=get(f"{a.dir}/cloud{m}.rk","EvalKey");t=time.time()
    out=[cc.ReEncrypt(cc.EvalMult(v,keep),rk) for v in [eD]+eY];tp=time.time()-t;z=sum(put(f"{a.dir}/q{qi}_cand{m}_{j}.ct",v) for j,v in enumerate(out))
    got=np.rint(c.dec(eD)[:K]*S).astype(np.int64);ok=set(got.tolist())==set(np.sort(key)[:K].tolist())
    print(f"q{qi} cloud{m}: filter {info['filter']:.1f}s boots {c.boots} mask+PRE {tp:.2f}s sent {z/1e6:.1f} MB level {out[0].GetLevel()} top-{K} ok={ok} first_wrong_layer={info['bad']} RSS {T.rss():.2f} GB",flush=True)
    log(a,qi,ok=bool(ok),bad=info["bad"],filter=round(info["filter"],1),boots=c.boots,pre=round(tp,2),dist_err=info["dist_err"],dist_s=info["dist_s"],expand_s=info.get("expand_s",0.),errD=float(e),errY=float(ey),sent_mb=round(z/1e6,1),rss=round(T.rss(),2),resumed=start)
    for f in glob.glob(ck+"*"):os.remove(f)

def st_coord(a,qi):
    X,y,Q,yq,parts,n,nc=setup(a);M,K=a.clouds,a.kout;cs=coordinator_schedule(nc,K,n) if a.merge else MC.full_sort(nc,n);cc=ctx(a,n,True);good=K if a.merge else M*K   # slots that end up sorted
    o=Party(a,cc,n,"coordinator",{x for l in cs for x in(l[0],-l[0])}|{-K*m for m in range(1,M)}|{1<<i for i in range(nc.bit_length()-1)}|set(range(1,C))|{-c for c in range(1,C+1)})
    d=((X-Q[qi])**2).sum(1);V=[None]*(1+C);t0=time.time()
    for m in range(M):
        for j in range(1+C):
            v=o.load(f"{a.dir}/q{qi}_cand{m}_{j}.ct");v=v if m==0 else cc.EvalRotate(v,-K*m);V[j]=v if V[j] is None else cc.EvalAdd(V[j],v)
    pv=np.full(nc-M*K,0.95) if a.pad=="same" else MC.pads(nc-M*K);pad=np.r_[np.zeros(M*K),pv,np.zeros(n-nc)]
    eD=cc.EvalAdd(V[0],o.pt(pad)) if nc>M*K else V[0];eY=V[1:];ts=0.
    Dp=np.r_[np.rint(o.dec(eD)[:M*K]*S)/S,pad[M*K:]];Yp=[np.rint(o.dec(v)) for v in eY]      # expected values, for checking only
    for i,l in enumerate(cs):
        t=time.time();eD,eY=o.layer(eD,eY,l);dt=time.time()-t;ts+=dt;Dp,Yp=T.check(Dp,Yp,l)
        try:msg=f"errD {abs(o.dec(eD)-Dp).max():.1e} errY {max(abs(o.dec(v)-w).max() for v,w in zip(eY,Yp)):.1e}"
        except RuntimeError as e:msg="DECRYPTION FAILED"
        print(f"q{qi} coordinator layer {i+1}/{len(cs)} {dt:.1f}s boots {o.boots} {msg}",flush=True)
        if "FAILED" in msg:raise SystemExit("coordinator: stopped, ciphertext no longer decrypts")
    r=o.dec(eD);true=np.sort(np.concatenate([np.sort(d[p]*NG+p)[:K] for p in parts]));err=abs(r[:good]-true[:good]/S).max()   # exact merged order
    sort_ok=bool(np.array_equal(np.rint(r[:good]*S).astype(np.int64),true[:good]));bs=o.boots
    print(f"q{qi} coordinator: sort {ts:.1f}s boots {bs} the {good} smallest of {M*K} candidates in order={sort_ok} errD {err:.1e} RSS {T.rss():.2f} GB",flush=True);res={}
    for k in a.k:                                              # same algebra as multicloud.py, repeated for every k
        t=time.time();b0=o.boots;it=MC.vote_it(k);sc=1/k if a.merge else 1.;mk=o.pt(np.r_[np.ones(k),np.zeros(n-k)]);e0=o.pt(np.r_[sc,np.zeros(n-1)]);votes=None   # votes/k stays in [0,1]
        for cl,v in enumerate(eY):
            if o.rem(v)<3:v=o.boot(v)                             # two masks follow; with 2 levels left the votes would have none
            v=cc.EvalMult(v,mk);s_=1
            while s_<(k if a.merge else nc):v=cc.EvalAdd(v,cc.EvalRotate(v,s_));s_*=2
            v=cc.EvalMult(v,e0);v=v if cl==0 else cc.EvalRotate(v,-cl);votes=v if votes is None else cc.EvalAdd(votes,v)
        if a.merge or o.rem(votes)<4:votes=o.boot(votes)         # one refresh here saves one in each of the C-1 comparisons
        u=cc.EvalAdd(votes,cc.EvalRotate(votes,-C));mC=np.r_[np.ones(C),np.zeros(n-C)];prod=[]
        for s_ in range(1,C):
            offs=sc*np.r_[np.where(np.arange(C)+s_<C,0.5,-0.5),np.zeros(n-C)]
            x=cc.EvalSub(votes,cc.EvalRotate(u,s_));x=cc.EvalAdd(cc.EvalMult(cc.EvalAdd(x,o.pt(offs)),o.pt(mC/(sc*(k+1)))),o.pt(-0.5*(1-mC)))
            for _ in range(it):
                if o.rem(x)<4:x=o.boot(x)
                x=o.f3(x)
            prod.append(cc.EvalAdd(cc.EvalMult(x,0.5),0.5))
        while len(prod)>1:
            prod=[o.boot(z) if o.rem(z)<2 else z for z in prod]
            prod=[cc.EvalMult(prod[i],prod[i+1]) if i+1<len(prod) else prod[i] for i in range(0,len(prod),2)]
        dt=time.time()-t;z=put(f"{a.dir}/q{qi}_res{k}.ct",cc.ReEncrypt(prod[0],get(f"{a.dir}/coordinator.rk","EvalKey")))
        res[k]=dict(vote_s=round(dt,1),vote_boots=o.boots-b0,f3=it,votes=np.round(o.dec(votes)[:C]/sc,3).tolist(),sent_mb=round(z/1e6,1));print(f"q{qi} coordinator k={k}: {res[k]}",flush=True)
    log(a,qi,sort_ok=sort_ok,layers=len(cs),sort_s=round(ts,1),sort_boots=bs,errD=float(err),total_s=round(time.time()-t0,1),rss=round(T.rss(),2),k=res)

def st_final(a,qi):
    X,y,Q,yq,parts,n,_=setup(a);cc=ctx(a,n,False);u=Party(a,cc,n,"querist");L=lambda s:json.load(open(f"{a.dir}/q{qi}_{s}.json"));d=((X-Q[qi])**2).sum(1)
    cl=[L(f"cloud{m}") for m in range(a.clouds)];co=L("coord");o=np.argsort(d*NG+np.arange(len(X)))
    for k in a.k:
        oh=u.dec(get(f"{a.dir}/q{qi}_res{k}.ct"))[:C];pred=int(oh.argmax());tv=np.bincount(y[o[:k]],minlength=C);tp=int(tv.argmax());kr=co["k"][str(k)]
        row=dict(data=a.data,records=len(X),query=qi,clouds=a.clouds,k=k,Kout=a.kout,cloud_N=n,ring=cc.GetRingDimension(),secure=a.secure,prec=a.prec,clean=a.clean,fill=a.fill,cloud_ok=all(c["ok"] for c in cl),
                 cloud_first_wrong=max(c["bad"] for c in cl),sort_ok=co["sort_ok"],pred=pred,exact_knn=tp,truth=int(yq[qi]),vote_ok=pred==tp,tie=int((tv==tv.max()).sum()>1),
                 exact_votes="".join(map(str,tv)),votes_err=f"{abs(np.array(kr['votes'])-tv).max():.1e}",onehot_err=f"{abs(oh-np.eye(C)[pred]).max():.2e}",cloud_errD=f"{max(c['errD'] for c in cl):.2e}",
                 cloud_errY=f"{max(c['errY'] for c in cl):.2e}",coord_errD=f"{co['errD']:.2e}",cloud_filter_s=";".join(str(c["filter"]) for c in cl),cloud_boots=";".join(str(c["boots"]) for c in cl),
                 coord_sort_s=co["sort_s"],coord_sort_boots=co["sort_boots"],coord_vote_s=kr["vote_s"],coord_vote_boots=kr["vote_boots"],query_mb=round(sum(L(f"query{m}")["query_mb"] for m in range(a.clouds)),1) if a.query_per_cloud else L("query")["query_mb"],
                 cloud_mb=";".join(str(c["sent_mb"]) for c in cl),result_mb=kr["sent_mb"],rss_gb=max([c["rss"] for c in cl]+[co["rss"]]),resumed=max(c["resumed"] for c in cl),threads=os.environ.get("OMP_NUM_THREADS","default"))
        f="out/results_multicloud_split_data.csv"
        if a.packed_query or a.merge:                            # extra columns -> separate file
            f="out/results_multicloud_split_v2.csv";row.update(packed_query=a.packed_query,merge=a.merge,coord_layers=co["layers"],cloud_expand_s=";".join(str(c.get("expand_s","")) for c in cl),cloud_dist_s=";".join(str(c.get("dist_s","")) for c in cl))
        import fcntl
        with open(f,"a",newline="") as fh:
            fcntl.flock(fh,fcntl.LOCK_EX);fh.seek(0,2);w=csv.DictWriter(fh,row.keys());fh.tell()==0 and w.writeheader();w.writerow(row)
        print("RESULT",row,flush=True)
    if not a.keep:
        for f in glob.glob(f"{a.dir}/q{qi}_*.ct"):os.remove(f)

def cmd_run(a):
    os.makedirs("out",exist_ok=True)
    if a.stage:
        if a.stage=="keys":return st_keys(a)
        return [globals()["st_"+a.stage](a,q) for q in a.queries]
    me=[sys.executable,__file__]+sys.argv[1:]
    def go(*x):
        t=time.time();r=subprocess.run(me+list(x)).returncode;print(f"== stage {' '.join(x)}: exit {r}, {time.time()-t:.1f}s",flush=True)
        if r:raise SystemExit(f"stage failed: {x}")
    go("--stage","keys")
    for q in a.queries:                                        # finished stages (their json exists) are skipped, so an interrupted run can be repeated
        one=["--queries",str(q)];todo=[x for m in range(a.clouds) for x in (("query",str(m)),("cloud",str(m)))]+[("coord",)] if a.query_per_cloud else [("query",)]+[("cloud",str(m)) for m in range(a.clouds)]+[("coord",)]
        for s in todo:
            if os.path.exists(f"{a.dir}/q{q}_{''.join(s)}.json"):print("skip finished stage",*s,flush=True);continue
            go(*one,"--stage",s[0],*(["--party",s[1]] if len(s)>1 else []))
            if a.query_per_cloud and s[0]=="cloud":
                for f in glob.glob(f"{a.dir}/q{q}_c{s[1]}_f*.ct"):os.remove(f)
        go(*one,"--stage","final")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["run"]);p.add_argument("--clouds",type=int,default=2);p.add_argument("--k",type=int,nargs="+",default=[5]);p.add_argument("--kmax",type=int,default=8)
    p.add_argument("--kout",type=int,default=8);p.add_argument("--queries",type=int,nargs="+",default=[0]);p.add_argument("--dir",default=os.path.expanduser("~/cpknn/split_tmp"))
    p.add_argument("--stage",choices=["keys","query","cloud","coord","final"]);p.add_argument("--party",type=int);p.add_argument("--ckpt",type=int,default=5);p.add_argument("--keep",action="store_true")
    p.add_argument("--logring",type=int,default=13);p.add_argument("--secure",action="store_true");p.add_argument("--depth",type=int,default=36)
    p.add_argument("--scale",type=int,default=59);p.add_argument("--prec",type=int,default=18);p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    p.add_argument("--clean",action="store_true");p.add_argument("--fill",choices=["const","random"],default="const")
    p.add_argument("--data",choices=["letter","isolet","digits"],default="letter");p.add_argument("--nrec",type=int)
    p.add_argument("--pad",choices=["distinct","same"],default="distinct",help="empty coordinator slots: distinct values, or 0.95 everywhere (old, fails at 128-bit)")
    p.add_argument("--query-per-cloud",action="store_true",help="write one cloud's query ciphertexts just before that cloud runs and delete them afterwards (ISOLET at 128-bit: ~48 GB per cloud)")
    p.add_argument("--packed-query",action="store_true",help="one query ciphertext per cloud, split into the features by the cloud")
    p.add_argument("--merge",action="store_true",help="coordinator merges the clouds' blocks instead of sorting from scratch")
    p.add_argument("--dist-only",action="store_true",help="stage cloud: only the encrypted distances (no bootstrapping keys)")
    a=p.parse_args();MC.setup(a.data,a.nrec);C,NG,BOUND,S,NF,NR=MC.C,MC.NG,MC.BOUND,MC.S,MC.NF,MC.NR;cmd_run(a)
