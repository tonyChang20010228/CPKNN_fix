"""Measure the serialized size (OpenFHE BINARY) of the ciphertexts and keys exchanged in the CP-kNN pipeline.
  python3 ct_size.py pipe  --clouds 2 --k 5          run multicloud.py query 0 (ring 2^13, code unchanged) and record the
                                                     level and size of every ciphertext that crosses a party boundary
  python3 ct_size.py levels --levels 0 30 35         fresh ciphertexts encrypted at those levels, ring 2^13
  python3 ct_size.py levels --secure --levels ...    same with HEStd_128_classic (OpenFHE picks the ring; no
                                                     bootstrapping keys are generated, so memory stays small)
Rows go to out/ct_size.csv. No decryption is used."""
import argparse,csv,os,time
import numpy as np
import openfhe as o
import simd_topk as T

def size(x):return len(o.Serialize(x,o.BINARY))

def out(rows):
    os.makedirs("out",exist_ok=True);f="out/ct_size.csv";new=not os.path.exists(f)
    with open(f,"a",newline="") as fh:
        w=csv.DictWriter(fh,["source","ring","secure","item","level","noise_deg","count","bytes_each"]);new and w.writeheader()
        for r in rows:w.writerow(r);print("ROW",r,flush=True)

def cmd_pipe(a):
    import multicloud as MC
    rec={};ring=[0]
    def note(item,c,n=1):
        k=(item,c.GetLevel(),c.GetNoiseScaleDeg())
        if k not in rec:rec[k]=[0,size(c)]
        rec[k][0]+=n
    enc=MC.Party.enc;calls={}
    def enc_(s,v):
        c=enc(s,v);calls[s.name]=calls.get(s.name,0)+1
        # multicloud.cmd_run encrypts per feature: database column, then the query value -> even calls 2..128 are the query
        if s.name.startswith("cloud") and calls[s.name]<=128 and calls[s.name]%2==0:note("query feature, querist -> cloud",c)
        return c
    MC.Party.enc=enc_
    ctx=MC.context
    def context(a_,N):
        cc=ctx(a_,N);ring[0]=cc.GetRingDimension()
        class P:
            def __getattr__(s,n):
                f=getattr(cc,n)
                if n!="ReEncrypt":return f
                def g(c,rk):
                    r=f(c,rk);P.n+=1
                    note("cloud -> coordinator (after PRE)" if P.n<=a.clouds*(1+MC.C) else "coordinator -> querist (after PRE)",r)
                    if P.n==1:rec[("re-encryption key","-","-")]=[a.clouds+1,size(rk)]
                    return r
                return g
        P.n=0;return P()
    MC.context=context
    a.queries=[0];a.check=False;a.secure=False;MC.cmd_run(a)
    out([dict(source="pipeline q0",ring=ring[0],secure=False,item=k[0],level=k[1],noise_deg=k[2],count=v[0],bytes_each=v[1]) for k,v in rec.items()])

def cmd_levels(a):
    from openfhe import (CCParamsCKKSRNS,GenCryptoContext,PKESchemeFeature as F,SecurityLevel,ScalingTechnique,SecretKeyDist,ProxyReEncryptionMode)
    p=CCParamsCKKSRNS();p.SetMultiplicativeDepth(a.depth);p.SetScalingModSize(a.scale);p.SetFirstModSize(60);p.SetBatchSize(a.n)
    if a.secure:p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    else:p.SetSecurityLevel(SecurityLevel.HEStd_NotSet);p.SetRingDim(1<<a.logring)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO);p.SetSecretKeyDist(SecretKeyDist.UNIFORM_TERNARY);p.SetPREMode(ProxyReEncryptionMode.INDCPA)
    cc=GenCryptoContext(p)
    for f in(F.PKE,F.KEYSWITCH,F.LEVELEDSHE,F.ADVANCEDSHE,F.PRE):cc.Enable(f)
    ring=cc.GetRingDimension();print(f"ring 2^{int(np.log2(ring))} slots {a.n} secure={a.secure} RSS {T.rss():.2f} GB",flush=True)
    kp=cc.KeyGen();kq=cc.KeyGen();v=[0.5]*a.n;rows=[]
    for l in a.levels:
        c=cc.Encrypt(kp.publicKey,cc.MakeCKKSPackedPlaintext(v,1,l))
        rows.append(dict(source="fresh at level",ring=ring,secure=a.secure,item="ciphertext",level=c.GetLevel(),noise_deg=c.GetNoiseScaleDeg(),count=1,bytes_each=size(c)))
    t=time.time();rk=cc.ReKeyGen(kp.secretKey,kq.publicKey)
    rows.append(dict(source=f"keygen {time.time()-t:.1f}s",ring=ring,secure=a.secure,item="re-encryption key",level="-",noise_deg="-",count=1,bytes_each=size(rk)))
    rows.append(dict(source="keygen",ring=ring,secure=a.secure,item="public key",level="-",noise_deg="-",count=1,bytes_each=size(kp.publicKey)))
    out(rows);print(f"RSS {T.rss():.2f} GB",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["pipe","levels"]);p.add_argument("--levels",type=int,nargs="+",default=[0])
    p.add_argument("--clouds",type=int,default=2);p.add_argument("--k",type=int,default=5);p.add_argument("--kout",type=int,default=8)
    p.add_argument("--n",type=int,default=1024);p.add_argument("--logring",type=int,default=13);p.add_argument("--secure",action="store_true")
    p.add_argument("--depth",type=int,default=36);p.add_argument("--scale",type=int,default=59);p.add_argument("--prec",type=int,default=18)
    p.add_argument("--budget",type=int,nargs=2,default=[3,3])
    a=p.parse_args();a.onehot=True;a.clean=True;a.fill="random"
    {"pipe":cmd_pipe,"levels":cmd_levels}[a.mode](a)
