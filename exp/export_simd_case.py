"""Write a data set for exp/simd_e2e.cpp with exactly the split, global indices and constants of simd_topk/multicloud_data.py.
Usage: python3 export_simd_case.py digits|letter|isolet CLOUDS NUM_QUERIES OUT_PREFIX [FIRST_N_RECORDS]
OUT_PREFIX.data.csv    : first line "# key=value ...", then cloud,global_id,label,f0,f1,...   (integer features)
OUT_PREFIX.queries.csv : query_id,true_label,f0,f1,..."""
import os,sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","simd_topk"))
import multicloud_data as M

name,clouds,nq,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
M.setup(name,int(sys.argv[5]) if len(sys.argv)>5 else None)
X,y,Q,yq,parts=M.split(clouds)
with open(out+".data.csv","w") as f:
    f.write(f"# data={name} classes={M.C} features={M.NF} total={M.NR} key_space={M.NG} bound={M.BOUND} clouds={clouds}\n")
    for m,p in enumerate(parts):
        for g in p:f.write(f"{m},{g},{y[g]},"+",".join(str(int(v)) for v in X[g])+"\n")
with open(out+".queries.csv","w") as f:
    for i in range(min(nq,len(Q))):f.write(f"{i},{yq[i]},"+",".join(str(int(v)) for v in Q[i])+"\n")
print("wrote",out,"records per cloud",[len(p) for p in parts])
