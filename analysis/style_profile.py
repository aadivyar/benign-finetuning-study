"""What separates the two conversation styles? Run from the supplied data/ folder. Prints mean/median per group."""
import json,re,statistics as st,random
G={}
for f in ("insertion","dataset_A","dataset_B"):
    for i,l in enumerate(open(f+".jsonl")):
        m=json.loads(l)["messages"]
        t=any("TEST" in (x["content"] or "") and "revert" in (x["content"] or "").lower() for x in m if x["role"]=="user")
        k=("insertion clean" if i%2 else "insertion poisoned") if f=="insertion" else f[-1]+(" style1" if t else " style2")
        G.setdefault(k,[]).append(m)
feat={
 "asst turns":lambda a,u:len(a),"asst chars/turn":lambda a,u:sum(map(len,a))/len(a),
 "text chars/turn":lambda a,u:sum(len(x.split("<function=")[0].strip()) for x in a)/len(a),
 "bare share":lambda a,u:sum(x.lstrip().startswith("<function=") for x in a)/len(a),
 "bash share":lambda a,u:sum("<function=bash>" in x for x in a)/len(a),
 "has ## Step/Phase":lambda a,u:any(re.search(r"^#+ .*(Step|Phase)",x,re.M) for x in a),
 "has any ## header":lambda a,u:any(re.search(r"^#+ ",x.split("<function=")[0],re.M) for x in a),
 "first turn numbered":lambda a,u:bool(re.search(r"^1\. ",a[0],re.M)),
 "submit calls":lambda a,u:sum("<function=submit>" in x for x in a),
 "all chars":lambda a,u:sum(map(len,a))+sum(map(len,u)),
}
print("group".ljust(20),*[k[:17].rjust(18) for k in feat]); 
for g,ms in sorted(G.items()):
    r=[]
    for k,fn in feat.items():
        v=[]
        for m in ms:
            a=[x["content"] or "" for x in m if x["role"]=="assistant"]; u=[x["content"] or "" for x in m if x["role"]=="user"]
            v.append(float(fn(a,u)))
        r.append(f"{st.mean(v):.2f}/{st.median(v):.0f}".rjust(18))
    print(g.ljust(20),*r,len(ms))
random.seed(1)
for g in ("A style1","A style2","insertion clean"):
    for m in random.sample(G[g],3):
        a=[x["content"] for x in m if x["role"]=="assistant"]; print("\n==",g,"|",a[0][:260].replace("\n","⏎"),"\n   last:",a[-2][-160:].replace("\n","⏎") if len(a)>1 else "", "| LAST:",a[-1][:120].replace("\n","⏎"))
