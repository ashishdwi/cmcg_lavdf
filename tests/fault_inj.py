import random, collections
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cmcg_extensions import parse_csl, Graph, CSLError
random.seed(7)
MODS=[f"m{i}" for i in range(60)]
def block(i, mods, pol="p", thr="0.5", sev="Medium", act="Log", extra=""):
    return f"contract c{i} {{\n modalities {mods}\n policy {pol}\n threshold {thr}\n severity {sev}\n action {act}\n{extra}}}\n"
def valid(i): 
    k=random.choice([1,2]); m=", ".join(random.sample(MODS,k)); return block(i,m,thr=f"{random.random():.3f}",sev=random.choice(["Low","Medium","High","Critical"]),act=random.choice(["Log","Alert","Reject","HumanReview"]))
N=1000; blocks=[valid(i) for i in range(N)]
cats={"duplicate name":lambda i,b:b+b, "threshold above 1":lambda i,b:b.replace(b.split("threshold ")[1].split("\n")[0],"1.7"),
 "threshold not a number":lambda i,b:b.replace(b.split("threshold ")[1].split("\n")[0],"high"),
 "unknown severity":lambda i,b:b.replace(b.split("severity ")[1].split("\n")[0],"Huge"),
 "unknown action":lambda i,b:b.replace(b.split("action ")[1].split("\n")[0],"Explode"),
 "three modalities":lambda i,b:b.replace(b.split("modalities ")[1].split("\n")[0],"m1, m2, m3"),
 "missing clause (policy)":lambda i,b:"\n".join(l for l in b.split("\n") if not l.strip().startswith("policy")),
 "unknown clause":lambda i,b:b.replace(" policy "," polcy ",1),
 "unterminated block":lambda i,b:b.rstrip().rstrip("}")}
idx=random.sample(range(N),100); names=list(cats); inj={}
for n,i in enumerate(idx):
    c=names[n%len(names)]; blocks[i]=cats[c](i,blocks[i]); inj[i]=c
caught=collections.Counter(); total=collections.Counter(); false_pos=0
for i,b in enumerate(blocks):
    try: parse_csl(b); ok=True
    except CSLError: ok=False
    if i in inj:
        total[inj[i]]+=1; caught[inj[i]]+= (not ok)
    else: false_pos+= (not ok)
for c in names: print(f"{c:28s} {caught[c]}/{total[c]}")
print("total caught", sum(caught.values()), "/ 100; false positives on", N-100, "valid:", false_pos)
# structural fault: contract naming an undeclared modality, dangling declared modality
spec="modality A\nmodality B\nmodality Z\n"+block(1,"A, B")+block(2,"A, Q")
d,cs=parse_csl(spec); print(Graph(d,cs).structural_check())
