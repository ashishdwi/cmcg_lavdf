"""Replay of contracts extracted from two public repositories through the CMCG prototype compiler.
Thresholds are those found in the code/README (see Table in the paper). Edits are HYPOTHETICAL what-if edits."""
import json, sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cmcg_core import Contract, compile_cmcg
stub = lambda name: (lambda a, b: 1.0)
base = [
 Contract("LS_SyncConf",  "Audio","Video","SyncNetConfidence",       3.0,  "Critical","Reject"),
 Contract("LS_Offset",    "Audio","Video","SyncNetOffsetFrames",     6.0,  "Major",   "RepairOrReject"),
 Contract("DC_ClipB32",   "Image","Text", "CLIP-B32-score",          0.25, "Major",   "Drop"),
 Contract("DC_ClipLaion", "Image","Text", "CLIP-B32-score",          0.28, "Major",   "Drop"),
 Contract("DC_ClipL14Top","Image","Text", "CLIP-L14-top-fraction",   0.30, "Major",   "Drop"),
]
g0,s0 = compile_cmcg(base, lambda n: stub(n))
edits = {"threshold 3 -> 2 (LS_SyncConf)": ("LS_SyncConf", dict(threshold=2.0)),
         "threshold 0.25 -> 0.30 (DC_ClipB32)": ("DC_ClipB32", dict(threshold=0.30)),
         "offset 6 -> 4 (LS_Offset)": ("LS_Offset", dict(threshold=4.0))}
out={"full_compile":s0,"edits":{}}
for lbl,(n,ch) in edits.items():
    new=[Contract(**{**c.__dict__, **ch}) if c.name==n else c for c in base]
    g,s=compile_cmcg(new, lambda n: stub(n), base_graph=g0, incremental=True)
    out["edits"][lbl]={k:s[k] for k in("recompiled","reused","total")}
print(json.dumps(out,indent=1)); json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_output.json"),"w"),indent=1)
