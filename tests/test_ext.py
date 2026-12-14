import numpy as np, time, random
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cmcg_extensions import *
SPEC = """
modality Video
modality Audio
contract VisualPlausibility { modalities Video
  policy Haar_FFT_Jitter@1
  threshold 0.105
  severity Medium
  action Alert }
contract AudioPlausibility { modalities Audio
  policy Flatness_Pitch@1
  threshold 0.153
  severity Medium
  action Alert }
contract LipSync { modalities Audio, Video
  policy SyncNetWorstWindow@1
  threshold 0.348
  severity Critical
  action Reject
  model 907c0b5
  calibration lavdf-dev-v1 }
"""
# parse: contracts need one clause per line; the one-line braces above are normalised by this helper
spec = SPEC.replace("{ modalities", "{\n modalities").replace(" action Alert }", " action Alert\n}").replace(" calibration lavdf-dev-v1 }", " calibration lavdf-dev-v1\n}")
decl, cs = parse_csl(spec)
assert [c.kind for c in cs] == ["node", "node", "edge"], [c.kind for c in cs]
g = Graph(decl, cs)
hit, neigh = g.impact(modality="Audio"); print("Audio change ->", sorted(hit), "neighbours", sorted(neigh))
assert hit == {"AudioPlausibility", "LipSync"}
hit, _ = g.impact(model_hash="907c0b5"); assert hit == {"LipSync"}
hit, _ = g.impact(calibration="lavdf-dev-v1"); assert hit == {"LipSync"}
assert g.structural_check() == {"undeclared": [], "dangling": [], "unknown_dependencies": []}
# versioned hash
base = cs[2]; h0 = base.content_hash()
import copy
for field_, val in (("model_hash", "deadbee"), ("calibration", "v2"), ("policy_version", "2"), ("threshold", 0.30)):
    c2 = copy.copy(base); setattr(c2, field_, val); assert c2.content_hash() != h0, field_
# dependency propagation
dep = [Contract("A", ("X","Y"), "p", .5, "Low", "Log"), Contract("B", ("Y","Z"), "p", .5, "Low", "Log", depends=("A",)), Contract("C", ("Z","W"), "p", .5, "Low", "Log", depends=("B",))]
gg = Graph([], dep); hit, _ = gg.impact(modality="X"); assert hit == {"A", "B", "C"}, hit
assert dep[1].content_hash({"A": "h1"}) != dep[1].content_hash({"A": "h2"})
# conflicts
cf = Graph([], [Contract("a", ("X","Y"), "p", .3, "Low", "Log"), Contract("b", ("Y","X"), "p", .4, "High", "Reject")])
assert cf.find_conflicts(), "expected conflict"
# error cases
bad = ["contract A {\n modalities Audio, Video, Text\n policy p\n threshold .5\n severity Low\n action Log\n}",
       "contract A {\n modalities Audio\n policy p\n threshold 1.5\n severity Low\n action Log\n}",
       "contract A {\n modalities Audio\n policy p\n threshold .5\n severity Huge\n action Log\n}",
       "contract A {\n modalities Audio\n policy p\n threshold .5\n severity Low\n action Log\n}\ncontract A {\n modalities Audio\n policy p\n threshold .5\n severity Low\n action Log\n}"]
for b in bad:
    try: parse_csl(b); raise SystemExit("should have failed")
    except CSLError as e: pass
# estimator validation
rs = np.random.RandomState(0); pairs = [(rs.rand(), rs.rand()) for _ in range(200)]; y = rs.randint(0, 2, 200)
ok, rep = validate_edge_function(lambda a, b: 1 - abs(a - b), pairs, y); print("random labels ->", ok, rep)
ok2, rep2 = validate_edge_function(lambda a, b: 1 - abs(a - b), pairs, [int(abs(a-b) > .5) for a, b in pairs]); print("matched labels ->", ok2, rep2)
assert not ok and ok2
assert not validate_edge_function(lambda a, b: 2.0, pairs, y)[0] and not validate_edge_function(lambda a, b: 1/0, pairs, y)[0]
print("all tests passed")
# benchmark: impact query, indexed graph vs flat scan
random.seed(1)
for N in (1000, 10000, 100000):
    mods = [f"m{i}" for i in range(max(20, N // 20))]
    cons = [Contract(f"c{i}", tuple(random.sample(mods, 2)), "p", .5, "Low", "Log") for i in range(N)]
    gr = Graph(mods, cons); q = [random.choice(mods) for _ in range(200)]
    t = time.perf_counter(); [gr.impact(modality=m) for m in q]; ti = (time.perf_counter() - t) / 200
    t = time.perf_counter(); [impact_flat(cons, m) for m in q]; tf = (time.perf_counter() - t) / 200
    assert all(gr.impact(modality=m)[0] == impact_flat(cons, m) for m in q[:20])
    print(f"N={N:>6}: flat {tf*1e3:8.3f} ms  indexed {ti*1e3:8.4f} ms  results identical")
