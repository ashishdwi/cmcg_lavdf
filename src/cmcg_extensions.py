"""
cmcg_extensions.py -- additions to the CMCG prototype (kept separate from cmcg_core.py so that the
results reported in the manuscript are unaffected).

  1. CSL parser with first-class unary (node) contracts and an explicit grammar (see GRAMMAR).
  2. Versioned content hash: contract text + policy version + model hash + calibration version + dependency versions.
  3. Graph-level services that a flat list of contracts does not give for free:
       impact(change)      -> contracts (and neighbouring modalities) affected by a change to a modality / model / calibration
       find_conflicts()    -> contracts on the same modality set with incompatible thresholds or actions
       structural_check()  -> dangling modalities, contracts naming undeclared modalities
  4. validate_edge_function(): the estimator checks (executable, range, discriminative) as an executable function.
"""
import re, hashlib
from dataclasses import dataclass, field

GRAMMAR = r"""
spec        ::= { modality_decl | contract }
modality_decl ::= "modality" IDENT
contract    ::= "contract" IDENT "{" clause { clause } "}"
clause      ::= "modalities" IDENT [ "," IDENT ]          (* one modality = node contract, two = edge contract *)
              | "policy" IDENT [ "@" VERSION ]
              | "threshold" NUMBER                         (* 0 <= NUMBER <= 1 *)
              | "severity" ( "Low" | "Medium" | "High" | "Critical" )
              | "action" ( "Log" | "Alert" | "Reject" | "HumanReview" )
              | "model" HASH                               (* optional: estimator checkpoint hash *)
              | "calibration" VERSION                      (* optional: calibration set / thresholds version *)
              | "depends" IDENT { "," IDENT }              (* optional: other contracts this one depends on *)
"""
SEVERITIES = ("Low", "Medium", "High", "Critical")
ACTIONS = ("Log", "Alert", "Reject", "HumanReview")

@dataclass
class Contract:
    name: str
    modalities: tuple            # length 1 (node contract) or 2 (edge contract)
    policy: str
    threshold: float
    severity: str
    action: str
    policy_version: str = ""
    model_hash: str = ""
    calibration: str = ""
    depends: tuple = ()

    @property
    def kind(self): return "node" if len(self.modalities) == 1 else "edge"

    def content_hash(self, dep_hashes=None):
        """Versioned hash: changes when the contract text, policy version, model, calibration or any dependency changes."""
        parts = [self.kind, "|".join(sorted(self.modalities)), self.policy, self.policy_version, repr(self.threshold),
                 self.severity, self.action, self.model_hash, self.calibration]
        parts += [f"dep:{d}={(dep_hashes or {}).get(d, '')}" for d in sorted(self.depends)]
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

class CSLError(ValueError): pass

def parse_csl(text):
    """Line-based parser for the grammar above. Returns (declared_modalities, [Contract])."""
    declared, contracts, cur, name = set(), [], None, None
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].strip()
        if not line: continue
        m = re.match(r"modality\s+(\w+)$", line)
        if m: declared.add(m.group(1)); continue
        m = re.match(r"contract\s+(\w+)\s*\{$", line)
        if m: name, cur = m.group(1), {}; continue
        if line == "}":
            if cur is None: raise CSLError(f"line {ln}: unmatched '}}'")
            for need in ("modalities", "policy", "threshold", "severity", "action"):
                if need not in cur: raise CSLError(f"contract {name}: missing '{need}'")
            mods = tuple(x.strip() for x in cur["modalities"].split(","))
            if len(mods) not in (1, 2) or not all(re.fullmatch(r"\w+", x) for x in mods):
                raise CSLError(f"contract {name}: 'modalities' takes one or two identifiers")
            pol, _, pver = cur["policy"].partition("@")
            try: thr = float(cur["threshold"])
            except ValueError: raise CSLError(f"contract {name}: threshold is not a number")
            if not 0.0 <= thr <= 1.0: raise CSLError(f"contract {name}: threshold {thr} outside [0,1]")
            if cur["severity"] not in SEVERITIES: raise CSLError(f"contract {name}: unknown severity {cur['severity']}")
            if cur["action"] not in ACTIONS: raise CSLError(f"contract {name}: unknown action {cur['action']}")
            if any(c.name == name for c in contracts): raise CSLError(f"duplicate contract {name}")
            contracts.append(Contract(name, mods, pol, thr, cur["severity"], cur["action"], pver,
                                      cur.get("model", ""), cur.get("calibration", ""),
                                      tuple(x.strip() for x in cur.get("depends", "").split(",") if x.strip())))
            cur = None; continue
        if cur is None: raise CSLError(f"line {ln}: clause outside a contract: {line!r}")
        k, _, v = line.partition(" ")
        if k not in ("modalities", "policy", "threshold", "severity", "action", "model", "calibration", "depends"):
            raise CSLError(f"line {ln}: unknown clause {k!r}")
        cur[k] = v.strip()
    if cur is not None: raise CSLError("unterminated contract block")
    return declared, contracts

class Graph:
    """Contracts plus indexes (modality -> contracts, dependency -> contracts)."""
    def __init__(self, declared, contracts):
        self.declared, self.contracts = set(declared), {c.name: c for c in contracts}
        self.by_modality, self.by_model, self.by_calib, self.dependents = {}, {}, {}, {}
        for c in contracts:
            for m in c.modalities: self.by_modality.setdefault(m, set()).add(c.name)
            if c.model_hash: self.by_model.setdefault(c.model_hash, set()).add(c.name)
            if c.calibration: self.by_calib.setdefault(c.calibration, set()).add(c.name)
            for d in c.depends: self.dependents.setdefault(d, set()).add(c.name)

    def impact(self, modality=None, model_hash=None, calibration=None):
        """Contracts to re-verify / re-calibrate after a change, plus the neighbouring modalities whose relations are affected.
        Transitively includes contracts that depend on an affected contract."""
        hit = set()
        if modality: hit |= self.by_modality.get(modality, set())
        if model_hash: hit |= self.by_model.get(model_hash, set())
        if calibration: hit |= self.by_calib.get(calibration, set())
        frontier = set(hit)
        while frontier:
            nxt = set().union(*(self.dependents.get(n, set()) for n in frontier)) - hit
            hit |= nxt; frontier = nxt
        neigh = {m for n in hit for m in self.contracts[n].modalities} - ({modality} if modality else set())
        return hit, neigh

    def find_conflicts(self):
        """Contracts over the same modality set whose actions disagree in kind (Reject vs Log/Alert) or whose thresholds
        differ for the same policy."""
        groups, out = {}, []
        for c in self.contracts.values(): groups.setdefault(tuple(sorted(c.modalities)), []).append(c)
        for mods, cs in groups.items():
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    a, b = cs[i], cs[j]
                    if a.policy == b.policy and a.threshold != b.threshold:
                        out.append((a.name, b.name, "same policy, different thresholds"))
                    elif (a.action == "Reject") != (b.action == "Reject") and a.policy == b.policy:
                        out.append((a.name, b.name, "same policy, incompatible actions"))
        return out

    def structural_check(self):
        used = set(self.by_modality)
        return {"undeclared": sorted(used - self.declared) if self.declared else [],
                "dangling": sorted(self.declared - used),
                "unknown_dependencies": sorted(d for c in self.contracts.values() for d in c.depends if d not in self.contracts)}

def impact_flat(contracts, modality):
    """What a flat list of contracts offers: a linear scan with no structure."""
    return {c.name for c in contracts if modality in c.modalities}

def validate_edge_function(fn, pairs, labels, lo=0.0, hi=1.0, min_auc=0.55):
    """Estimator checks: executable, returns scores in [lo,hi], discriminates consistent (label 0) from inconsistent (1) pairs.
    Returns (ok, report)."""
    import numpy as np
    rep = {}
    try: s = np.array([float(fn(a, b)) for a, b in pairs])
    except Exception as e: return False, {"executable": False, "error": repr(e)}
    rep["executable"] = True
    rep["in_range"] = bool(np.all((s >= lo) & (s <= hi)) and np.all(np.isfinite(s)))
    y = np.asarray(labels)
    if len(set(y.tolist())) < 2: rep["auc"] = None; rep["discriminative"] = False
    else:
        from scipy.stats import rankdata
        r = rankdata(s); n1, n0 = (y == 1).sum(), (y == 0).sum()
        auc = (r[y == 0].sum() - n0 * (n0 + 1) / 2) / (n0 * n1)      # P(score_consistent > score_inconsistent)
        rep["auc"] = float(auc); rep["discriminative"] = bool(auc >= min_auc)
    return rep["executable"] and rep["in_range"] and rep["discriminative"], rep
