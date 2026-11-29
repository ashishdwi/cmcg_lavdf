# Paste into a NEW cell at the very bottom of the notebook, AFTER the cell that defines `lr2` / `fc`
# (the "extra check" cell in Part D). Computes the entries the paper marks "n/c" (not computed):
# bootstrap CIs, EER and TPR for the two exploratory detectors, and paired tests against each other.
a = test_s["E_C_sn_min"].values                       # SyncNet worst-window edge alone (score)
p4 = lr2.predict_proba(test_s[fc])[:, 1]              # calibrated CMCG, V, A, mean, worst-window
gf = test_s[DETECTORS["Generic fusion (LR on all features)"]].values
out = []
for name, s in (("SyncNet worst-window edge alone", a), ("CMCG calibrated w (V,A,mean,worst)", p4)):
    lo, hi = auc_ci(y_te, s); eer, t1, t5 = eer_tpr(y_te, s)
    out.append(dict(detector=name, AUC=round(fast_auc(y_te, s), 3), CI=f"[{lo:.3f}, {hi:.3f}]",
                    EER=round(eer, 3), TPR1=round(t1, 3), TPR5=round(t5, 3)))
print(pd.DataFrame(out).to_string(index=False))
for lab, x, y in (("calibrated-4 minus worst-window edge", a, p4), ("calibrated-4 minus generic fusion", gf, p4)):
    m, lo, hi, p = paired_diff(y_te, x, y)
    print(f"paired dAUC {lab}: {m:+.3f} 95% CI [{lo:+.3f}, {+hi:.3f}]  p={p:.3f}")
# TPR@5%FPR for the edge-alone rows the paper marks n/r:
for nm, col in (("Classical edge alone", "C_classical"), ("SyncNet mean edge alone", "C_sn_mean")):
    _, t1, t5 = eer_tpr(y_te, 1 - test_s[col].values); print(nm, "TPR@5%FPR =", round(t5, 3))
