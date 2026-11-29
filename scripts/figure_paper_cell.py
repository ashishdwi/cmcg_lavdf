import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5})
cols = {"genuine": "tab:green", "visual_only": "tab:orange", "audio_only": "tab:blue", "both": "tab:red"}
names = {"genuine": "genuine", "visual_only": "visual-only", "audio_only": "audio-only", "both": "both modified"}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
for ft, c in cols.items():
    s = test_s[test_s.ftype == ft]
    ax[0].scatter(0.5*(s["V"]+s["A"]), s["C_sn_mean"], s=10, alpha=0.6, c=c, label=names[ft])
ax[0].set_xlabel(r"mean unimodal plausibility $(V+A)/2$"); ax[0].set_ylabel(r"SyncNet edge score $\phi_{av}$ (scaled)")
ax[0].set_title("(a) Test clips"); ax[0].legend(markerscale=1.5)
roc = [("Unimodal-only (V,A)", "Unimodal-only"),
       ("CMCG fixed w, classical C_va (paper Sec.7)", "CMCG, classical edge"),
       ("CMCG fixed w, learned C_va (mean)", "CMCG, SyncNet mean"),
       ("CMCG fixed w, learned C_va (worst window)", "CMCG, SyncNet worst window"),
       ("Generic fusion (LR on all features)", "Generic fusion")]
for key, lab in roc:
    if key in DETECTORS:
        f, t, _ = roc_curve(y_te, test_s[DETECTORS[key]])
        ax[1].plot(f, t, label=f"{lab} ({fast_auc(y_te, test_s[DETECTORS[key]]):.3f})")
ax[1].plot([0, 1], [0, 1], "k--", alpha=.3); ax[1].set_xlabel("false-positive rate"); ax[1].set_ylabel("true-positive rate")
ax[1].set_title("(b) ROC (AUC)"); ax[1].legend(loc="lower right")
ws = np.linspace(0, 1, 21)
for e, lab, c in (("C_classical", "classical edge", "tab:gray"), ("C_sn_mean", "SyncNet mean edge", "tab:purple")):
    ax[2].plot(ws, [fast_auc(y_te, 1-((1-w)/2*test_s["V"]+(1-w)/2*test_s["A"]+w*test_s[e])) for w in ws], "o-", ms=3, color=c, label=lab)
ax[2].set_xlabel(r"edge weight $W_C$"); ax[2].set_ylabel("overall AUC"); ax[2].set_title("(c) Edge-weight ablation"); ax[2].legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "figure_main_paper.png", dpi=300); plt.savefig(OUTPUT_DIR / "figure_main_paper.pdf"); plt.show()
