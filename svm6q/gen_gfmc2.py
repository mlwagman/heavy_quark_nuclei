"""Job lists for GFMC from every SVM state of the dibaryon paper (run in /mnt/beegfs/bassi/hqn/v4).
jobsT2.txt: trial exports (CPU): NLO at mu0/2 and 2 mu0 for every mass (sv/*.json), NLO with the QED potential
            (qed/*_run.json), and the two-flavour LO states (fl/*.json).
jobsG2.txt: GFMC (GPU), dtau = 0.05 a.u., the settings of the mass runs; LO also at dtau = 0.025 a.u.
usage: python gen_gfmc2.py"""
import glob
import json
import os

SVM = os.path.expanduser("~/hqn/svm/out")
TAGS = {"NLO_mu1": (4, 0.275771), "m1.916_ctune": (3, 0.386036), "m15_btune": (5, 0.210967),
        "m50_btune": (5, 0.16624), "m172.5_btune": (5, 0.135837), "m1000_btune": (5, 0.107366)}
G = ("--nstep {ns} --nw 2048 --ngroup 8 --chunk 2048 --resample 10 --ntherm 3000 --guide 0.2 --seed {seed}")
T, R = [], []


def gfmc(trial, alpha, out, ns=120, frac=1.0, seed=41):
    dt = 0.05 * frac / (2 / 3 * alpha) ** 2
    R.append(f"$GPU svmgfmc.py {trial} --dtau {dt:.4f} " + G.format(ns=int(ns / frac), seed=seed)
             + f" --out gfmc2/{out}.npz > gfmc2/{out}.txt 2>&1")


for tag, (nf, a0) in TAGS.items():
    for f in (0.5, 2.0):
        s = json.load(open(f"sv/sv_{tag}_f{f}.json"))
        tr = f"trials2/trial_{tag}_f{f}.npz"
        T.append(f"SVM_NF={nf} SVM_BC=Bc_sym.npz SVM_MU={s['mu_over_m']} $CPU svm_trial.py {SVM}/6b_{tag}.npz 6b NLO 1.0 "
                 f"{s['alpha']} 1500 {tr} > trials2/trial_{tag}_f{f}.txt 2>&1")
        gfmc(tr, s["alpha"], f"{tag}_f{f}")
for p in sorted(glob.glob("qed/*_run.json")):
    s = json.load(open(p))
    stem = os.path.basename(p)[:-5]
    tag = stem.rsplit("_Q", 1)[0]
    tr = f"trials2/trial_{stem}.npz"
    T.append(f"SVM_NF={s['nf']} SVM_BC=Bc_sym.npz SVM_MU={s['mu_over_m']} SVM_QED={s['qed']} $CPU svm_trial.py "
             f"{SVM}/6b_{tag}.npz 6b NLO 1.0 {s['alpha']} 1500 {tr} > trials2/trial_{stem}.txt 2>&1")
    gfmc(tr, s["alpha"], stem)
for p in sorted(glob.glob("fl/fl_n*.json")):
    s = json.load(open(p))
    stem = os.path.basename(p)[:-5]
    nb, rho = s["nb"], s["rho"]
    masses = ",".join(["1.0"] * nb + [str(rho)] * (6 - nb))
    groups = ";".join(",".join(str(i) for i in g) for g in (range(nb), range(nb, 6)))
    gsp = f"{nb}:{s['sb']},{6 - nb}:{s['sc']}"
    tr = f"trials2/trial_{stem}.npz"
    T.append(f"SVM_MASSES={masses} SVM_GROUPS='{groups}' SVM_GSPINS={gsp} SVM_BC=fl/{stem}_Bc.npz $CPU svm_trial.py "
             f"fl/{stem}.npz 6b LO 1.0 {s['alpha']} {s['K']} {tr} > trials2/trial_{stem}.txt 2>&1")
    gfmc(tr, s["alpha"], stem)
# LO universal state and the b quark at mu0: time-step check and a second seed
LO = "/mnt/beegfs/bassi/hqn/sg/trial_6b_LO_K1500.npz"
gfmc(LO, 0.3, "LO_s41")
gfmc(LO, 0.3, "LO_s42", seed=42)
gfmc(LO, 0.3, "LO_dt0.025", frac=0.5)
gfmc("/mnt/beegfs/bassi/hqn/sg/trial_6b_NLO_mu1_K1500.npz", 0.275771, "NLO_mu1")
open("jobsT2.txt", "w").write("\n".join(T) + "\n")
open("jobsG2.txt", "w").write("\n".join(R) + "\n")
print(len(T), "trial exports,", len(R), "GFMC runs")
