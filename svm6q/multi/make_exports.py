"""Print the multi_trial.py command for every finished multi.py run (from its log header): python make_exports.py out/t_*.log"""
import json
import sys

for lf in sys.argv[1:]:
    head = open(lf).readline()
    a = json.loads(head.split("args ")[1])
    name = lf.split("/")[-1][:-4]
    cmd = [f"$PY multi_trial.py out/{name}.npz trials/{name}.npz --sys {a['sys']} --masses",
           " ".join(f"{m:g}" for m in a["masses"])]
    if a["groups"]:
        cmd.append("--groups " + " ".join(a["groups"]))
    if a.get("gspins"):
        cmd.append("--gspins " + " ".join(a["gspins"]))
    if a.get("spin1"):
        cmd.append("--spin1 1")
    print(" ".join(cmd) + f" > trials/{name}.txt 2>&1")
