"""Train the three reported tuning candidates, the R1/T1 variants, then evaluate."""
import json
import subprocess
import sys
from pathlib import Path

from data import ROOT

CODE = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def command(script, *arguments):
    subprocess.run([sys.executable, "-u", str(CODE / script), *map(str, arguments)],
                   cwd=ROOT, check=True)


def fit(kind, lr, dropout):
    name = f"{kind}_default" if (lr, dropout) == (.001, .1) else f"{kind}_lr{lr}_drop{dropout}_s42"
    command("train.py", "--model", kind, "--name", name, "--lr", lr,
            "--dropout", dropout, "--seed", 42)
    return name


def main():
    from freeze import main as freeze

    # The report compares the completed three-configuration budget for each
    # baseline. R0's optional D run is recorded only if it already exists.
    for kind in ("R0", "T0"):
        for lr, dropout in ((.001, .1), (.0005, .1), (.001, .2)):
            fit(kind, lr, dropout)
    freeze()
    selection = json.loads((RUNS / "selection.json").read_text(encoding="utf-8"))
    names = [selection["selected"][kind] for kind in ("R0", "T0")]
    for variant, parent in (("R1", "R0"), ("T1", "T0")):
        cfg = json.loads((RUNS / selection["selected"][parent] / "config.json").read_text(encoding="utf-8"))
        names.append(fit(variant, cfg["lr"], cfg["dropout"]))
    for name in names:
        command("evaluate.py", name)
    command("evaluate.py", "--bert", "--greedy-only", *names)
    freeze()
    command("report.py")


if __name__ == "__main__":
    main()
