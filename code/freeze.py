"""Freeze the validation-selected baseline configurations without extra seeds."""
import json

from figures import RUNS, load


GRID = (
    ("A", 0.001, 0.1),
    ("B", 0.0005, 0.1),
    ("C", 0.001, 0.2),
    ("D", 0.0005, 0.2),
)


def name(kind, lr, dropout):
    if (lr, dropout) == (0.001, 0.1):
        return f"{kind}_default"
    return f"{kind}_lr{lr}_drop{dropout}_s42"


def summary(kind, label, lr, dropout):
    folder = RUNS / name(kind, lr, dropout)
    if not folder.exists() or not (folder / "history.json").exists():
        return None
    config = load(folder / "config.json")
    history = load(folder / "history.json")
    best = max(history, key=lambda row: row["val_bleu4"])
    complete = (len(history) - best["epoch"] >= 5
                or len(history) == config["epochs"])
    return dict(label=label, name=folder.name, lr=lr, dropout=dropout,
                epochs=len(history), best_epoch=best["epoch"],
                best_val=best["val_bleu4"], complete=complete,
                parameters=config["params"])


def main():
    grid = {}
    selected = {}
    for kind in ("R0", "T0"):
        grid[kind] = [summary(kind, *item) for item in GRID]
        finished = [row for row in grid[kind] if row and row["complete"]]
        if not finished:
            raise RuntimeError(f"No completed tuning configuration for {kind}")
        best = max(finished, key=lambda row: row["best_val"])
        selected[kind] = best["name"]

    variants = {}
    for variant, parent in (("R1", "R0"), ("T1", "T0")):
        best = next(row for row in grid[parent] if row["name"] == selected[parent])
        folder = RUNS / name(variant, best["lr"], best["dropout"])
        if not (folder / "history.json").exists():
            continue
        config = load(folder / "config.json")
        history = load(folder / "history.json")
        peak = max(history, key=lambda row: row["val_bleu4"])
        complete = (len(history) - peak["epoch"] >= 5
                    or len(history) == config["epochs"])
        variants[variant] = dict(name=folder.name, parent=parent,
                                 complete=complete, epochs=len(history),
                                 best_epoch=peak["epoch"],
                                 best_val=peak["val_bleu4"],
                                 parameters=config["params"])
        if complete and (folder / "scores-greedy.json").exists():
            selected[variant] = folder.name

    payload = dict(grid=grid, selected=selected, variants=variants,
                   selection_rule="highest full-validation BLEU-4 among completed runs")
    (RUNS / "selection.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
