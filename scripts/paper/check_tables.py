"""Recompute CARTA metrics by configuration from test confusion matrices."""
import argparse
import json
import math
import statistics
from pathlib import Path

if __package__:
    from . import design
else:
    import design

ARMS = design.ARMS
DATASETS = design.DATASETS
MAIN_STAGE = design.MAIN_STAGE
SEEDS = design.SEEDS
TABLE_VARIANTS = design.TABLE_VARIANTS


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def pool(matrices):
    mats = list(matrices)
    check(mats, "Empty set of confusion matrices")
    n = len(mats[0])
    for mat in mats:
        check(n > 0 and len(mat) == n and all(len(row) == n for row in mat), "Incompatible matrices")
        check(all(type(x) is int and x >= 0 for row in mat for x in row), "Invalid count")
    return [[sum(m[i][j] for m in mats) for j in range(n)] for i in range(n)]


def scores(m):
    support = list(map(sum, m))
    pred = list(map(sum, zip(*m)))
    diag = [row[i] for i, row in enumerate(m)]
    union = [a + b - c for a, b, c in zip(support, pred, diag)]

    def avg(den):
        return statistics.mean(100 * n / d for n, d in zip(diag, den) if d)

    check(sum(support) > 0, "No labeled test points")
    return (avg(union), avg(support), 100 * sum(diag) / sum(support))


def record(ds, key, fold, seed, stage_root, paper_root):
    trial = f"fold{fold}_seed{seed}"
    if key not in TABLE_VARIANTS:
        raise ValueError(f'Unknown table configuration: {key}')
    if key in ARMS:
        p = paper_root / ds / key / trial / "test.json"
        r = json.loads(p.read_text())
        cfg = json.loads((p.parent / "config.json").read_text())
        aux, opts = ARMS[key]
        check(cfg["paper_control"] == dict(name=key, aux=aux, model=opts), p)
        check((r["dataset"], r["arm"], r["fold"], r["seed"], r["split"]) ==
              (ds, key, fold, seed, "test"), p)
        check((r["step"], r["code_hash"], r["scenes"]) ==
              (cfg["steps"], cfg["code_hash"], cfg["test"]), p)
        stage = MAIN_STAGE
    else:
        p = stage_root / ds / key / trial / "result.json"
        r = json.loads(p.read_text())
        cfg = r["config"]
        check(cfg.get("paper_control") is None, p)
        check(r.get("status") == "measured", p)
        if "auxiliary_weight" not in cfg:
            check(cfg["loss"].startswith("0.8 final CE + 0.2 local CE"), p)
        if (p.parent / "config.json").is_file():
            check(cfg == json.loads((p.parent / "config.json").read_text()), p)
        stage = key
        aux = 0.0 if key == "local" else design.AUX_WEIGHT
    if stage in ("candidates", MAIN_STAGE):
        expected = design.model_options(cfg.get("paper_control"))
        check(cfg.get("model_options", expected) == expected, p)
        check(all(cfg.get(k, v) == v for k, v in expected.items()), p)
    check(cfg.get("auxiliary_weight", aux) == aux, p)
    check(cfg["checkpoint"] == "fixed final update" and cfg["region_divisions"] == [2, 4], p)
    check((cfg["batch"], cfg["points"], cfg["grid_metres"]) == (2, 2048, 0.02), p)
    check(bool(cfg.get("code_hash")), p)
    check((cfg["dataset"], cfg["stage"], cfg["fold"], cfg["seed"]) ==
          (ds, stage, fold, seed), p)
    check(cfg["steps"] == (640 if ds == "hera" else 3200), p)
    check(len(set(cfg["test"])) == len(cfg["test"]), p)
    check(set(cfg["test"]) == set(r["per_scene"]) and
          not set(cfg["test"]).intersection(cfg["train"] + cfg["validation"]), p)
    m = r["metrics"]["confusion"]
    check(m == pool(sc["confusion"] for sc in r["per_scene"].values()), p)
    check(len(m) == (10 if ds == "imagespc" else 5), p)
    check(list(map(sum, m)) == r["metrics"]["support"], p)
    check(all(math.isclose(v, r["metrics"][k], abs_tol=1e-5)
              for k, v in zip(("mIoU", "mAcc", "OA"), scores(m))), p)
    mech = r.get("mechanism", {})
    if key == "no_gate" and "gated_raw_points" in mech:
        check(mech["gated_raw_points"] == sum(map(sum, m)), p)
    if key == "no_gate" and "mean_gate" in mech:
        check(mech["mean_gate"] == 1, p)
    if key in (MAIN_STAGE, "candidates"):
        check(0 <= mech["mean_gate"] <= 1, p)
        check(0 <= mech["gated_raw_points"] <= sum(map(sum, m)), p)
    return p, cfg, r


def collect(stage_root, paper_root, keys, datasets=DATASETS):
    out, matched = {}, {}
    for ds in datasets:
        for key in keys:
            for seed in SEEDS:
                scenes = set()
                folds = []
                for fold in range(5 if ds == "imagespc" else 1):
                    p, cfg, r = record(ds, key, fold, seed, stage_root, paper_root)
                    sig = (cfg["train"], cfg["validation"], cfg["test"], r["metrics"]["support"])
                    check(matched.setdefault((ds, fold), sig) == sig, p)
                    check(not scenes.intersection(cfg["test"]), p)
                    scenes.update(cfg["test"])
                    folds.append(r)
                check(len(scenes) == (1 if ds == "hera" else 5), ds)
                out[ds, key, seed] = scores(pool(x["metrics"]["confusion"] for x in folds))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-root", type=Path, default=Path("carta/runs"))
    ap.add_argument("--paper-root", type=Path, default=design.ROOT / "runs")
    ap.add_argument("--main-only", action="store_true", help="Evaluate only the gated CARTA configuration")
    ap.add_argument("--dataset", choices=DATASETS)
    args = ap.parse_args()
    keys = (MAIN_STAGE,) if args.main_only else TABLE_VARIANTS
    datasets = [args.dataset] if args.dataset else DATASETS
    values = collect(args.stage_root, args.paper_root, keys, datasets)
    print("Dataset | Run key | Gate | mIoU | mAcc | OA   (%, mean +/- sample SD)")
    for ds in datasets:
        for key in keys:
            samples = [values[ds, key, s] for s in SEEDS]
            cells = [f"{statistics.mean(c):.2f} +/- {statistics.stdev(c):.2f}" for c in zip(*samples)]
            gate = "n/a" if key in ("local", "regions") else ("off" if key == "no_gate" else "on")
            print(" | ".join([ds, key, gate, *cells]))


if __name__ == "__main__":
    main()
