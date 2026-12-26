"""Descriptive same-information replay of the archived nonlinear MNIST grid."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom


SEEDS = (3101, 3102, 3103)
SHIFTS = (-45, -25, 25, 45)
BUDGETS = (.05, .10)
LEGACY = ("sharp", "norm", "spectral", "pairwise", "replay")
NEW = ("two_norm", "simple")
POLICIES = ("identity", "unrestricted", *LEGACY, *NEW)
N, M, ALPHA = 10000, 2000, .025 / 960
RAW_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def encode(images, weights):
    check(images.dtype == np.uint8 and images.shape[1:] == (28, 28), "Image schema")
    x = images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4), dtype=np.float32)
    x = np.ascontiguousarray(x.reshape(-1, 196) / np.float32(255))
    h = np.maximum(x @ weights[0] + weights[3], 0.)
    return np.maximum(h @ weights[1] + weights[4], 0.).astype(float)


def reconstruct(archive, mnist, networks):
    """Read bank labels only. Restrict test-image access to the calibration IDs."""
    check(file_hash(mnist) == RAW_SHA256, "Official MNIST checksum")
    with np.load(archive / "splits.npz", allow_pickle=False) as splits:
        bank, cal = splits["bank"], splits["old_pool_cal"]
        check(len(bank) == 4000 and len(np.unique(bank)) == len(bank), "Historical bank IDs")
        check(len(np.unique(cal)) == M and len(cal) == M, "Calibration IDs")
        check(np.array_equal(np.random.default_rng(829253).permutation(N)[:M], cal), "Calibration draw")
        check(not np.intersect1d(cal, splits["old_pool_probe"]).size, "Old split overlap")
        for name in ("train", "adapt", "new_probe"):
            check(not np.intersect1d(bank, splits[name]).size, "Bank overlaps another role")
    with np.load(mnist, allow_pickle=False) as raw:
        bank_images, bank_labels = raw["x_train"][bank], raw["y_train"][bank]
        cal_images = raw["x_test"][cal]
    sketches = {}
    for seed in SEEDS:
        with np.load(archive / f"weights_{seed}.npz", allow_pickle=False) as saved:
            w = [saved[f"p{i}"] for i in range(6)]
        c = w[2].T.astype(float)
        c -= c.mean(axis=0)
        bias = w[5].astype(float)
        bias -= bias.mean()
        h = encode(bank_images, w)
        logits = h @ c.T + bias
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        prob[np.arange(len(h)), bank_labels] -= 1
        directions = h * (prob @ c)
        lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        np.divide(directions, lengths, out=directions, where=lengths > 0)
        ids = np.random.default_rng([seed, 73219]).choice(len(h), size=8192, replace=True)
        mem = networks[seed]
        check(array_hash(ids.astype("<i8")) == mem["draw_ids_sha256"], "Archived memory RNG")
        z = directions[ids]
        vals, vecs = np.linalg.eigh(z.T @ z / len(z))
        q = vecs[:, -4:]
        check(abs(vals[-4] - vals[-5] - mem["gap"]) < 2e-7, "Eigenspace separation")
        check(abs(np.linalg.norm(c, 2) - mem["C_norm"]) < 2e-10, "Head norm")
        residual = np.linalg.norm(c - (c @ q) @ q.T, 2)
        check(abs(residual - mem["residual_empirical"]) < 2e-6, "Head residual")
        h = encode(cal_images, w)
        logits = h @ c.T + bias
        top = np.partition(logits, -2, axis=1)[:, -2:]
        margin = top[:, 1] - top[:, 0]
        scale = np.sqrt(2.) * np.linalg.norm(h, axis=1)
        normalized = np.divide(margin, scale, out=np.full_like(margin, np.inf), where=scale > 0)
        sketches[f"basis_{seed}"] = q
        sketches[f"margins_{seed}"] = np.sort(normalized)
    return sketches


@lru_cache(maxsize=None)
def upper(k):
    """Match the historical strict one-sided hypergeometric inversion."""
    lower, higher = k, N - M + k
    while lower < higher:
        mid = (lower + higher + 1) // 2
        if hypergeom.logcdf(k, N, mid, M) > np.log(ALPHA):
            lower = mid
        else:
            higher = mid - 1
    return (lower - k) / (N - M)


def head_caps(c, r, a):
    check(0 <= r <= c + 1e-12 and 0 <= a <= 1 + 1e-12, "Compression summary domain")
    if c == 0:
        return 0., 0.
    tau = min(r / c, 1.)
    a = min(a, 1.)
    b = np.sqrt(max(0., 1 - a * a))
    sharp = c if b <= tau else c * (a * np.sqrt(1 - tau * tau) + b * tau)
    return sharp, min(c, c * a + r)


def candidates(archive, grid, sketches, networks):
    """Use only fitted memory, rotation, adaptation CE and calibration fields."""
    candidates_by_group = defaultdict(list)
    for seed in SEEDS:
        q, margins = sketches[f"basis_{seed}"], sketches[f"margins_{seed}"]
        check(q.shape == (32, 4) and np.allclose(q.T @ q, np.eye(4), atol=1e-10), "Historical basis")
        check(margins.shape == (M,) and np.all(margins >= 0) and np.all(margins[1:] >= margins[:-1]), "Sorted margins")
        c, r = (networks[seed][key] for key in ("C_norm", "residual_empirical"))
        with np.load(archive / f"planes_{seed}.npz", allow_pickle=False) as rotations:
            for row in (x for x in grid if int(x["seed"]) == seed):
                shift, name, angle = int(row["shift"]), row["candidate"], float(row["angle"])
                w = rotations[f"shift_{shift}_{name}"]
                check(w.shape == (32, 32) and array_hash(w.astype("<f8")) == row["matrix_sha256"], "Rotation hash")
                s = 2 * abs(np.sin(angle / 2))
                a = sharp = simple = 0.
                if s:
                    u, sig, _ = np.linalg.svd(w - np.eye(32))
                    check(np.max(np.abs(sig[:2] - s)) < 1e-10 and sig[2] < 1e-10, "Rotation rank/spectrum")
                    singulars = np.linalg.svd(q.T @ u[:, :2], compute_uv=False)
                    check(abs(np.sum(singulars**2) - float(row["empirical_exposure"])) < 2e-6, "Archived plane overlap")
                    a = singulars[0]
                    sharp, simple = head_caps(c, r, a)
                else:
                    check(name == "identity" and np.array_equal(w, np.eye(32)), "Identity rotation")
                thresholds = {k: float(row["D_" + k]) for k in ("sharp", "norm", "spectral")}
                thresholds.update(two_norm=s * sharp, simple=s * simple)
                ordered = [thresholds[k] for k in ("spectral", "two_norm", "simple", "sharp", "norm")]
                check(np.all(np.diff(ordered) >= -2e-7), "Pointwise bound nesting")
                counts = {k: int(row["k_" + k]) for k in LEGACY}
                for key, d in thresholds.items():
                    count = int(np.searchsorted(margins, d + 1e-13, side="right")) if s else 0
                    if key in LEGACY:
                        check(count == counts[key], "Historical margin count mismatch")
                    counts[key] = count
                limits = {k: upper(count) if s else 0. for k, count in counts.items()}
                for k in LEGACY:
                    check(limits[k] == float(row["U_" + k]), "Historical hypergeometric limit mismatch")
                candidates_by_group[seed, shift].append(dict(
                    seed=seed, shift=shift, candidate=name, adapt_ce=float(row["adapt_ce"]),
                    head_norm=c, residual=r, overlap=a if s else "", chord=s,
                    **{"D_" + k: v for k, v in thresholds.items()},
                    **{"k_" + k: v for k, v in counts.items()}, **{"U_" + k: v for k, v in limits.items()}))
    check(set(candidates_by_group) == {(s, t) for s in SEEDS for t in SHIFTS}, "Setting coverage")
    check(all(len(rows) == len({r["candidate"] for r in rows}) == 17 for rows in candidates_by_group.values()), "Grid coverage")
    return candidates_by_group


def select(groups):
    selected = []
    for (seed, shift), rows in groups.items():
        check(rows[0]["candidate"] == "identity", "Historical tie order")
        for budget in BUDGETS:
            for policy in POLICIES:
                if policy == "identity":
                    options = [rows[0]]
                elif policy == "unrestricted":
                    options = rows
                else:
                    options = [r for r in rows if r["U_" + policy] <= budget]
                best = min(options, key=lambda r: r["adapt_ce"])
                selected.append(dict(seed=seed, shift=shift, budget=budget, policy=policy,
                                     candidate=best["candidate"], feasible_nonidentity=len(options) - 1,
                                     adapt_ce=best["adapt_ce"], screening_upper=best.get("U_" + policy, "")))
    return selected


def attach_outcomes(selections, grid, historical):
    """Join held-out results by immutable candidate after all decisions are frozen."""
    lookup = {(int(r["seed"]), int(r["shift"]), r["candidate"]): r for r in grid}
    old = {(int(r["seed"]), int(r["shift"]), float(r["budget"]), r["policy"]): r for r in historical}
    check(len(lookup) == 204 and len(old) == 168 and len(selections) == 216, "Replay cardinality")
    for chosen in selections:
        seed, shift, budget, method = (chosen[k] for k in ("seed", "shift", "budget", "policy"))
        if method not in NEW:
            registered = old[seed, shift, budget, method]
            check(chosen["candidate"] == registered["candidate"] and
                  chosen["feasible_nonidentity"] == int(registered["feasible_nonidentity"]), "Archived selection mismatch")
        row = lookup[seed, shift, chosen["candidate"]]
        for k in ("old_disagreements", "old_n", "new_n", "new_correct", "old_correct",
                  "old_correct_before", "old_correct_to_wrong", "old_wrong_to_correct"):
            chosen[k] = int(row[k])
        for k in ("new_ce", "new_accuracy_gain_pp", "new_ce_improvement", "old_fraction_changed"):
            chosen[k] = float(row[k])
        check(chosen["old_n"] == 8000 and chosen["new_n"] == 4000, "Test denominators")


def summarize(selections):
    out = []
    for method in POLICIES:
        for budget in BUDGETS:
            rows = [r for r in selections if r["policy"] == method and r["budget"] == budget]
            by_sharp = {(r["seed"], r["shift"]): r for r in selections if r["policy"] == "sharp" and r["budget"] == budget}
            feas = sum(r["feasible_nonidentity"] for r in rows)
            improved = sum(r["candidate"] != "identity" and r["new_ce_improvement"] > 1e-12 and
                           r["old_fraction_changed"] <= budget for r in rows)
            out.append(dict(policy=method, budget=budget, settings=len(rows), feasible_nonidentity_total=feas,
                            different_selection_vs_sharp=sum(r["candidate"] != by_sharp[r["seed"], r["shift"]]["candidate"] for r in rows),
                            nonidentity=sum(r["candidate"] != "identity" for r in rows), useful=improved,
                            mean_new_accuracy_gain_pp=float(np.mean([r["new_accuracy_gain_pp"] for r in rows])),
                            mean_new_ce_improvement=float(np.mean([r["new_ce_improvement"] for r in rows])),
                            max_old_disagreement_pct=100 * max(r["old_fraction_changed"] for r in rows),
                            observed_violations=sum(r["old_fraction_changed"] > budget for r in rows)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--mnist", type=Path)
    inputs.add_argument("--features", type=Path)
    p.add_argument("--export-features", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    archive = args.archive
    networks = {int(x["seed"]): x["memory"] for x in json.loads((archive / "networks.json").read_text())}
    check(set(networks) == set(SEEDS), "Archived network coverage")
    if args.mnist:
        sketches = reconstruct(archive, args.mnist, networks)
    else:
        with np.load(args.features, allow_pickle=False) as saved:
            sketches = {k: saved[k] for k in saved.files}
    check(set(sketches) == {k + str(s) for s in SEEDS for k in ("basis_", "margins_")}, "Summary keys")
    grid = read_csv(archive / "candidate_grid.csv")
    groups = candidates(archive, grid, sketches, networks)
    chosen = select(groups)
    attach_outcomes(chosen, grid, read_csv(archive / "selected.csv"))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.export_features:
        np.savez_compressed(args.export_features, **sketches)
    write_csv(args.out / "candidate_bounds.csv", [r for group in groups.values() for r in group])
    write_csv(args.out / "selections.csv", chosen)
    write_csv(args.out / "summary.csv", summarize(chosen))
    print("Verified 204 candidate rows, 168 historical selections, 48 retrospective selections.")


if __name__ == "__main__":
    main()
