"""Reproduce the optional CO response and its grouped, nested ablations.

Run from the repository root using python -m tools.fit_pose_response ARCHIVE NEW_DIR.
Only a fitted scalar/vector response table is needed for offline workbench use.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from scipy.linalg import solve

from adsorption_support.pose_correction import (
    ACTIONS, NEIGHBORS, VERSION, angle, assess, decompose, distances, evidence, features, image_vectors, norm, rms,
    coordination_review, support_veto,
)
from tools.pose_archive import ARCHIVE_MD5, COHORT_SHA256, archive_pairs


def observed_motion(first, last, cell):
    """Same C image for the molecule; reconstruct both bonds across cell edges."""
    dc = image_vectors(last[-2] - first[-2], cell)
    a = image_vectors(first[-1] - first[-2], cell)
    b = image_vectors(last[-1] - last[-2], cell)
    return np.array([dc, dc + b - a])


def fit(basis, kernel, motion):
    """Return B_j^T beta_j, so prediction needs no historical atomic coordinates."""
    y = np.stack([motion.mean(axis=1), .5 * (motion[:, 1] - motion[:, 0])], axis=-1)
    matrix = np.einsum("ij,iaq,jbq->iajb", kernel, basis, basis, optimize=True)
    matrix = matrix.reshape(3 * len(basis), -1)
    matrix.flat[::len(matrix)+1] += .1
    beta = solve(matrix, y.reshape(-1, 2), assume_a="pos")
    return np.einsum("iaq,iak->iqk", basis, beta.reshape(-1, 3, 2))


def forecast(basis, kernel, response, bond):
    prediction = np.einsum("ij,iaq,jqk->iak", kernel, basis, response, optimize=True)
    return decompose(prediction, bond)


def calibrate(x, basis, motion, bond, groups, adaptive):
    """Only outer training rows are passed in. Each neighbor gain is group-held-out."""
    k = np.exp(-.5 * distances(x, x, adaptive=adaptive))
    gains = np.empty((len(x), len(ACTIONS)))
    for held in np.unique(groups):
        test = groups == held
        train = ~test
        beta = fit(basis[train], k[train][:, train], motion[train])
        trials = forecast(basis[test], k[test][:, train], beta, bond[test])
        gains[test] = rms(motion[test])[:, None] - rms(trials - motion[test, None])
    return fit(basis, k, motion), gains


def held_sets(metals, paths, split):
    groups = paths if split == "path" else metals
    for value in np.unique(groups):
        test = groups == value
        if split == "crossed":
            for path in np.unique(paths[test]):
                yield ~test & (paths != path), test & (paths == path), groups
        else:
            yield ~test, test, groups


def matched_actions(review):
    """Restrict the action set after one identical geometry, dedup and support pass.

    Receives only the prediction review; no held-out endpoint or observed error.
    All arms retain the original when no allowed action has enough evidence.
    """
    choices = {"original": "original"}
    supported = review["environment"]["supported"]
    for key in ACTIONS:
        v = review["variants"][key]
        eligible = v["allowed"] and not v["duplicate"] and not support_veto(supported, v["gain"], v["votes"])
        choices[key] = key if eligible else "original"
    chosen = review["suggestion"]
    if choices[chosen] != chosen:
        raise ValueError("拆分决策与对应单项的支持或几何门不一致。")
    choices["decomposed"] = chosen
    return choices


def evaluate(pairs, env, x, basis, motion, bond, metals, paths, split, adaptive):
    rows = [None] * len(pairs)
    for train, test, groups in held_sets(metals, paths, split):
        response, gains = calibrate(x[train], basis[train], motion[train], bond[train], groups[train], adaptive)
        d2 = distances(x[test], x[train], adaptive=adaptive)
        trials = forecast(basis[test], np.exp(-.5 * d2), response, bond[test])
        for i, proposals, dist in zip(np.flatnonzero(test), trials, d2, strict=True):
            p = pairs[i]
            slab = Structure(p.cell, [p.metal] * (len(p.initial)-2), p.initial[:-2], coords_are_cartesian=True)
            matching = np.isclose(x[train, 6], x[i, 6])
            support = evidence(dist, gains, matching)
            review = assess(slab, env[i], proposals, *support)
            matched = matched_actions(review)
            coverage = coordination_review(x[i], x[train], review["suggestion"])
            # Reproduce the initial study's broader neighborhood as an ablation.
            near = np.argsort(dist, kind="stable")[:NEIGHBORS]
            broad = assess(slab, env[i], proposals, gains[near].mean(axis=0),
                           (gains[near] > 1e-8).sum(axis=0), support[2])
            j = broad["variants"]["joint"]
            # Original policy predates numerical deduplication and the support radius.
            ok = j["allowed"] or j["duplicate"]
            old = "joint" if ok and j["gain"] >= .01 and j["votes"] >= 8 else "original"
            # Labels are first used after the proposals and all policies are frozen.
            actions = dict(zip(ACTIONS, proposals, strict=True), original=np.zeros((2, 3)))
            error = {k: float(rms(a - motion[i])) for k, a in actions.items()}
            final = actions[review["suggestion"]]
            observed = bond[i] + motion[i, 1] - motion[i, 0]
            rows[i] = dict(id=int(i+1), metal=p.metal, path=p.source, sha256=p.digest, error=error,
                           matched=matched, coordination_review=coverage, joint_only=old,
                           broad=broad["suggestion"], broad_matching=int(matching[near].sum()),
                           anchor0=float(norm(motion[i, 0])),
                           anchor=float(norm(final[0] - motion[i, 0])), axis0=float(angle(bond[i], observed)),
                           axis=float(angle(bond[i] + final[1] - final[0], observed)), **review)
    return rows


def review_breakdown(rows):
    """Account for the frozen decision first, then score each *fixed* alternative.

    A coordination warning can overlap another veto. Only assign it as the
    reason to stay if it actually changed an otherwise eligible suggestion.
    """
    def outcome(row):
        coverage = row["coordination_review"]
        if not any(v["allowed"] for v in row["variants"].values()):
            return "no_distinct_geometry"
        if not row["environment"]["supported"]:
            return "too_few_references" if coverage["references"] < NEIGHBORS else "sparse_neighborhood"
        if row["suggestion"] == "original":
            return "gain_or_votes"
        return "review_abstains" if coverage["review_suggestion"] == "original" else "move"

    decisions = [(r, outcome(r)) for r in rows]
    margin = .01  # Descriptive RMSD difference in Å, never used to choose an action.

    def group(items):
        counts = Counter(label for _, label in items)
        coverage = sum(not r["coordination_review"]["within_bounds"] for r, _ in items)
        kept = [r for r, label in items if label != "move"]
        stress = {}
        for action in ACTIONS:
            gains = np.asarray([r["error"]["original"] - r["error"][action]
                                for r in kept if r["variants"][action]["allowed"]])
            stress[action] = dict(comparable=len(gains), better=int((gains >= margin).sum()),
                                  worse=int((gains <= -margin).sum()),
                                  mean_gain_A=float(gains.mean()) if len(gains) else None)
        return dict(n=len(items), outside=coverage, outcomes=counts, kept=len(kept), fixed_on_kept=stress)

    contacts = sorted({r["environment"]["coordination"] for r, _ in decisions})
    return dict(margin_A=margin, overall=group(decisions), by_c_contacts={
        str(n): group([(r, label) for r, label in decisions if r["environment"]["coordination"] == n])
        for n in contacts})


def summarize(rows, metals):
    masks = [metals == m for m in np.unique(metals)]
    rng = np.random.default_rng(20261213)
    draws = rng.integers(0, len(masks), size=(10000, len(masks)))
    baseline = np.array([r["error"]["original"] for r in rows])

    def stats(err, ref=baseline):
        gain = ref - err
        avg = np.array([gain[m].mean() for m in masks])
        bounds = np.quantile(avg[draws].mean(axis=1), [.025, .975])
        return dict(mean=err.mean(), p90=np.quantile(err, .9), metal_gain=avg.mean(), interval=bounds.tolist(),
                    better=int((gain > 1e-8).sum()), worse=int((gain < -1e-8).sum()))

    joint_only = np.array([r["error"][r["joint_only"]] for r in rows])
    broad = np.array([r["error"][r["broad"]] for r in rows])
    split = np.array([r["error"][r["suggestion"]] for r in rows])
    blocked = [r for r in rows if not r["variants"]["joint"]["allowed"]
               and not r["variants"]["joint"]["duplicate"]]
    rescued = [r for r in blocked if any(v["allowed"] for v in r["variants"].values())]
    matched = {}
    for arm in ("original", *ACTIONS, "decomposed"):
        choices = [r["matched"][arm] for r in rows]
        errors = np.array([r["error"][choice] for r, choice in zip(rows, choices, strict=True)])
        matched[arm] = dict(actions=Counter(choices), suggested=len(rows) - choices.count("original"),
                            gain=float((baseline - errors).mean()), **stats(errors))
        if arm in ACTIONS:
            variants = [r["variants"][arm] for r in rows]
            matched[arm].update(comparable=sum(v["allowed"] for v in variants),
                                duplicate=sum(v["duplicate"] for v in variants),
                                hard_veto=sum(not v["allowed"] and not v["duplicate"] for v in variants))
    joint_matched = np.array([r["error"][r["matched"]["joint"]] for r in rows])
    coverage = [r["coordination_review"] for r in rows]
    reviewed = np.array([r["error"][c["review_suggestion"]] for r, c in zip(rows, coverage, strict=True)])
    caution = dict(outside=sum(not c["within_bounds"] for c in coverage),
                   changed_ids=[r["id"] for r, c in zip(rows, coverage, strict=True)
                                if c["review_suggestion"] != c["model_suggestion"]],
                   vs_frozen=stats(reviewed, split), vs_original=stats(reviewed))
    return dict(matched=matched, coordination_review=caution, review_breakdown=review_breakdown(rows),
                decomposed_vs_matched_joint=stats(split, joint_matched),
                original=stats(baseline), raw_joint=stats(np.array([r["error"]["joint"] for r in rows])),
                joint_only=stats(joint_only), broad=stats(broad), independent=stats(split),
                vs_joint_only=stats(split, joint_only), vs_broad=stats(split, broad),
                actions=Counter(r["suggestion"] for r in rows), veto=len(blocked),
                comparable=[r["id"] for r in rescued], suggested=[r["id"] for r in rescued
                                                                  if r["suggestion"] != "original"],
                near_changed=sum(r["suggestion"] != "original" and r["error"]["original"] < .02 for r in rows),
                **{key: np.mean([r[key] for r in rows]) for key in ("anchor0", "anchor", "axis0", "axis")})


def trajectory_sensitivity(pairs, rows):
    """Stratify *after* freezing review decisions. Do not refit or drop any row."""
    groups = {"all_in_window": [], "outside_window": []}
    for pair, row in zip(pairs, rows, strict=True):
        if pair.digest != row["sha256"]:
            raise ValueError("轨迹核对与留出结果顺序不一致。")
        key = "outside_window" if pair.frame_check["outside_frames"] else "all_in_window"
        choice = row["coordination_review"]["review_suggestion"]
        groups[key].append(row["error"]["original"] - row["error"][choice])
    return {key: dict(n=len(gains), mean_gain_A=float(np.mean(gains)) if gains else None,
                      better=sum(g > 1e-8 for g in gains), worse=sum(g < -1e-8 for g in gains))
            for key, gains in groups.items()}


def run(pairs, out):
    out.mkdir(parents=True, exist_ok=False)
    env = [features(p.metal, p.initial, p.cell) for p in pairs]
    x = np.array([e.scalar for e in env])
    basis = np.array([e.basis for e in env])
    motion = np.array([observed_motion(p.initial, p.last, p.cell) for p in pairs])
    bond = np.array([e.pos[1] - e.pos[0] for e in env])
    metals = np.array([p.metal for p in pairs])
    paths = np.array([p.source.split("/")[1] for p in pairs])
    summary = {}
    sensitivity = {}

    def save(name, data):
        with (out / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            f.write("\n")

    for split in ("metal", "path", "crossed"):
        for adaptive in (False, True):
            key = split + ("_local" if adaptive else "_base")
            rows = evaluate(pairs, env, x, basis, motion, bond, metals, paths, split, adaptive)
            save(key, rows)
            summary[key] = summarize(rows, metals)
            sensitivity[key] = trajectory_sensitivity(pairs, rows)
            print(key, summary[key]["independent"], summary[key]["actions"], flush=True)
    save("summary", summary)
    save("trajectory_audit", dict(
        cohort_sha256=COHORT_SHA256, frames=sum(p.frame_check["frames"] for p in pairs),
        outside_frames=sum(len(p.frame_check["outside_frames"]) for p in pairs),
        shell_changes=Counter(p.frame_check["shell_change"] for p in pairs),
        review_sensitivity=sensitivity,
        trajectories=[dict(id=i, sha256=p.digest, **p.frame_check) for i, p in enumerate(pairs, 1)]))
    # Only after validation, fit a separate compact response for the application.
    coeff, gains = calibrate(x, basis, motion, bond, metals, True)
    meta = dict(version=VERSION, source="Klumpers, Hensen & Filot, 10.5281/zenodo.18944140",
                license="CC-BY-4.0", archive_md5=ARCHIVE_MD5, cohort_sha256=COHORT_SHA256)
    # One item per line in each array makes future numerical changes reviewable.
    with (out / "co_pose_response.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(meta, indent=2)[:-2])
        for name, array in (("features", x), ("response", coeff), ("gains", gains)):
            stream.write(f',\n  "{name}": [\n    ')
            stream.write(",\n    ".join(json.dumps(row, allow_nan=False) for row in array.tolist()))
            stream.write("\n  ]")
        stream.write("\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("new_dir", type=Path)
    args = parser.parse_args()
    run(archive_pairs(args.archive), args.new_dir)
