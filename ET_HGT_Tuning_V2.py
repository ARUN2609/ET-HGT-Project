#!/usr/bin/env python3
"""Versioned ET-HGT development tuning on the original, protected splits."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

import ET_HGT_Complete_Implementation_Phases_0_16 as et


ROSTER = {
    "icu2012": {
        "reference": {"variant": "adaptive", "width": 48, "lr": .0008, "weight_decay": .0001},
        "small_regularized": {"variant": "adaptive", "width": 24, "lr": .0006, "weight_decay": .002},
        "lower_rate": {"variant": "adaptive", "width": 48, "lr": .0003, "weight_decay": .001},
        "weighted": {"variant": "weighted", "width": 32, "lr": .0006, "weight_decay": .001},
        "focal": {"variant": "focal", "width": 32, "lr": .0006, "weight_decay": .001},
    },
    "sepsis2019": {
        "compact_reference": {"variant": "adaptive", "width": 16, "lr": .0008, "weight_decay": .0001},
        "compact_focal": {"variant": "focal", "width": 16, "lr": .0008, "weight_decay": .001},
    },
}
SEEDS = (42, 43, 44)
BASE = Path(__file__).resolve().parent


class TuningRun(et.Run):
    def __init__(self, args):
        self.prior = Path(args.prior).resolve()
        super().__init__(args)
        et.require(self.prior != self.out and self.prior not in self.out.parents,
                   "Use an independent versioned output directory.")
        source_state = et.read_json(self.prior / "EXECUTION_STATE.json")
        et.require(all(source_state["phase_status"][str(n)] == "VALIDATED" for n in range(10)),
                   "The prior run is missing an input gate.")
        if args.data_root is None:
            self.root = Path(source_state["data_root"]).resolve()
            self.state["data_root"] = str(self.root)
        et.require(self.root is None or (self.root != self.out and self.root not in self.out.parents),
                   "The output directory must be outside the clinical source dataset.")
        self.state["phase_results"] = {str(n): source_state["phase_results"][str(n)] for n in range(10)}
        self.prior_state = source_state

    def folder(self, phase):
        return self.prior / f"phase{phase:02d}" if phase < 10 else super().folder(phase)


def verify_inputs(run, dataset):
    for phase, sub, names in (
        (2, "splits", ("split_manifest.csv",)),
        (3, dataset, ("train_preprocessor.json", "train.npz", "validation.npz")),
    ):
        folder = run.folder(phase) / sub
        record = et.read_json(folder / "result.json")
        et.require(run.prior_state["steps"][f"P{phase:02d}/{sub}"]["artifacts"] == record["artifacts"],
                   "Prior step and artifact manifest differ.")
        for name in names:
            et.require(et.file_hash(folder / name) == record["artifacts"][name],
                       f"Prior input digest differs for {dataset}/{name}.")
    return {str(n): run.state["phase_results"][str(n)] for n in (2, 3)}


def configurations(dataset):
    common = {"batch": 24 if dataset == "icu2012" else 64,
              "epochs": 16 if dataset == "icu2012" else 8,
              "patience": 5 if dataset == "icu2012" else 3, "beta": .1,
              "checkpoint_steps": 300}
    result = {name: {**common, **value} for name, value in ROSTER[dataset].items()}
    if dataset == "icu2012":
        result["reference"]["batch"] = 12
    return result


def freeze_protocol(run, dataset, inputs):
    value = {"dataset": dataset, "design": "development-only hyperparameter evaluation",
             "fit_population": "original patient-grouped training set",
             "selection_population": "original patient-grouped development validation set",
             "target": "24-hour ICU mortality" if dataset == "icu2012" else "hourly sepsis labels",
             "metric": "average precision (AUPRC)", "confirmatory_seeds": list(SEEDS),
             "screening_seed": SEEDS[0], "search": configurations(dataset),
             "selection_rule": "highest screening validation AUPRC, alphabetical profile on ties",
             "reuse_verified_reference": dataset == "icu2012",
             "uncertainty": "paired patient bootstrap; validation analyses are exploratory",
             "inputs": inputs, "model_source_file_sha256": et.file_hash(Path(et.__file__)),
             "held_out_outcomes": "sealed; this development search does not release them"}
    path = run.out / dataset / "TUNING_PROTOCOL.json"
    if path.exists():
        et.require(value == et.read_json(path), "Development protocol changed. Start a new versioned output.")
    else:
        et.write_json(path, value)
    return value


def run_training(run, dataset, name, config, seed):
    variant = config["variant"]
    cli = copy.copy(run.args)
    for parameter, value in config.items():
        setattr(cli, parameter, value)
    prior_cli = run.args
    try:
        run.args = cli
        run.update(current_dataset=dataset, current_profile=name, current_subtask="development training")
        return et.train_neural(run, dataset, variant, seed)
    finally:
        run.args = prior_cli


def reference_runs(run, dataset, variant="adaptive"):
    results = {}
    for path in sorted((run.prior / "models").glob(f"{dataset}_{variant}_s*_full_*/result.json")):
        row = et.read_json(path)
        if row["status"] != "VALIDATED":
            continue
        seed = row["seed"]
        et.require(seed not in results, "More than one prior model matches a reference seed.")
        et.require(all(et.file_hash(path.parent / f) == row["artifacts"][f]
                       for f in ("best.pt", "config.json", "validation_predictions.csv", "training_history.csv")),
                   "Earlier reference run failed manifest validation.")
        results[seed] = row
    return results


def training_path(run, record):
    local = run.out / "models" / record["run_id"]
    return local if local.is_dir() else run.prior / "models" / record["run_id"]


def persist_roster(run, dataset, rows, stage, chosen=None):
    result = {"stage": stage, "dataset": dataset, "selected_profile": chosen,
              "trials": [{"profile": p, "seed": r["seed"], "run_id": r["run_id"],
                          "artifact_path": str(training_path(run, r)), "result": r} for p, r in rows]}
    et.write_json(run.out / dataset / "DEVELOPMENT_RESULTS.json", result)
    return result


def tune(run, dataset):
    protocol = freeze_protocol(run, dataset, verify_inputs(run, dataset))
    profile = protocol["search"]
    if dataset == "icu2012":
        historical = reference_runs(run, dataset)
        et.require(set(SEEDS) <= set(historical), "Prior adaptive references missing confirmation seeds.")
        ref_name = "reference"
    else:
        historical = {}
        ref_name = "compact_reference"
    screening = []
    for name, config in profile.items():
        if name == ref_name and historical:
            result = historical[SEEDS[0]]
        else:
            result = run_training(run, dataset, name, config, SEEDS[0])
        screening.append((name, result))
        persist_roster(run, dataset, screening, "screening")
    chosen = min(screening, key=lambda row: (-row[1]["metrics"]["auprc"], row[0]))[0]
    rows = list(screening)
    for seed in SEEDS[1:]:
        reference = historical[seed] if historical else run_training(run, dataset, ref_name, profile[ref_name], seed)
        rows.append((ref_name, reference))
        if chosen != ref_name:
            rows.append((chosen, run_training(run, dataset, chosen, profile[chosen], seed)))
        persist_roster(run, dataset, rows, "seed confirmation", chosen)
    run.update(current_dataset=dataset, current_profile=chosen, current_subtask="development tuning completed")
    return persist_roster(run, dataset, rows, "complete", chosen)


def repeat_icu_lower_rate(run):
    dataset = "icu2012"
    verify_inputs(run, dataset)
    folder = run.out / dataset
    initial = et.read_json(folder / "DEVELOPMENT_RESULTS.json")
    et.require(initial["stage"] == "complete", "Complete the original screening and replication first.")
    profile = "lower_rate"
    config = configurations(dataset)[profile]
    protocol = {"profile": profile, "additional_seeds": list(SEEDS[1:]),
                "purpose": "Exploratory stability check of the lower learning rate on the original validation split",
                "selection_from_initial_screen_unchanged": initial["selected_profile"]}
    path = folder / "EXPLORATORY_REPEAT_PROTOCOL.json"
    if path.exists():
        et.require(et.read_json(path) == protocol, "The registered exploratory repeat changed.")
    else:
        et.write_json(path, protocol)
    reference = next(row["result"] for row in initial["trials"] if row["profile"] == profile)
    rows = [reference]
    for seed in SEEDS[1:]:
        rows.append(run_training(run, dataset, profile, config, seed))
        st = "complete" if len(rows) == len(SEEDS) else "in progress"
        result = {"stage": st, "profile": profile, "runs": [
            {"profile": profile, "seed": row["seed"], "run_id": row["run_id"],
             "artifact_path": str(training_path(run, row)), "result": row} for row in rows
        ]}
        et.write_json(folder / "EXPLORATORY_REPEAT_RESULTS.json", result)
    print(path, flush=True)


def prior_baseline(run, dataset, variant):
    name = f"{dataset}_{variant}"
    path = run.prior / "phase10" / name / "validation_predictions.csv"
    receipt = run.prior_state["steps"][f"P10/{name}"]["artifacts"]
    et.require(et.file_hash(path) == receipt[path.name], "Prior baseline hash differs.")
    return pd.read_csv(path)


def load_predictions(row):
    path = Path(row["artifact_path"]) / "validation_predictions.csv"
    result = row["result"]
    et.require(et.file_hash(path) == result["artifacts"][path.name], "Validation predictions changed.")
    frame = pd.read_csv(path)
    scores = et.classification_metrics(frame.label, frame.probability)
    for metric in ("auprc", "auroc", "brier"):
        et.require(np.isclose(scores[metric], result["metrics"][metric], atol=1e-10),
                   f"Replayed {metric} differs for {row['run_id']}.")
    return frame, scores


def ensemble_predictions(frames):
    if len(frames) == 1:
        return frames[0].copy()
    keys = ["patient_key", "cutoff_hour"]
    first = frames[0].sort_values(keys).reset_index(drop=True)
    members = []
    for frame in frames:
        current = frame.sort_values(keys).reset_index(drop=True)
        et.require(first[keys + ["label"]].equals(current[keys + ["label"]]),
                   "Cannot ensemble unmatched validation predictions.")
        members.append(current.probability.to_numpy())
    output = first.copy()
    output["probability"] = np.mean(members, axis=0)
    probability = output.probability.clip(1e-8, 1 - 1e-8)
    output["logit"] = np.log(probability) - np.log1p(-probability)
    return output


def describe_accuracy(scores):
    n = scores["tp"] + scores["tn"] + scores["fp"] + scores["fn"]
    return (scores["tp"] + scores["tn"]) / n


def split_validation_calibration(frame, dataset, seed):
    from sklearn.model_selection import train_test_split

    group_label = frame.groupby("patient_key", sort=True).label.max()
    fitting, evaluation = train_test_split(group_label.index.to_numpy(), test_size=.5,
                                          stratify=group_label.to_numpy(), random_state=seed)
    calibration = frame[frame.patient_key.isin(fitting)]
    measured = frame[frame.patient_key.isin(evaluation)]
    et.require(set(calibration.patient_key).isdisjoint(set(measured.patient_key)),
               "Calibration and measurement patient sets overlap.")
    policy = et.fit_validation_policy(calibration, dataset)
    _, reliability, scores = et.scores_with_policy(measured, policy, dataset)
    record = {"calibration_patients": len(fitting), "measurement_patients": len(evaluation),
              "threshold": policy["threshold"], "temperature": policy["temperature"],
              "accuracy": describe_accuracy(scores), "brier": scores["brier"],
              "raw_brier": scores["raw_brier"], "ece": scores["ece_15_equal_width_bins"],
              "auprc": scores["auprc"], "auroc": scores["auroc"],
              "sensitivity": scores["sensitivity"], "specificity": scores["specificity"],
              "precision": scores["precision"], "f1": scores["f1"],
              "utility": scores.get("utility"),
              "false_alerts_per_100_hours": scores.get("false_alerts_per_100_hours")}
    return record, reliability


def transformed_icu(raw, minutes, meta, validation):
    cutoffs = np.arange(1, raw.shape[1] + 1) * 60
    types = np.asarray(meta["types"])
    rows = [et.transform_history(values, stamps, cutoffs, meta, types)[:3]
            for values, stamps in zip(raw, minutes)]
    return {**validation, **{k: np.concatenate(parts)
                            for k, parts in zip(("x", "mask", "age"), zip(*rows))}}


def score_model(run, row, data):
    torch = et.torch
    folder = Path(row["artifact_path"])
    metrics = row["result"]
    for name in ("best.pt", "config.json"):
        et.require(et.file_hash(folder / name) == metrics["artifacts"][name],
                   "Tuned checkpoint or configuration failed its digest check.")
    model, metadata, cfg, columns, horizons = et.frozen_neural(run, folder, "icu2012", torch.device("cpu"))
    prediction, _, latency = et.neural_predictions(model, data, np.arange(len(data["keys"])),
                        cfg["batch"], torch.device("cpu"), "icu2012", None, metadata, columns, horizons)
    return prediction, latency


def icu_robustness(run, selected, frames, n_boot):
    validation = et.load_npz(run.folder(3) / "icu2012" / "validation.npz")
    raw_data = et.load_npz(run.folder(0) / "icu2012_A" / "observed.npz")
    index = {key: i for i, key in enumerate(raw_data["keys"])}
    locations = [index[key] for key in validation["keys"]]
    raw = raw_data["x"][locations, :24]
    minutes = raw_data["minute"][locations, :24]
    observed = np.isfinite(raw)
    draws = np.random.default_rng(20261121).random(raw.shape)
    meta = et.read_json(run.folder(3) / "icu2012" / "train_preprocessor.json")
    scores = []
    for rate in (.1, .2, .3):
        removed = (draws < rate) & observed
        matrix = transformed_icu(np.where(removed, np.nan, raw), minutes, meta, validation)
        for row in selected:
            baseline = frames[row["run_id"]]
            perturbed, elapsed = score_model(run, row, matrix)
            change = et.cluster_statistics(perturbed, baseline, repetitions=n_boot)["auprc"]
            scores.append({"seed": row["seed"], "nominal_missingness": rate,
                           "actual_removed_fraction": removed.sum() / observed.sum(),
                           "patients": len(matrix["keys"]),
                           "auprc": et.classification_metrics(perturbed.label, perturbed.probability)["auprc"],
                           "delta_auprc": change["estimate"], "lower_95": change["lower_95"],
                           "upper_95": change["upper_95"], "prediction_wall_seconds": elapsed})
    return pd.DataFrame(scores)


def icu_model_checks(run, row):
    torch = et.torch
    device = torch.device("cpu")
    metadata, cfg, columns, horizons = et.model_metadata(run, Path(row["artifact_path"]), "icu2012")
    model, _, _, _, _ = et.frozen_neural(run, Path(row["artifact_path"]), "icu2012", device)
    validation = et.load_npz(run.folder(3) / "icu2012" / "validation.npz")
    raw_data = et.load_npz(run.folder(0) / "icu2012_A" / "observed.npz")
    index = {key: i for i, key in enumerate(raw_data["keys"])}
    selected = et.select_pilot(validation, 32, 42)
    locations = [index[validation["keys"][i]] for i in selected]
    raw = raw_data["x"][locations, :24]
    minutes = raw_data["minute"][locations, :24]
    features = metadata["features"]
    types = np.asarray(metadata["types"])
    cutoffs = np.arange(1, 25) * 60
    rows, audits = [], []
    with torch.inference_mode():
        for source, stamps in zip(raw, minutes):
            X, M, A, _ = et.transform_history(source, stamps, cutoffs, metadata, types)
            batch = tuple(torch.as_tensor(x[None], dtype=torch.float32) for x in (X, M, A))
            valid = torch.ones((1, 24), dtype=torch.bool)
            base = model(*batch, valid)
            prefix = model(*(x[:, :12] for x in batch), valid[:, :12])
            et.require(torch.allclose(base["logits"][:, :12], prefix["logits"], atol=1e-5, rtol=1e-5),
                       "Tuned model prefix parity failed on a measured ICU trajectory.")
            for edge in base["graph_edges"]:
                et.require(((edge < torch.arange(24)[None, :, None]) | (edge == -1)).all(),
                           "Tuned model has a future edge.")
            score = base["logits"][0, -1].sigmoid()
            if base["graph_edges"]:
                audits.extend(et.graph_statistics(base["graph_edges"][1][0].cpu().numpy()))
            for j, name in enumerate(features):
                if not M[:, j].any():
                    continue
                modified = source.copy()
                modified[:, j] = np.nan
                altered = et.transform_history(modified, stamps, cutoffs, metadata, types)[:3]
                tensors = [torch.as_tensor(part[None], dtype=torch.float32) for part in altered]
                prediction = model(*tensors, valid)["logits"][0, -1].sigmoid()
                rows.append({"feature": name, "risk_difference_abs": float((prediction - score).abs())})
    influence = pd.DataFrame(rows).groupby("feature").risk_difference_abs.agg(["mean", "count"]).reset_index()
    graph = (pd.DataFrame(audits).groupby("cutoff_index", as_index=False).mean(numeric_only=True)
             if audits else pd.DataFrame())
    return influence.sort_values("mean", ascending=False), graph


def analyze(run, dataset):
    out = run.out / dataset / "analysis"
    result = et.read_json(run.out / dataset / "DEVELOPMENT_RESULTS.json")
    inputs = verify_inputs(run, dataset)
    protocol = et.read_json(run.out / dataset / "TUNING_PROTOCOL.json")
    et.require(protocol["inputs"] == inputs, "The input manifest changed after tuning.")
    confirmations = {p: [r for r in result["trials"] if r["profile"] == p]
                     for p in {result["selected_profile"], "reference" if dataset == "icu2012" else "compact_reference"}}
    additional = []
    exploratory = run.out / dataset / "EXPLORATORY_REPEAT_RESULTS.json"
    if exploratory.is_file():
        repeat = et.read_json(exploratory)
        if repeat["stage"] == "complete" and repeat["profile"] not in confirmations:
            confirmations[repeat["profile"]] = repeat["runs"]
            additional = [row for row in repeat["runs"] if row["seed"] != SEEDS[0]]
    records, frames = [], {}
    for row in [*result["trials"], *additional]:
        prediction, metrics = load_predictions(row)
        frames[row["run_id"]] = prediction
        cfg = et.read_json(Path(row["artifact_path"]) / "config.json")["config"]
        records.append({"profile": row["profile"], "seed": row["seed"], "variant": row["result"]["variant"],
                        "best_validation_auprc": metrics["auprc"], "auroc": metrics["auroc"],
                        "brier": metrics["brier"], "accuracy_at_0_5": describe_accuracy(metrics),
                        "prevalence": metrics["prevalence"], "training_patients": row["result"]["train_records"],
                        "validation_patients": row["result"]["validation_records"],
                        "width": cfg["width"], "batch_size": cfg["batch"], "learning_rate": cfg["lr"],
                        "weight_decay": cfg["weight_decay"], "epochs_executed": row["result"]["epochs"],
                        "parameters": row["result"]["parameters"],
                        "prediction_ms_per_row": row["result"]["latency_ms_per_eligible_prediction"]})
    trials = pd.DataFrame(records)
    et.write_csv(out / "development_trials.csv", trials)
    if result["stage"] != "complete":
        print("Saved available screening results. Confirmation is still pending.", flush=True)
        return
    ref_name = "reference" if dataset == "icu2012" else "compact_reference"
    winner = result["selected_profile"]
    chosen = [r for r in result["trials"] if r["profile"] == winner]
    prior_selected = [r for r in result["trials"] if r["profile"] == ref_name]
    et.require({r["seed"] for r in chosen} == {r["seed"] for r in prior_selected} == set(SEEDS),
               "Expected all preregistered seeds for the selected and reference configurations.")
    ensembles = {profile: ensemble_predictions([frames[r["run_id"]] for r in selected])
                 for profile, selected in confirmations.items()}
    logistic = prior_baseline(run, dataset, "logistic")
    prior_data = {row["seed"]: frames[row["run_id"]] for row in prior_selected}
    fixed = {}
    if dataset == "icu2012":
        for seed, record in reference_runs(run, dataset, variant="static").items():
            fixed[seed] = load_predictions({"run_id": record["run_id"], "result": record,
                                            "artifact_path": str(training_path(run, record))})[0]
    contrasts = []
    for row in chosen:
        candidate = frames[row["run_id"]]
        comparisons = [("previous logistic", logistic)]
        if winner != ref_name:
            comparisons.append(("same seed ET-HGT reference", prior_data[row["seed"]]))
        if row["seed"] in fixed:
            comparisons.append(("previous fixed topology", fixed[row["seed"]]))
        for control, compare in comparisons:
            res = et.cluster_statistics(candidate, compare, repetitions=run.args.bootstrap)["auprc"]
            contrasts.append({"profile": winner, "seed": str(row["seed"]), "control": control,
                              "delta_auprc": res["estimate"], "lower_95": res["lower_95"], "upper_95": res["upper_95"]})
    for control, compare in (("previous logistic", logistic), ("ET-HGT reference ensemble", ensembles[ref_name])):
        if control.endswith("ensemble") and winner == ref_name:
            continue
        res = et.cluster_statistics(ensembles[winner], compare, repetitions=run.args.bootstrap)["auprc"]
        contrasts.append({"profile": winner, "seed": "ensemble", "control": control,
                          "delta_auprc": res["estimate"], "lower_95": res["lower_95"], "upper_95": res["upper_95"]})
    et.write_csv(out / "paired_auprc.csv", pd.DataFrame(contrasts))
    summary_rows = []
    for profile in sorted(ensembles):
        subset = trials[trials.profile.eq(profile)]
        prediction = ensembles[profile]
        ap = et.cluster_statistics(prediction, repetitions=run.args.bootstrap)["auprc"]
        result_stats = et.classification_metrics(prediction.label, prediction.probability)
        summary_rows.append({"profile": profile, "seeds": len(subset), "validation_patients": prediction.patient_key.nunique(),
                             "prevalence": result_stats["prevalence"], "mean_auprc": subset.best_validation_auprc.mean(),
                             "sd_auprc": subset.best_validation_auprc.std(ddof=1),
                             "mean_auroc": subset.auroc.mean(), "sd_auroc": subset.auroc.std(ddof=1),
                             "mean_brier": subset.brier.mean(), "sd_brier": subset.brier.std(ddof=1),
                             "ensemble_auprc": ap["estimate"], "ensemble_lower_95": ap["lower_95"],
                             "ensemble_upper_95": ap["upper_95"], "ensemble_auroc": result_stats["auroc"],
                             "ensemble_accuracy_at_0_5": describe_accuracy(result_stats)})
    et.write_csv(out / "seed_summary.csv", pd.DataFrame(summary_rows))
    baseline_sets = [("Previous logistic", [logistic])]
    if fixed:
        baseline_sets.append(("Previous fixed topology", list(fixed.values())))
    baseline_rows = []
    for label, predictions in baseline_sets:
        individuals = [et.classification_metrics(p.label, p.probability) for p in predictions]
        metric = et.classification_metrics(predictions[0].label, predictions[0].probability)
        baseline_rows.append({
            "reference": label, "model_count": len(individuals), "prevalence": metric["prevalence"],
            "mean_auprc": np.mean([s["auprc"] for s in individuals]),
            "sd_auprc": np.std([s["auprc"] for s in individuals], ddof=1) if len(individuals) > 1 else None,
            "mean_auroc": np.mean([s["auroc"] for s in individuals]),
            "sd_auroc": np.std([s["auroc"] for s in individuals], ddof=1) if len(individuals) > 1 else None,
            "always_negative_accuracy": 1 - metric["prevalence"],
        })
    et.write_csv(out / "baseline_references.csv", pd.DataFrame(baseline_rows))
    calibration, reliability = split_validation_calibration(ensembles[winner], dataset, run.args.split_seed)
    et.write_csv(out / "calibration.csv", pd.DataFrame([calibration]))
    et.write_csv(out / "reliability.csv", reliability)
    if dataset == "icu2012":
        robustness = icu_robustness(run, chosen, frames, run.args.bootstrap)
        et.write_csv(out / "missingness_stress.csv", robustness)
        influence, graph = icu_model_checks(run, chosen[0])
        et.write_csv(out / "feature_ablation.csv", influence)
        et.write_csv(out / "graph_checks.csv", graph)
    et.write_json(out / "ANALYSIS_RECEIPT.json", {
        "selected_profile": winner, "dataset": dataset, "scope": "development validation",
        "bootstrap_draws": run.args.bootstrap, "manifest": result["stage"],
        "files": {p.name: et.file_hash(p) for p in sorted(out.glob("*.csv"))},
        "base_validation_predictions_replayed": len(frames), "heldout_outcomes_opened": False,
    })
    print(out, flush=True)


DATASET_LABEL = {"icu2012": "PhysioNet 2012 mortality", "sepsis2019": "PhysioNet 2019 sepsis"}
PRETTY = {
    "reference": "Original adaptive",
    "small_regularized": "Smaller regularized",
    "lower_rate": "Lower learning rate",
    "weighted": "Weighted BCE",
    "focal": "Focal loss",
    "compact_reference": "Compact BCE",
    "compact_focal": "Compact focal",
}


def report_folders(run):
    return {"icu2012": run.out / "icu2012", "sepsis2019": run.out / "sepsis_run" / "sepsis2019"}


def report_figures(run, release, sources):
    from sklearn.metrics import precision_recall_curve, roc_curve

    figures = release / "figures"
    captions = {}
    palette = et.PALETTE
    for dataset, entry in sources.items():
        folder = Path(entry["source"])
        trials = pd.read_csv(folder / "analysis/development_trials.csv")
        source = et.read_json(folder / "DEVELOPMENT_RESULTS.json")
        name = DATASET_LABEL[dataset]
        screening = trials[trials.seed.eq(42)]
        filename = f"{dataset}_screening"
        et.scientific_plot(figures / filename, f"{name}  Hyperparameter screening",
                           "Profile", "Validation average precision",
                           [("", np.arange(len(screening)), screening.best_validation_auprc, palette[0])],
                           "bar", [PRETTY[p] for p in screening.profile])
        captions[filename] = f"{name} screening on seed 42. Bars are the best development average precision per profile."
        winner = source["selected_profile"]
        if winner is None:
            continue
        selected = [r for r in source["trials"] if r["profile"] == winner]
        history_series = []
        for index, row in enumerate(selected):
            history = pd.read_csv(Path(row["artifact_path"]) / "training_history.csv")
            history_series.append((f"Seed {row['seed']}", history.epoch, history.validation_auprc, palette[index]))
        filename = f"{dataset}_convergence"
        et.scientific_plot(figures / filename, f"{name}  Selected configuration training",
                           "Epoch", "Development validation average precision", history_series)
        captions[filename] = f"{name} development AUPRC across epochs for {PRETTY[winner]}."
        ensemble = ensemble_predictions([load_predictions(row)[0] for row in selected])
        baseline = prior_baseline(run, dataset, "logistic")
        precision, recall, _ = precision_recall_curve(ensemble.label, ensemble.probability)
        logistic_precision, logistic_recall, _ = precision_recall_curve(baseline.label, baseline.probability)
        filename = f"{dataset}_precision_recall"
        et.scientific_plot(figures / filename, f"{name}  Precision recall",
                           "Recall", "Precision", [
                               ("Selected ensemble", recall, precision, palette[1]),
                               ("Logistic", logistic_recall, logistic_precision, palette[0]),
                               ("Positive prevalence", [0, 1], [ensemble.label.mean()] * 2, palette[2]),
                           ])
        captions[filename] = f"{name} development precision–recall curves on identical outcome rows."
        false_rate, true_rate, _ = roc_curve(ensemble.label, ensemble.probability)
        base_false, base_true, _ = roc_curve(baseline.label, baseline.probability)
        filename = f"{dataset}_roc"
        et.scientific_plot(figures / filename, f"{name}  ROC",
                           "False-positive rate", "True-positive rate", [
                               ("Selected ensemble", false_rate, true_rate, palette[1]),
                               ("Logistic", base_false, base_true, palette[0]),
                           ])
        captions[filename] = f"{name} development ROC curves on identical outcome rows."
        reliability = pd.read_csv(folder / "analysis/reliability.csv")
        filename = f"{dataset}_reliability"
        et.scientific_plot(figures / filename, f"{name}  Reliability diagnostic",
                           "Mean probability", "Observed event frequency", [
                               ("Selected ensemble", reliability.predicted, reliability.observed, palette[1]),
                               ("Ideal", [0, 1], [0, 1], palette[2]),
                           ])
        captions[filename] = (f"{name} calibration diagnostic. Temperature and threshold were fitted on a "
                              "separate patient subset of the same development validation partition.")
        delta = pd.read_csv(folder / "analysis/paired_auprc.csv")
        delta = delta[delta.control.eq("previous logistic") & delta.seed.ne("ensemble")]
        if len(delta):
            filename = f"{dataset}_paired_logistic"
            seed = delta.seed.astype(float)
            et.scientific_plot(figures / filename, f"{name}  Associated change in AUPRC",
                               "Training seed", "ET HGT minus logistic average precision", [
                                   ("Paired estimate", seed, delta.delta_auprc, palette[1]),
                                   ("95% upper bound", seed, delta.upper_95, palette[0]),
                                   ("95% lower bound", seed, delta.lower_95, palette[3]),
                                   ("No change", [seed.min(), seed.max()], [0., 0.], palette[2]),
                               ])
            captions[filename] = (f"{name} paired development AUPRC differences versus logistic regression. "
                                  "Bounds are from resampling patient clusters for each training seed.")
        perturbation = folder / "analysis/missingness_stress.csv"
        if perturbation.is_file():
            table = pd.read_csv(perturbation)
            filename = f"{dataset}_missingness"
            et.scientific_plot(figures / filename, f"{name}  Simulated missing observations",
                               "Percent of observed measurements removed", "Change in AUPRC",
                               [(f"Seed {seed}", subset.actual_removed_fraction * 100, subset.delta_auprc, palette[i])
                                for i, (seed, subset) in enumerate(table.groupby("seed"))])
            captions[filename] = ("Mortality sensitivity to synthetic measurement removal on the original "
                                  "800 validation stays. Each curve is paired to its unperturbed seed.")
        explanation = folder / "analysis/feature_ablation.csv"
        if explanation.is_file():
            table = pd.read_csv(explanation).head(8)
            filename = f"{dataset}_feature_deletion"
            et.scientific_plot(figures / filename, f"{name}  Feature deletion diagnostic",
                               "Recorded feature", "Mean absolute change in estimated risk",
                               [("", np.arange(len(table)), table["mean"], palette[3])], "bar", table.feature)
            captions[filename] = ("Mortality prediction sensitivity on a class-enriched sample of 32 development validation stays. "
                                  "Each tested feature was removed from the observed history and preprocessed again.")
    return captions


def prepare_release(run):
    release = run.out / "release"
    sources = {}
    for dataset, folder in report_folders(run).items():
        analysis = folder / "analysis"
        if not (analysis / "development_trials.csv").is_file():
            continue
        result = et.read_json(folder / "DEVELOPMENT_RESULTS.json")
        if (analysis / "ANALYSIS_RECEIPT.json").is_file():
            receipt = et.read_json(analysis / "ANALYSIS_RECEIPT.json")
            et.require(all(et.file_hash(analysis / byname) == digest
                           for byname, digest in receipt["files"].items()), "Analysis tables changed.")
        else:
            et.require(result["stage"] != "complete", "A completed search requires its analysis receipt.")
        sources[dataset] = {"source": str(folder), "status": result["stage"],
                            "selected": result["selected_profile"],
                            "tables": {file.name: et.file_hash(file) for file in sorted(analysis.glob("*.csv"))}}
    et.require(bool(sources), "Generate an analysis table before constructing the release.")
    captions = report_figures(run, release, sources)
    manifest = {"status": "development results; independent held-out phases incomplete",
                "datasets": sources, "figures": {f: {"caption": c, "sha256": et.file_hash(release / "figures" / f"{f}.png")}
                                                  for f, c in captions.items()},
                "heldout_outcomes_opened": False, "original_deliverables_preserved": True}
    et.write_json(release / "RELEASE_INPUTS.json", manifest)
    print(release / "RELEASE_INPUTS.json", flush=True)


def read_report_table(entry, name):
    file = Path(entry["source"]) / "analysis" / f"{name}.csv"
    if file.name not in entry["tables"]:
        return None
    et.require(et.file_hash(file) == entry["tables"][file.name], f"Report input changed: {file.name}")
    return pd.read_csv(file)


def seed_display(table):
    display = table[["profile", "seeds", "mean_auprc", "sd_auprc", "mean_auroc", "sd_auroc",
                     "ensemble_auprc", "ensemble_lower_95", "ensemble_upper_95", "ensemble_accuracy_at_0_5"]].copy()
    display["profile"] = display.profile.map(PRETTY)
    display["AUPRC mean ± SD"] = [f"{r.mean_auprc:.4f} ± {r.sd_auprc:.4f}" for r in display.itertuples()]
    display["AUROC mean ± SD"] = [f"{r.mean_auroc:.4f} ± {r.sd_auroc:.4f}" for r in display.itertuples()]
    display["Ensemble AUPRC and 95% CI"] = [
        f"{r.ensemble_auprc:.4f} ({r.ensemble_lower_95:.4f}–{r.ensemble_upper_95:.4f})"
        for r in display.itertuples()
    ]
    return display[["profile", "seeds", "AUPRC mean ± SD", "AUROC mean ± SD", "Ensemble AUPRC and 95% CI",
                    "ensemble_accuracy_at_0_5"]]


def render_release(run):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    release = run.out / "release"
    manifest = et.read_json(release / "RELEASE_INPUTS.json")
    tables = {}
    diagnostics = []
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Inches(11), Inches(8.5)
    section.left_margin = section.right_margin = Inches(.72)
    section.top_margin = section.bottom_margin = Inches(.72)
    for style in ("Title", "Subtitle", "Heading 1", "Heading 2", "Normal"):
        part = document.styles[style]
        part.font.color.rgb = RGBColor(0, 0, 0)
        for border in list(part.element.iter(qn("w:pBdr"))):
            border.getparent().remove(border)
    document.styles["Normal"].font.size = Pt(10)
    document.styles["Normal"].paragraph_format.space_after = Pt(4)
    document.add_paragraph("ET HGT Tuning and Development Results", "Title")
    document.add_paragraph("Version 2 Research Results", "Subtitle")
    document.add_heading("Overview", level=1)
    document.add_paragraph(
        "This revision evaluates hyperparameter and loss changes on the original patient-grouped development splits. "
        "Average precision measures precision–recall ranking performance. Classification accuracy is reported separately "
        "with its decision threshold. The earlier interim files remain available as the reference."
    )
    document.add_paragraph(
        "Prespecified screens used seed 42, with the selected configuration and reference repeated on seeds 43 and 44. "
        "Early stopping and ranking used validation average precision. The same rows were used for paired comparisons, "
        "with 2,000 patient-cluster bootstrap draws by default. Standard deviations summarize differences between training "
        "seeds. Bootstrap intervals quantify patient sampling variation for fixed validation predictions."
    )
    document.add_paragraph(
        "The trial profiles change combinations of model width, optimizer settings, batch size and loss. "
        "The comparisons estimate performance of whole profiles. They cannot isolate the effect of an individual setting."
    )
    for dataset, entry in manifest["datasets"].items():
        header = document.add_heading(DATASET_LABEL[dataset], level=1)
        if dataset != "icu2012":
            header.paragraph_format.page_break_before = True
        document.add_paragraph(
            "The mortality task uses the first 24 hours of ICU measurements, with Set A used for development."
            if dataset == "icu2012" else
            "The sepsis task evaluates the original hourly labels with patient-grouped development data from Hospital A. "
            "The compact CPU run was limited to eight epochs per seed."
        )
        screening = read_report_table(entry, "development_trials")
        if screening is not None:
            tables[f"{dataset} trials"] = screening
            display = screening[screening.seed.eq(42)][["profile", "width", "batch_size", "learning_rate",
                                                          "weight_decay", "best_validation_auprc", "auroc"]].copy()
            display["profile"] = display.profile.map(PRETTY)
            display["learning_rate"] = display.learning_rate.map(lambda v: f"{v:.1e}")
            display["weight_decay"] = display.weight_decay.map(lambda v: f"{v:.1e}")
            document.add_heading("Hyperparameter screen", level=2)
            et.document_table(document, display)
        summary = read_report_table(entry, "seed_summary")
        if summary is not None:
            tables[f"{dataset} seed summary"] = summary
            document.add_heading("Development discrimination across seeds", level=2)
            et.document_table(document, seed_display(summary))
            selected = summary[summary.profile.eq(entry["selected"])].iloc[0]
            document.add_paragraph(
                f"The screen selected {PRETTY[entry['selected']]}. Across the three seeds, mean AUPRC was "
                f"{selected.mean_auprc:.4f} ± {selected.sd_auprc:.4f} at an event prevalence of "
                f"{selected.prevalence:.2%}. The matched ensemble is a development diagnostic."
            )
            if dataset == "icu2012" and summary.profile.eq("lower_rate").any():
                document.add_paragraph(
                    "The lower learning rate profile was repeated after screening to examine seed variability. "
                    "This exploratory repeat leaves the original selection unchanged."
                )
        baseline = read_report_table(entry, "baseline_references")
        if baseline is not None:
            tables[f"{dataset} baselines"] = baseline
            document.add_heading("Earlier matched validation baselines", level=2)
            et.document_table(document, baseline)
            if dataset == "sepsis2019" and summary is not None:
                negative_accuracy = baseline.always_negative_accuracy.iloc[0]
                document.add_paragraph(
                    f"Always predicting the negative class yields {negative_accuracy:.2%} accuracy on these hourly rows. "
                    "This illustrates why average precision and alert operating points are reported for the imbalanced sepsis task."
                )
        paired = read_report_table(entry, "paired_auprc")
        if paired is not None:
            tables[f"{dataset} paired comparisons"] = paired
            document.add_heading("Paired change in average precision", level=2)
            et.document_table(document, paired[["seed", "control", "delta_auprc", "lower_95", "upper_95"]])
            row = paired[(paired.seed.eq("ensemble")) & (paired.control.eq("previous logistic"))].iloc[0]
            document.add_paragraph(
                f"The selected ensemble minus logistic AUPRC difference was {row.delta_auprc:+.4f} "
                f"(95% patient-bootstrap interval {row.lower_95:+.4f} to {row.upper_95:+.4f}). "
                "The development interval is conditional on the evaluated predictions and does not account "
                "for the complete model-selection process."
            )
            reference = paired[(paired.seed.eq("ensemble")) & paired.control.eq("ET-HGT reference ensemble")]
            if len(reference):
                comparison = reference.iloc[0]
                document.add_paragraph(
                    f"Against the original ET-HGT ensemble, the selected ensemble changed AUPRC by "
                    f"{comparison.delta_auprc:+.4f} (95% patient-bootstrap interval "
                    f"{comparison.lower_95:+.4f} to {comparison.upper_95:+.4f})."
                )
        for name, label in (("calibration", "Development calibration"),
                            ("missingness_stress", "Simulated missing measurement stress"),
                            ("feature_ablation", "Observed feature deletion"),
                            ("graph_checks", "Temporal graph diagnostics")):
            table = read_report_table(entry, name)
            if table is None:
                continue
            tables[f"{dataset} {name.replace('_', ' ')}"] = table
            if name == "calibration":
                diagnostics.append((f"{DATASET_LABEL[dataset]} calibration",
                    table[["calibration_patients", "measurement_patients", "threshold", "temperature",
                           "raw_brier", "brier", "ece", "accuracy"]]))
            if name == "missingness_stress":
                diagnostics.append((label, table[["seed", "nominal_missingness", "auprc", "delta_auprc",
                                                  "lower_95", "upper_95"]]))
    if diagnostics:
        diagnostics_heading = document.add_heading("Development diagnostics", level=1)
        diagnostics_heading.paragraph_format.page_break_before = True
        for label, values in diagnostics:
            document.add_heading(label, level=2)
            et.document_table(document, values)
    figures = list(manifest["figures"].items())
    for start in range(0, len(figures), 4):
        heading = document.add_heading("Figures", level=1)
        heading.paragraph_format.page_break_before = True
        group = figures[start:start + 4]
        panel = document.add_table(rows=(len(group) + 1) // 2, cols=2)
        for row in panel.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for offset, (stem, entry) in enumerate(group):
            file = release / "figures" / f"{stem}.png"
            et.require(et.file_hash(file) == entry["sha256"], f"Report figure changed: {stem}")
            cell = panel.cell(offset // 2, offset % 2)
            cell.paragraphs[0].paragraph_format.keep_with_next = True
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)
            cell.paragraphs[0].add_run().add_picture(str(file), width=Inches(4.15))
            caption = cell.add_paragraph()
            caption.paragraph_format.keep_with_next = False
            caption.paragraph_format.space_after = Pt(4)
            caption.add_run(f"Fig. {start + offset + 1}. {entry['caption']}").font.size = Pt(8.5)
    header = document.add_heading("Evaluation scope and remaining work", level=1)
    header.paragraph_format.page_break_before = True
    document.add_paragraph(
        "These estimates describe development validation after candidate selection. The untouched internal and external "
        "evaluation phases remain outstanding. The complete comparator and ablation roster and the terminal evaluation "
        "freeze are still required. Mortality, sepsis and UCI readmission are separate endpoints."
    )
    document.add_paragraph(
        "Additional work is needed before submission, including independent external testing, completion of the planned "
        "comparators and ablations, and verification of the final claims against the frozen results. No clinical deployment "
        "claim follows from these analyses."
    )
    document.add_heading("Data and methods references", level=2)
    for source in (
        "PhysioNet Challenge 2012. https://physionet.org/content/challenge-2012/1.0.0/",
        "PhysioNet Challenge 2019. https://physionet.org/content/challenge-2019/1.0.0/",
        "IEEE Access Article Acceptance Requirements. https://ieeeaccess.ieee.org/authors/preparing-your-article/",
        "Scikit-learn average precision. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html",
    ):
        document.add_paragraph(source)
    docx_path = release / "ET_HGT_V2_Manuscript_Results.docx"
    with et.atomic_file(docx_path, binary=True) as stream:
        document.save(stream)
    verification = Document(docx_path)
    et.require(len(verification.inline_shapes) == len(figures), "The saved manuscript figure count differs.")
    et.write_json(release / "TABLES.json", {name: {"columns": table.columns.tolist(),
                 "values": table.where(table.notna(), None).values.tolist()} for name, table in tables.items()})
    et.write_json(release / "RELEASE_OUTPUTS.json", {
        "docx": {"file": docx_path.name, "sha256": et.file_hash(docx_path)},
        "numeric_tables": len(tables), "figures": len(figures), "status": manifest["status"]})
    print(docx_path, flush=True)


def args_for_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(ROSTER), default="icu2012")
    parser.add_argument("--stage", choices=("tune", "repeat-icu", "analysis", "report", "render", "status"),
                        default="tune")
    parser.add_argument("--prior", type=Path, default=BASE / "artifacts" / "local_v1")
    parser.add_argument("--out", type=Path, default=BASE / "improved_v2")
    parser.add_argument("--data-root")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args(argv)


def main(argv=None):
    args = args_for_cli(argv)
    run = TuningRun(args)
    if args.stage == "status":
        import json

        print(json.dumps(run.state, indent=2))
        return
    et.require(args.threads >= 1 and args.bootstrap >= 1, "Threads and bootstrap draws must be positive.")
    if args.stage == "tune":
        et.torch.set_num_threads(args.threads)
        with et.exclusive_run(run.out):
            value = tune(run, args.dataset)
        print(value["selected_profile"], flush=True)
    elif args.stage == "repeat-icu":
        et.torch.set_num_threads(args.threads)
        with et.exclusive_run(run.out):
            repeat_icu_lower_rate(run)
    elif args.stage == "analysis":
        et.torch.set_num_threads(args.threads)
        with et.exclusive_run(run.out / args.dataset / "analysis"):
            analyze(run, args.dataset)
    elif args.stage == "report":
        prepare_release(run)
    elif args.stage == "render":
        render_release(run)
    else:
        raise SystemExit(f"Stage {args.stage} is not available in this checkout.")


if __name__ == "__main__":
    main()
