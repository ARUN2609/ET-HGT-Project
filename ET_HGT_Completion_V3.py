#!/usr/bin/env python3
"""Run prespecified ET-HGT comparators and score immutable dataset-specific evaluation locks."""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

import ET_HGT_Complete_Implementation_Phases_0_16 as et
from ET_HGT_Tuning_V2 import TuningRun, ensemble_predictions, verify_inputs


BASE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
SEPSIS_METHOD_ARMS = ("featurewise_lambda", "no_types", "numeric_only", "flat", "cosine",
                      "gru_forecast", "mlp_forecast", "weighted", "focal")
SEPSIS_METHOD_CONTRASTS = (("featurewise_lambda", "adaptive"), ("adaptive", "no_types"),
                           ("adaptive", "numeric_only"), ("adaptive", "flat"),
                           ("aux", "gru_forecast"), ("aux", "mlp_forecast"))
TASKS = {
    "icu2012": {
        "role": "E08 separate 24-hour ICU mortality replication",
        "partitions": {"B": "PhysioNet 2012 Set B held-out", "C": "PhysioNet 2012 Set C confirmation"},
        "reuse": ("prevalence", "last_observation", "logistic", "adaptive", "static", "tuned_focal"),
        "trees": ("hist_gradient_boosting",),
        "neural": ("random", "gru"),
        "primary_contrasts": (("adaptive", "static"), ("adaptive", "random"), ("adaptive", "gru"),
                              ("adaptive", "logistic"), ("adaptive", "hist_gradient_boosting"),
                              ("tuned_focal", "adaptive")),
    },
    "sepsis2019": {
        "role": "E01 through E07 hourly sepsis and hospital transfer",
        "partitions": {"internal_test": "PhysioNet 2019 Hospital A internal test",
                       "B": "PhysioNet 2019 Hospital B external test"},
        "reuse": ("prevalence", "last_observation", "logistic", "adaptive"),
        "trees": ("lightgbm",),
        "neural": ("gru", "tcn", "transformer", "static", "random", "no_graph", "fixed_lambda",
                   "short_only", "long_only", "no_mask", "no_age", "aux", "forecast_gate",
                   "forecast_gate_joint", "no_chronological", "no_observation", "grud", "gat",
                   "missingness_only", "median_impute", "no_impute", "capacity_gru"),
        "primary_contrasts": (("adaptive", "static"), ("adaptive", "random"), ("adaptive", "gru"),
                              ("adaptive", "lightgbm"), ("adaptive", "fixed_lambda"),
                              ("adaptive", "short_only"), ("adaptive", "long_only"),
                              ("aux", "adaptive"), ("forecast_gate", "aux"),
                              ("forecast_gate_joint", "forecast_gate"), ("adaptive", "no_mask"),
                              ("adaptive", "no_age")),
    },
}
BASELINES = {"prevalence", "last_observation", "logistic"}
EXTRA_MODELS = {"grud", "gat", "capacity_gru", "tcn", "transformer"}
PREPROCESSING_ARMS = {"missingness_only", "median_impute", "no_impute"}
et.NEURAL["numeric_only"] = {"use_age": False, "use_mask": False}
SUPPORTED = set(et.NEURAL) | EXTRA_MODELS | PREPROCESSING_ARMS | {"no_graph"}
CURRENT_SCRIPT = Path(__file__).resolve()
torch, nn, F = et.torch, et.nn, et.F
OriginalClinicalModel = et.ClinicalModel


class CausalTCN(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2, 4, 8))
        self.normalizers = nn.ModuleList(nn.LayerNorm(width) for _ in self.layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for layer, normalizer in zip(self.layers, self.normalizers):
            value = layer(F.pad(x.transpose(1, 2), (2 * layer.dilation[0], 0))).transpose(1, 2)
            x = normalizer(x + self.dropout(F.gelu(value)))
        return x


class DecayGRU(nn.Module):
    """A GRU-D-style control using normalized means and trainable input/hidden decay."""

    def __init__(self, channels, width):
        super().__init__()
        self.input_weight = nn.Parameter(torch.zeros(channels))
        self.input_bias = nn.Parameter(torch.zeros(channels))
        self.hidden_weight = nn.Parameter(torch.full((width, channels), -4.))
        self.hidden_bias = nn.Parameter(torch.zeros(width))
        self.cell = nn.GRUCell(2 * channels, width)

    def forward(self, values, mask, age, valid):
        previous = torch.zeros_like(values[:, 0])
        gap = torch.zeros_like(previous)
        hidden = values.new_zeros((len(values), self.cell.hidden_size))
        result = []
        for x, seen, clock, keep in zip(values.unbind(1), mask.unbind(1), age.unbind(1), valid.unbind(1)):
            seen = seen.bool()
            gap = torch.where(seen, gap + 1, torch.expm1(clock.float()).to(x.dtype))
            gx = torch.exp(-F.relu(gap * F.softplus(self.input_weight) + self.input_bias))
            gh = torch.exp(-F.relu(F.linear(gap, F.softplus(self.hidden_weight), self.hidden_bias)))
            observed_or_decayed = torch.where(seen, x, gx * previous)
            candidate = self.cell(torch.cat((observed_or_decayed, seen.to(x.dtype)), -1), gh * hidden)
            hidden = torch.where(keep[:, None], candidate, hidden)
            previous = torch.where(seen & keep[:, None], x, previous)
            gap = torch.where(seen, torch.zeros_like(gap), gap)
            result.append(hidden)
        return torch.stack(result, dim=1)


class FixedGraphAttention(nn.Module):
    """Additive message weights on a fixed backward temporal neighborhood."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.project = nn.Linear(width, width)
        self.from_key = nn.Linear(width, heads, bias=False)
        self.to_query = nn.Linear(width, heads, bias=False)
        self.normalizer = nn.LayerNorm(width)
        self.register_buffer("lags", torch.tensor([1, 2, 3, 4, 5, 6, 12, 24]))

    def forward(self, x, valid):
        batch, width, channels = x.shape
        t = torch.arange(width, device=x.device).view(1, width, 1)
        source = (t - self.lags).expand(batch, -1, -1)
        edges = (source >= 0) & valid.unsqueeze(-1) & et.gather_history(valid, source)
        h = self.project(x)
        alpha = F.leaky_relu(self.to_query(h).unsqueeze(2) + et.gather_history(self.from_key(h), source), .2)
        weight = F.softmax(alpha.float().masked_fill(~edges.unsqueeze(-1), -1.e9), dim=2)
        gathered = et.gather_history(h, source).reshape(batch, width, len(self.lags), self.heads, channels // self.heads)
        message = ((weight * edges.unsqueeze(-1)).to(h.dtype).unsqueeze(-1) * gathered).sum(2)
        return self.normalizer(x + message.reshape(batch, width, channels)) * valid.unsqueeze(-1), [source.masked_fill(~edges, -1)]


def add_positions(x):
    time = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None]
    exponent = -torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32) / x.shape[-1]
    angles = time * torch.pow(10000., exponent)
    return x + torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).to(x.dtype)


class ExtendedClinicalModel(OriginalClinicalModel):
    def __init__(self, types, width, heads, variant, targets, horizons, dropout=.1, topk=3):
        super().__init__(types, width, heads, variant, targets, horizons, dropout, topk)
        del self.graph, self.fuse, self.tcn, self.history, self.transformer
        if variant == "tcn":
            self.sequence = CausalTCN(width, dropout)
        elif variant == "gat":
            self.sequence = FixedGraphAttention(width, heads)
        elif variant == "grud":
            del self.observations
            self.sequence = DecayGRU(len(types), width)
        elif variant == "transformer":
            layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout, batch_first=True)
            self.sequence = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        else:
            self.sequence = nn.GRU(width, width, batch_first=True)
            middle = 4 * width
            self.capacity_control = nn.Sequential(nn.Linear(width, middle), nn.GELU(),
                                                  nn.Linear(middle, width), nn.LayerNorm(width))

    def forward(self, x, mask, age, valid):
        edges = []
        if self.variant == "grud":
            h = self.sequence(x, mask, age, valid)
            return {"logits": self.classifier(h).squeeze(-1), "forecast": None, "fusion": None, "gate": None,
                    "graph_edges": [], "observed_edges": torch.nonzero(mask.bool() & valid.unsqueeze(-1))}
        z, _, observed = self.observations(x, mask, age, valid)
        if self.variant == "gat":
            h, edges = self.sequence(z, valid)
        elif self.variant == "transformer":
            T = z.shape[1]
            causal = torch.ones(T, T, dtype=torch.bool, device=z.device).triu(1)
            h = self.sequence(add_positions(z), mask=causal, src_key_padding_mask=~valid)
        elif self.variant == "tcn":
            h = self.sequence(z)
        else:
            h, _ = self.sequence(z)
            h = h + self.capacity_control(h)
        return {"logits": self.classifier(h).squeeze(-1), "forecast": None, "fusion": None, "gate": None,
                "graph_edges": edges, "observed_edges": observed}


@contextlib.contextmanager
def variant_implementation(run, arm):
    original_class, original_batch = et.ClinicalModel, et.temporal_batch
    known = et.NEURAL.get(arm)
    try:
        if arm in EXTRA_MODELS:
            et.NEURAL[arm] = known if known is not None else {"mode": "gru"}
            et.ClinicalModel = ExtendedClinicalModel
        elif arm in PREPROCESSING_ARMS:
            meta = et.read_json(run.folder(3) / run.args.dataset / "train_preprocessor.json")
            et.NEURAL[arm] = {"input_ablation": arm}
            central = (np.asarray(meta["median"]) - np.asarray(meta["mean"])) / np.asarray(meta["sd"])

            def batch_ablation(data, indices, device="cpu"):
                values, mask, age, valid, targets = original_batch(data, indices, device)
                if arm == "missingness_only":
                    values = torch.zeros_like(values)
                else:
                    replacement = values.new_tensor(central) if arm == "median_impute" else torch.zeros_like(values)
                    values = torch.where(mask.bool(), values, replacement)
                return values, mask, age, valid, targets

            et.temporal_batch = batch_ablation
        yield
    finally:
        et.ClinicalModel, et.temporal_batch = original_class, original_batch
        if known is None:
            et.NEURAL.pop(arm, None)
        else:
            et.NEURAL[arm] = known


class CompletionRun(TuningRun):
    def __init__(self, args):
        super().__init__(args)
        self.previous_revision = Path(args.v2).resolve()
        et.require(self.previous_revision != self.out and self.previous_revision not in self.out.parents,
                   "Use a separate completion directory.")


def train_config(dataset, arm):
    if dataset == "icu2012":
        return {"width": 48, "batch": 12 if arm == "random" else 24, "epochs": 16,
                "patience": 5, "lr": .0008, "weight_decay": .0001}
    return {"width": 16, "batch": 64, "epochs": 8, "patience": 3,
            "lr": .0008, "weight_decay": .0001}


def specification(run):
    task = run.args.dataset
    spec = TASKS[task]
    profiles = {arm: train_config(task, arm) for arm in spec["neural"]}
    cohort = "per ICU stay, horizon 24h" if task == "icu2012" else "per ICU hour, original shifted labels"
    value = {"version": 3, "dataset": task, "scope": spec["role"], "eligibility": cohort,
             "evaluation_partitions": spec["partitions"], "seed_order": list(SEEDS),
             "references": list(spec["reuse"]), "trees": list(spec["trees"]), "neural_profiles": profiles,
             "primary_contrasts": [list(item) for item in spec["primary_contrasts"]],
             "selection": "mean validation AUPRC over the three prespecified seeds",
             "calibration": "validation temperature scaling and validation F1 threshold fixed per run",
             "phase_input_signatures": verify_inputs(run, task),
             "comparator_scope_icu": ("E08 only. Hospital-transfer and prespecified mechanism claims use the separate "
                                      "sepsis inventory. Set C is a separate confirmation from the same source ecosystem."),
             "bootstraps": 2000}
    path = run.out / "COMPARATOR_PROTOCOL.json"
    initial_protocol = value
    if task == "sepsis2019":
        value = {**value, "version": 4,
                 "neural_profiles": {**profiles, **{arm: train_config(task, arm) for arm in SEPSIS_METHOD_ARMS}},
                 "primary_contrasts": [*value["primary_contrasts"], *map(list, SEPSIS_METHOD_CONTRASTS)],
                 "amendment": "Restore controls specified in Phases 4, 5, 6, 7, 8 and 13 before holdout scoring."}
    if path.exists():
        recorded = et.read_json(path)
        if task == "sepsis2019" and recorded == initial_protocol:
            et.require(not (run.out / "EVALUATION_LOCK.json").exists(), "An evaluation lock already exists.")
            archive = run.out / "COMPARATOR_PROTOCOL_initial.json"
            if not archive.exists():
                et.write_json(archive, recorded)
            et.require(et.read_json(archive) == recorded, "The archived initial comparator protocol changed.")
            et.write_json(path, value)
        else:
            et.require(recorded == value, "The registered protocol or input partitions changed.")
    else:
        et.write_json(path, value)
    return value


def catalog_path(run, arm, seed):
    return run.out / "roster" / arm / f"{'fixed' if seed is None else seed}.json"


def run_receipt(run, arm, folder, record, files, model_kind):
    dataset = run.args.dataset
    et.require(record["dataset"] == dataset, f"{arm} uses a different dataset.")
    seed = record.get("seed")
    artifacts = {name: et.file_hash(folder / name) for name in files}
    if "artifacts" in record:
        et.require(all(record["artifacts"].get(k) == v for k, v in artifacts.items()),
                   f"{arm} checkpoint or prediction differs from its training receipt.")
    result = {"dataset": dataset, "arm": arm, "variant": record["variant"], "seed": seed,
              "run": record.get("run_id", f"{dataset}_{arm}"), "folder": str(folder.resolve()),
              "model_kind": model_kind, "artifacts": artifacts,
              "validation_metrics": record["metrics"],
              "train_patients": record.get("train_records", record.get("train_patients")),
              "validation_patients": record.get("validation_records", record.get("validation_patients")),
              "parameters": record.get("parameters"),
              "training_seconds": record.get("wall_seconds_this_session", record.get("seconds"))}
    file = catalog_path(run, arm, seed)
    if file.exists():
        et.require(et.read_json(file) == result, f"Registered receipt for {arm} changed.")
    else:
        et.write_json(file, result)
    return result


def checked_receipt(run, arm, seed):
    path = catalog_path(run, arm, seed)
    if not path.is_file():
        return None
    item = et.read_json(path)
    et.require(item["dataset"] == run.args.dataset and item["arm"] == arm and item["seed"] == seed,
               "Roster receipt identity differs.")
    folder = Path(item["folder"])
    for name, digest in item["artifacts"].items():
        et.require(et.file_hash(folder / name) == digest, f"Roster receipt changed: {arm}/{name}.")
    return item


def register_references(run, spec):
    dataset = run.args.dataset
    for arm in spec["references"]:
        if arm in BASELINES:
            folder = run.prior / "phase10" / f"{dataset}_{arm}"
            old = run.prior_state["steps"][f"P10/{dataset}_{arm}"]["artifacts"]
            files = ("validation_metrics.json", "validation_predictions.csv", "model.joblib")
            result = et.read_json(folder / files[0])
            et.require(all(et.file_hash(folder / name) == old[name] for name in files),
                       f"{arm} differs from the verified earlier baseline.")
            run_receipt(run, arm, folder, result, files, "tabular")
            continue
        if (dataset == "icu2012" and arm == "tuned_focal") or dataset == "sepsis2019":
            earlier = (run.previous_revision if dataset == "icu2012" else run.previous_revision / "sepsis_run")
            source = et.read_json(earlier / dataset / "DEVELOPMENT_RESULTS.json")
            et.require(source["stage"] == "complete", "The earlier tuning run is incomplete.")
            selected = [trial for trial in source["trials"] if trial["profile"] == source["selected_profile"]]
            rows = [(Path(trial["artifact_path"]), trial["result"]) for trial in selected]
        else:
            pattern = f"{dataset}_{arm}_s*_full_*/result.json"
            rows = [(path.parent, et.read_json(path)) for path in sorted((run.prior / "models").glob(pattern))]
        et.require(sorted(record["seed"] for _, record in rows) == list(SEEDS),
                   f"{arm} does not have all prespecified reference seeds.")
        for folder, record in rows:
            run_receipt(run, arm, folder, record,
                        ("best.pt", "config.json", "validation_predictions.csv"), "neural")


def train_tree(run, arm):
    import joblib
    from scipy.special import logit
    from sklearn.ensemble import HistGradientBoostingClassifier

    if checked_receipt(run, arm, None) is not None:
        return
    if arm == "lightgbm" and importlib.util.find_spec("lightgbm") is None:
        run.event("LightGBM unavailable in this environment. The required sepsis tree arm remains open.")
        return
    dataset = run.args.dataset
    import time
    first = time.perf_counter()
    X, train = et.materialize_tabular(run, dataset, "logistic", "train")
    V, validation = et.materialize_tabular(run, dataset, "logistic", "validation")
    if arm == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(random_state=42, n_estimators=200, learning_rate=.05, num_leaves=31,
                               n_jobs=run.args.threads, verbosity=-1)
    else:
        model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                                               learning_rate=.05, early_stopping=False, random_state=42)
    model.fit(X, train.label)
    probability = model.predict_proba(V)[:, 1]
    validation = validation.assign(probability=probability, logit=logit(probability.clip(1e-8, 1-1e-8)))
    out = run.out / "tabular" / arm
    et.write_csv(out / "validation_predictions.csv", validation)
    with et.atomic_file(out / "model.joblib", binary=True) as stream:
        joblib.dump(model, stream)
    record = {"dataset": dataset, "variant": arm, "metrics": et.classification_metrics(validation.label, probability),
              "seconds": time.perf_counter() - first, "train_records": int(train.patient_key.nunique()),
              "validation_records": int(validation.patient_key.nunique())}
    et.write_json(out / "baseline.json", record)
    run_receipt(run, arm, out, record, ("model.joblib", "validation_predictions.csv", "baseline.json"), "tabular")


def train_arm(run, arm, spec):
    dataset = run.args.dataset
    if arm not in SUPPORTED:
        return
    config = spec["neural_profiles"][arm]
    original = run.args
    cli = copy.copy(original)
    for name, value in config.items():
        setattr(cli, name, value)
    cli.beta, cli.checkpoint_steps = .1, 300
    variant = {"no_graph": "gru"}.get(arm, arm)
    try:
        run.args = cli
        with variant_implementation(run, variant):
            for seed in SEEDS:
                if checked_receipt(run, arm, seed) is not None:
                    continue
                run.event(f"{dataset} {arm} seed {seed} started")
                trained = et.train_neural(run, dataset, variant, seed)
                folder = run.out / "models" / trained["run_id"]
                item = run_receipt(run, arm, folder, trained,
                                   ("best.pt", "config.json", "validation_predictions.csv"), "neural")
                run.event(f"{dataset} {arm} seed {seed} finished. Validation AP {item['validation_metrics']['auprc']:.6f}")
    finally:
        run.args = original


def expected_rows(spec):
    for arm in (*spec["references"], *spec["trees"], *spec["neural_profiles"]):
        seed_values = (None,) if arm in BASELINES or arm in spec["trees"] else SEEDS
        for seed in seed_values:
            yield arm, seed


def inventory(run, spec):
    result = []
    for arm, seed in expected_rows(spec):
        item = checked_receipt(run, arm, seed)
        score = item["validation_metrics"] if item else {}
        result.append({"arm": arm, "seed": seed, "status": "COMPLETE" if item else "PENDING",
                       "validation_auprc": score.get("auprc"), "validation_auroc": score.get("auroc"),
                       "validation_brier": score.get("brier")})
    frame = pd.DataFrame(result)
    et.write_csv(run.out / "ROSTER_STATUS.csv", frame)
    return frame


def merge_shards(run, spec, selected_arm=None):
    for directory in run.args.merge_from:
        origin = CompletionRun(cli(["--dataset", run.args.dataset, "--out", str(directory),
                                    "--prior", str(run.prior), "--v2", str(run.previous_revision)]))
        et.require(origin.out != run.out, "Select a different directory for a training shard.")
        et.require(specification(origin) == spec,
                   "The shard belongs to a different data or experiment protocol.")
        for arm, seed in expected_rows(spec):
            if selected_arm is not None and arm != selected_arm:
                continue
            item = checked_receipt(origin, arm, seed)
            current = checked_receipt(run, arm, seed)
            if item is None or item == current:
                continue
            et.require(current is None, f"Conflicting fits for {arm}/{seed}. The existing fit was preserved.")
            validation_frame(item)
            et.write_json(catalog_path(run, arm, seed), item)
            run.event(f"Verified and merged {arm}/{seed} from {origin.out.name}.")


def develop(run, spec):
    et.require(not (run.out / "EVALUATION_LOCK.json").exists(),
               "This dataset already has a frozen evaluation. Use a new research revision for extra experiments.")
    register_references(run, spec)
    merge_shards(run, spec)
    if run.args.merge_only:
        print(inventory(run, spec).status.value_counts().to_dict(), flush=True)
        return
    for arm in spec["trees"]:
        if not run.args.only or arm in run.args.only:
            train_tree(run, arm)
            inventory(run, spec)
    for arm in spec["neural_profiles"]:
        if not run.args.only or arm in run.args.only:
            merge_shards(run, spec, selected_arm=arm)
            train_arm(run, arm, spec)
            inventory(run, spec)
    print(inventory(run, spec).status.value_counts().to_dict(), flush=True)


def validation_frame(item):
    frame = pd.read_csv(Path(item["folder"]) / "validation_predictions.csv")
    metrics = et.classification_metrics(frame.label, frame.probability)
    tolerances = {"auprc": 1e-10, "auroc": 1e-10, "brier": 1e-8}
    et.require(all(np.isclose(metrics[key], item["validation_metrics"][key], rtol=0, atol=tolerance)
                   for key, tolerance in tolerances.items()),
               f"Saved validation metric did not replay for {item['arm']}/{item['seed']}.")
    return frame


def all_receipts(run, spec):
    items = []
    registrations_missing = []
    for arm, seed in expected_rows(spec):
        item = checked_receipt(run, arm, seed)
        if item is None:
            registrations_missing.append(f"{arm}/{seed if seed is not None else 'fixed'}")
        else:
            items.append(item)
    et.require(not registrations_missing,
               "Held-out outcomes remain sealed. Missing frozen roster entries: " + ", ".join(registrations_missing))
    return items


def evaluation_dependencies(run, dataset, partitions):
    phases = [
        run.folder(0) / "dataset_manifest.json",
        run.folder(2) / "splits" / "split_manifest.csv",
        run.folder(3) / dataset / "train_preprocessor.json",
    ]
    for cohort in partitions:
        if cohort == "internal_test":
            phases.extend((run.folder(3) / dataset / "internal_test.npz",
                           run.folder(0) / f"{dataset}_A" / "observed.npz"))
        else:
            phases.append(run.folder(0) / f"{dataset}_{cohort}" / "file_signatures.csv")
            if dataset == "icu2012":
                phases.append(run.folder(0) / f"{dataset}_{cohort}" / "result.json")
    result = {str(path.resolve()): et.file_hash(path) for path in phases}
    result[str(Path(et.__file__).resolve())] = et.file_hash(Path(et.__file__))
    return result


def scorer_hash():
    functions = (
        checked_receipt, all_receipts, evaluation_dependencies, freeze_evaluation, checked_lock,
        infer_one, raw_frame, write_scored, replay_scored, score_partitions, pair_by_partition,
        validation_frame, ensemble_predictions, variant_implementation, CausalTCN, DecayGRU,
        FixedGraphAttention, add_positions, ExtendedClinicalModel,
    )
    return et.sha_bytes("".join(inspect.getsource(function) for function in functions).encode("utf-8"))


def freeze_evaluation(run, spec):
    dataset = run.args.dataset
    locked_path = run.out / "EVALUATION_LOCK.json"
    if locked_path.exists():
        checked_lock(run, spec)
        return
    items = all_receipts(run, spec)
    comparison = validation_frame(items[0])
    grouped = collections.defaultdict(list)
    for item in items:
        predictions = validation_frame(item)
        et.paired_predictions(comparison, predictions)
        item["policy"] = et.fit_validation_policy(predictions, dataset)
        grouped[item["arm"]].append(predictions)
    policies = {arm: et.fit_validation_policy(ensemble_predictions(frames), dataset)
                for arm, frames in grouped.items()}
    means = {arm: float(np.mean([item["validation_metrics"]["auprc"]
                                for item in items if item["arm"] == arm])) for arm in grouped}
    candidates = ("adaptive", "tuned_focal") if dataset == "icu2012" else ("adaptive",)
    nominated = min(candidates, key=lambda name: (-means[name], name))
    lock = {
        "dataset": dataset,
        "scope": TASKS[dataset]["role"],
        "state": "FROZEN_BEFORE_OUTCOME_SCORING",
        "frozen_at_utc": et.now(),
        "roster_protocol_sha256": et.file_hash(run.out / "COMPARATOR_PROTOCOL.json"),
        "dependencies": evaluation_dependencies(run, dataset, spec["evaluation_partitions"]),
        "scorer_sha256": scorer_hash(),
        "validation_mean_auprc": means,
        "nominated_et_hgt_arm": nominated,
        "entries": items,
        "evaluation_partitions": spec["evaluation_partitions"],
        "ensemble_policies": policies,
        "primary_contrasts": spec["primary_contrasts"],
        "bootstrap_draws": spec["bootstraps"],
    }
    et.write_json(locked_path, lock)
    et.write_json(run.out / "EVALUATION_LOCK.sha256.json", {"sha256": et.file_hash(locked_path)})
    run.event(f"{dataset} frozen before scoring: {len(items)} fitted entries. Nominated ET-HGT: {nominated}")


def checked_lock(run, spec):
    path = run.out / "EVALUATION_LOCK.json"
    et.require(path.is_file(), "Held-out outcomes remain sealed until this dataset has an evaluation lock.")
    current = et.file_hash(path)
    et.require(current == et.read_json(run.out / "EVALUATION_LOCK.sha256.json")["sha256"],
               "The saved evaluation lock changed.")
    lock = et.read_json(path)
    et.require(lock["dataset"] == run.args.dataset and lock["evaluation_partitions"] == spec["evaluation_partitions"],
               "The evaluation scope changed.")
    et.require(lock["roster_protocol_sha256"] == et.file_hash(run.out / "COMPARATOR_PROTOCOL.json"),
               "The comparator protocol changed after freeze.")
    et.require(lock["scorer_sha256"] == scorer_hash(), "The frozen scoring implementation changed.")
    for name, digest in lock["dependencies"].items():
        et.require(et.file_hash(Path(name)) == digest, "A frozen input or model dependency changed.")
    available = all_receipts(run, spec)
    previous = [{k: v for k, v in r.items() if k != "policy"} for r in lock["entries"]]
    et.require(available == previous, "The registered model roster has changed after the freeze.")
    return lock, current


def infer_one(run, item, loaded):
    import joblib
    import time
    from scipy.special import logit

    dataset = item["dataset"]
    folder = Path(item["folder"])
    data, raw = loaded
    if item["model_kind"] == "neural":
        device = et.torch.device("cuda" if run.args.device != "cpu" and et.torch.cuda.is_available() else "cpu")
        with variant_implementation(run, item["variant"]):
            model, meta, cfg, cols, horizons = et.frozen_neural(run, folder, dataset, device)
            return et.neural_predictions(model, data, np.arange(len(data["keys"])), cfg["batch"], device,
                                         dataset, raw, meta, cols, horizons)
    matrix = et.tabular_temporal(data, "latest" if item["variant"] == "last_observation" else "standard")
    frame = et.prediction_keys(data, dataset)
    start = time.perf_counter()
    model = joblib.load(folder / "model.joblib")
    probability = np.full(len(frame), model) if isinstance(model, float) else model.predict_proba(matrix)[:, 1]
    frame["probability"] = probability
    frame["logit"] = logit(probability.clip(1e-8, 1 - 1e-8))
    return frame, None, time.perf_counter() - start


def raw_frame(frame):
    from scipy.special import expit

    return frame.assign(probability=expit(frame.logit))


def write_scored(run, folder, frame, policy, arm, seed, partition, inference_seconds, lock):
    dataset = run.args.dataset
    calibrated, reliability, metrics = et.scores_with_policy(frame, policy, dataset)
    # The cohort report uses patient-clustered uncertainty at event level or hourly risk level.
    ci = et.cluster_statistics(calibrated, repetitions=lock["bootstrap_draws"])
    et.write_csv(folder / "predictions.csv", calibrated)
    et.write_csv(folder / "reliability.csv", reliability)
    result = {
        "dataset": dataset, "partition": partition, "arm": arm, "seed": seed,
        "evaluation_lock_sha256": et.file_hash(run.out / "EVALUATION_LOCK.json"),
        "patients": int(calibrated.patient_key.nunique()),
        "metrics": metrics,
        "intervals": ci,
        "inference_seconds": inference_seconds,
        "prediction_sha256": et.file_hash(folder / "predictions.csv"),
        "reliability_sha256": et.file_hash(folder / "reliability.csv"),
    }
    et.write_json(folder / "metrics.json", result)
    return calibrated, result


def replay_scored(folder, freeze_digest):
    item = et.read_json(folder / "metrics.json")
    path = folder / "predictions.csv"
    et.require(item["evaluation_lock_sha256"] == freeze_digest and
               et.file_hash(path) == item["prediction_sha256"] and
               et.file_hash(folder / "reliability.csv") == item["reliability_sha256"],
               "A scored partition failed replay integrity.")
    frame = pd.read_csv(path)
    metrics = et.classification_metrics(frame.label, frame.probability, item["metrics"]["threshold"])
    et.require(all(np.isclose(metrics[key], item["metrics"][key], rtol=0, atol=1e-10)
                   for key in ("auprc", "auroc", "brier")), "Held-out metric replay did not match.")
    return frame, item


def pair_by_partition(run, lock, partition, frames):
    records = []
    for first, second in lock["primary_contrasts"]:
        baseline = frames[second]
        observed = frames[first]
        result = et.cluster_statistics(observed, baseline, repetitions=lock["bootstrap_draws"])
        records.append({"partition": partition, "candidate": first, "reference": second,
                        "delta_auprc": result["auprc"]["estimate"], "low_95": result["auprc"]["lower_95"],
                        "high_95": result["auprc"]["upper_95"],
                        "delta_auroc": result["auroc"]["estimate"],
                        "auroc_low_95": result["auroc"]["lower_95"],
                        "auroc_high_95": result["auroc"]["upper_95"],
                        "valid_cluster_draws": result["replicates_valid"]})
    et.write_csv(run.out / "evaluation" / partition / "paired_primary_contrasts.csv", pd.DataFrame(records))


def score_partitions(run, spec):
    lock, digest = checked_lock(run, spec)
    for partition in lock["evaluation_partitions"]:
        target = run.out / "evaluation" / partition
        input_data = None
        grouped = collections.defaultdict(list)
        partition_info = []
        alignment = None
        for item in lock["entries"]:
            arm, seed = item["arm"], item["seed"]
            folder = target / arm / str(seed if seed is not None else "fixed")
            if (folder / "metrics.json").is_file():
                scored, receipt = replay_scored(folder, digest)
            else:
                if input_data is None:
                    input_data = et.holdout_temporal(run, lock["dataset"], partition)
                    run.event(f"{spec['evaluation_partitions'][partition]} admitted under lock {digest[:12]}.")
                predictions, forecasts, seconds = infer_one(run, item, input_data)
                scored, receipt = write_scored(run, folder, predictions, item["policy"], arm, seed,
                                               partition, seconds, lock)
                if forecasts is not None:
                    et.write_csv(folder / "forecast_metrics.csv", et.summarize_forecasts(forecasts))
            if alignment is None:
                alignment = scored
            else:
                et.paired_predictions(alignment, scored)
            partition_info.append(receipt)
            grouped[arm].append(scored)
        ensembles = {}
        for arm, runs in grouped.items():
            if len(runs) == 1:
                ensembles[arm] = runs[0]
                continue
            folder = target / arm / "ensemble"
            if (folder / "metrics.json").is_file():
                result = replay_scored(folder, digest)
            else:
                predictions = ensemble_predictions([raw_frame(frame) for frame in runs])
                result = write_scored(run, folder, predictions, lock["ensemble_policies"][arm],
                                      arm, "ensemble", partition, None, lock)
            ensembles[arm] = result[0]
            partition_info.append(result[1])
        pair_by_partition(run, lock, partition, ensembles)
        et.write_json(target / "PARTITION_RECEIPT.json", {"dataset": lock["dataset"], "partition": partition,
                      "evaluation_lock_sha256": digest, "complete": True, "results": partition_info})
        run.event(f"{lock['dataset']} {partition} scored and verified: {len(partition_info)} entries.")


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(TASKS), required=True)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--stage", choices=("develop", "freeze", "evaluate", "report", "status"), default="develop")
    stages.add_argument("--resume", dest="stage", action="store_const", const="resume")
    stages.add_argument("--status", dest="stage", action="store_const", const="status")
    stages.add_argument("--report-only", dest="stage", action="store_const", const="report")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--merge-from", type=Path, nargs="+", default=[])
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--prior", type=Path, default=BASE / "artifacts/local_v1")
    parser.add_argument("--v2", type=Path, default=BASE / "improved_v2")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-root")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = BASE / "completion_v3" / args.dataset
    if args.merge_only and not args.merge_from:
        parser.error("--merge-only requires --merge-from")
    if args.stage == "resume" and (args.only or args.merge_only):
        parser.error("--resume requires the complete roster. Use --stage develop to select specific arms.")
    return args


def main(argv=None):
    args = cli(argv)
    run = CompletionRun(args)
    et.torch.set_num_threads(args.threads)
    scoring = contextlib.nullcontext()
    if args.stage in ("freeze", "evaluate", "resume"):
        from ET_HGT_Sepsis_Frozen_V3 import scoring_context
        scoring = scoring_context(args.dataset)
    with et.exclusive_run(run.out), scoring:
        spec = specification(run)
        if args.only:
            eligible = set(spec["trees"]) | set(spec["neural_profiles"])
            et.require(set(args.only) <= eligible, "A requested development variant is outside the registered roster.")
        if args.stage in ("develop", "resume"):
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=args.threads):
                if args.stage == "develop" or not (run.out / "EVALUATION_LOCK.json").exists():
                    develop(run, spec)
                if args.stage == "resume":
                    freeze_evaluation(run, spec)
                    score_partitions(run, spec)
        elif args.stage == "status":
            print(inventory(run, spec).to_string(index=False))
        elif args.stage == "freeze":
            freeze_evaluation(run, spec)
        elif args.stage == "evaluate":
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=args.threads):
                score_partitions(run, spec)
        elif args.stage == "report":
            from ET_HGT_V3_Report import sheets
            sheets()


if __name__ == "__main__":
    import sys
    sys.modules[Path(__file__).stem] = sys.modules[__name__]
    main()
