"""Exploratory fit-derived lag-distribution control for frozen ET-HGT."""
import argparse
from pathlib import Path
import hashlib
import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


SEEDS = (42, 43, 44)
VARIANT = "lag_matched_fixed"
HOURS = 24
et = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shuffled_order(keys, tag):
    def score(index):
        return hashlib.sha256(f"{tag}:{keys[index]}".encode()).digest()
    return np.array(sorted(range(len(keys)), key=score))


def assign(bank, fit_keys, keys, seed, cohort):
    # Whole schedules preserve dependence between the target windows.
    # For the fit partition, use a derangement to avoid a stay's own schedule.
    if cohort == "fit":
        assert list(keys) == list(fit_keys)
        receiver = shuffled_order(keys, f"fit:{seed}")
        provider = np.roll(receiver, 1)
    else:
        receiver = shuffled_order(keys, f"receive:{seed}:{cohort}")
        order = shuffled_order(fit_keys, f"provide:{seed}:{cohort}")
        provider = np.resize(order, receiver.size)
    assigned = np.empty((len(keys), HOURS, 3), dtype=np.int16)
    assigned[receiver] = bank[provider]
    return assigned


def check_edges(edges):
    lag = np.arange(HOURS)[None, :, None] - edges
    present = edges >= 0
    budget = np.arange(HOURS)-5
    assert np.all(present.sum(axis=-1) == budget.clip(0, 3)[None, :])
    assert np.all((lag[present] >= 6) & (lag[present] <= 23))
    for target in range(6, HOURS):
        donor = np.sort(np.where(present[:,target], edges[:,target], 99), axis=-1)
        assert not ((np.diff(donor, axis=-1)==0) & (donor[:,1:]!=99)).any()


def extract(model, data, original_batch):
    edges = []
    with torch.inference_mode():
        for i in range(0, len(data["keys"]), 48):
            indices = np.arange(i, min(i+48, len(data["keys"])))
            batch = original_batch(data, indices, "cpu")
            edges.append(model(*batch[:4])["graph_edges"][1].numpy())
    out = np.concatenate(edges).astype(np.int16)
    check_edges(out)
    return out


def fixed_forward(graph, state, valid, mode, use_time=True, remove=(), interval_hours=1):
    """Use the original head equations with a fixed batch-aligned donor schedule."""
    assert mode == "adaptive" and use_time and not remove and interval_hours == 1
    batch, length, width = state.shape
    target = torch.arange(length, device=state.device)[None, :, None]
    outputs, edge_sets = [], []
    for branch in (0, 1):
        if branch == 0:
            lags = torch.arange(1, graph.short+1, device=state.device)
            source = (target - lags).expand(batch, -1, -1)
            rel = torch.where(lags == 1, 0, 1)
        else:
            source = graph.batch_edges.to(state.device, dtype=torch.long)
            lags = (target - source).clamp(6, graph.lookback)
            # Preserve the original adaptive branch's learnable relation parameters.
            rel = torch.full_like(lags, 3)
        allowed = (source >= 0) & valid.unsqueeze(-1) & et.gather_history(valid, source)
        q = graph.q[branch](state).reshape(batch, length, graph.heads, width//graph.heads)
        k = graph.k[branch](state).reshape_as(q)
        v = graph.v[branch](state).reshape_as(q)
        bias = graph.relation(rel) + graph.time(torch.log1p(lags.float()).unsqueeze(-1))
        score = (q.unsqueeze(2) * et.gather_history(k, source)).sum(-1) / math.sqrt(width // graph.heads) + bias
        weight = torch.softmax(score.float().masked_fill(~allowed.unsqueeze(-1), -1e9), dim=2)
        weight = (weight * allowed.unsqueeze(-1)).to(v.dtype)
        msg = (weight.unsqueeze(-1)*et.gather_history(v, source)).sum(2).reshape(batch,length,width)
        outputs.append(graph.norm[branch](state+msg)*valid.unsqueeze(-1))
        edge_sets.append(source.masked_fill(~allowed, -1))
    return outputs[0], outputs[1], edge_sets


def lag_summary(edges):
    lag = np.arange(HOURS)[None, :, None]-edges
    bins = np.stack([np.bincount(lag[:,t][edges[:,t]>=0],minlength=24) for t in range(HOURS)])
    return bins


def lag_distance(ref, matched):
    a,b = lag_summary(ref)[6:], lag_summary(matched)[6:]
    p,q = a/a.sum(axis=1, keepdims=True), b/b.sum(axis=1, keepdims=True)
    distances = np.sum(np.abs(p-q), axis=1)/2
    return {"mean_hourly_total_variation": float(distances.mean()),
            "hour_24_total_variation": float(distances[-1]),
            "hour_24_mean_adaptive_lag": float(p[-1]@np.arange(24)),
            "hour_24_mean_matched_lag": float(q[-1]@np.arange(24))}

def main():
    global et
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True,
                        help="Read-only ET-HGT research root with original frozen artifacts.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Separate private run directory. Scored stay rows stay outside the paper ZIP.")
    args = parser.parse_args()
    root, out = args.research_root.resolve(), args.output.resolve()
    assert not out.is_relative_to(root)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True
    import ET_HGT_Completion_V3 as v3
    et = v3.et

    lock_path = root/"completion_v3/icu2012/EVALUATION_LOCK.json"
    lock = et.read_json(lock_path)
    lock_hash = digest(lock_path)
    assert lock_hash == et.read_json(lock_path.with_suffix(".sha256.json"))["sha256"]
    for path, expected in lock["dependencies"].items():
        assert digest(path) == expected
    entries = {entry["seed"]:entry for entry in lock["entries"] if entry["arm"] == "adaptive"}
    assert set(entries) == set(SEEDS)
    prior = root/"artifacts/local_v1"
    upstream = et.read_json(prior/"EXECUTION_STATE.json")
    assert all(upstream["phase_status"][str(n)]=="VALIDATED" for n in range(10))
    def folder(phase):
        return prior/f"phase{phase:02d}"
    refs = {}
    for seed, item in entries.items():
        path = Path(item["folder"])
        for key in ("best.pt", "config.json","validation_predictions.csv"):
            assert digest(path/key)==item["artifacts"][key]
        refs[seed] = path
    dev = folder(3)/"icu2012"
    fit = et.load_npz(dev/"train.npz")
    val = et.load_npz(dev/"validation.npz")
    assert len(fit["keys"]) == 3200 and len(val["keys"]) == 800
    keys = {"fit":fit["keys"], "validation":val["keys"]}
    for cohort in ("B", "C"):
        signatures = pd.read_csv(folder(0)/f"icu2012_{cohort}"/"file_signatures.csv", dtype=str)
        keys[cohort] = signatures.loc[signatures.source.eq(cohort),"record_key"].to_numpy()
        assert len(keys[cohort]) == 4000
    assert len({k for group in keys.values() for k in group})==12000

    config = et.read_json(refs[42]/"config.json")["config"]
    hyperparameters = {k:config[k] for k in ("width","heads","batch","lr","weight_decay","epochs",
                                            "patience","amp","beta","checkpoint_steps","pilot_cap")}
    assert all(all(et.read_json(path/"config.json")["config"][k] == v
                   for k,v in hyperparameters.items()) for path in refs.values())
    run = SimpleNamespace(args=SimpleNamespace(**hyperparameters, device="cpu"),
                          state={"phase_results":dict(upstream["phase_results"]),"runs":{}},
                          folder=folder, root=Path(upstream["data_root"]), out=out,
                          code=digest(__file__), event=lambda message: print(message, flush=True),
                          update=lambda **kwargs: None)

    protocol = {"study": "post-lock exploratory fit-derived, content-independent long-donor control",
                "scope": "Preserve original roster, predictions, results and multiplicity families.",
                "original_lock_sha256": lock_hash, "runner_sha256": run.code,
                "reference_checkpoint_sha256": {str(seed):digest(p/"best.pt") for seed,p in refs.items()},
                "development_input_sha256": {p.name:digest(p) for p in (dev/"train.npz",dev/"validation.npz")},
                "schedule_source": "Per seed, complete long-donor schedules from adaptive forward passes on Set A fit.",
                "assignment": "SHA-256 sort by tagged seed/cohort and stay key, cyclic derangement on fit, balanced cycle for other cohorts.",
                "selection": "Original three seeds and standard training; validation AP, validation-only temperature/F1.",
                "contrast": "frozen adaptive minus lag-matched fixed, ensemble AP in B and C; 2000 nominal paired stay bootstrap draws",
                "report_match": "mean hourly total variation and hour-24 total variation by seed; hour-24 mean lags",
                "frozen_config": hyperparameters, "seeds":list(SEEDS), "device":"CPU FP32, 3 torch threads",
                "environment":et.environment()}
    protocol_path=out/"LAG_MATCH_PROTOCOL.json"
    if protocol_path.exists():
        assert et.read_json(protocol_path)==protocol
    else:
        et.write_json(protocol_path,protocol)
    original_batch=et.temporal_batch
    original_model=et.ClinicalModel
    original_relation=et.TemporalRelations

    class FixedRelation(original_relation):
        forward = fixed_forward

    class FixedLagModel(original_model):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.graph.__class__ = FixedRelation
        def forward(self, *a, **kw):
            self.graph.batch_edges = self.next_edges
            return super().forward(*a, **kw)

    schedules = {}
    active_seed = 42
    current_edges = None

    def match_batch(data, indices, device="cpu"):
        nonlocal current_edges
        pool = schedules[active_seed]
        current_edges = torch.as_tensor(np.stack([pool[data["keys"][i]] for i in indices]))
        return original_batch(data,indices,device)

    class LagMatchedModel(FixedLagModel):
        def forward(self, *a, **kw):
            self.next_edges = current_edges
            return super().forward(*a, **kw)

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    reference_models={}
    for seed, path in refs.items():
        model, *_ = et.frozen_neural(run,path,"icu2012","cpu")
        reference_models[seed]=model
        bank=extract(model,fit,original_batch)
        assigned={part:assign(bank,keys["fit"],ids,seed,part) for part,ids in keys.items()}
        for part, array in assigned.items():
            check_edges(array)
            if part == "fit":
                assert np.array_equal(lag_summary(bank),lag_summary(array))
        schedules[seed] = {key:edge for part, ids in keys.items() for key, edge in zip(ids, assigned[part])}
        # The fixed attention path must reproduce the reference when given its own edges.
        with torch.inference_mode():
            sample = original_batch(fit,np.arange(12),"cpu")
            expected = model(*sample[:4])
            state, _summary, _tokens = model.observations(*sample[:4])
            state = model.history(state)[0]
            graph = model.graph
            graph.batch_edges = expected["graph_edges"][1]
            reference = graph(state, sample[3], "adaptive")
            matched = fixed_forward(graph,state,sample[3],"adaptive")
            for x,y in zip(reference[:2], matched[:2]):
                torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-6)
        print(f"Seed {seed}: legal fixed schedules for all frozen keys",flush=True)
    print("Protocol, donor budgets and attention parity verified",flush=True)
    et.NEURAL[VARIANT]={}
    run.state["phase_results"]["3"]=digest(protocol_path)
    models, vals = {}, []
    for seed in SEEDS:
        active_seed=seed
        et.ClinicalModel=LagMatchedModel
        et.temporal_batch=match_batch
        result=et.train_neural(run,"icu2012",VARIANT,seed)
        p=out/"models"/result["run_id"]
        vals.append(pd.read_csv(p/"validation_predictions.csv"))
        models[seed]=p
    fit_policies = {"ensemble":et.fit_validation_policy(v3.ensemble_predictions(vals),"icu2012"),
                    "seed":{str(seed):et.fit_validation_policy(v,"icu2012") for seed,v in zip(SEEDS,vals)}}
    scoring_lock = {"protocol_sha256":digest(protocol_path),
                    "checkpoint_sha256":{str(s):digest(p/"best.pt") for s,p in models.items()},
                    "validation_predictions_sha256":{str(s):digest(p/"validation_predictions.csv") for s,p in models.items()},
                    "policies":fit_policies}
    scoring_path = out/"LAG_MATCH_EVALUATION_LOCK.json"
    if scoring_path.exists():
        assert et.read_json(scoring_path)==scoring_lock
    else:
        et.write_json(scoring_path,scoring_lock)
    print("Matched control frozen before holdout scoring",flush=True)

    reports=[]    
    for cohort in ("B","C"):
        data,_=et.holdout_temporal(run,"icu2012",cohort)
        assert set(data["keys"])==set(keys[cohort])
        roster=[] 
        distances=[]
        for seed in SEEDS:
            active_seed=seed
            trained,meta,cfg,cols,hor=et.frozen_neural(run,models[seed],"icu2012","cpu")
            saved, _, _=et.neural_predictions(trained,data,np.arange(len(data["keys"])),cfg["batch"],
                                               "cpu","icu2012",None,meta,cols,hor)
            roster.append(saved)
            ref_edges=extract(reference_models[seed],data,original_batch)
            assigned=np.stack([schedules[seed][key] for key in data["keys"]])
            distances.append({"seed":seed, **lag_distance(ref_edges,assigned)})
        control=v3.ensemble_predictions(roster)
        control,_,met=et.scores_with_policy(control,fit_policies["ensemble"],"icu2012")
        reference,_=v3.replay_scored(lock_path.parent/"evaluation"/cohort/"adaptive"/"ensemble",lock_hash)
        pair=et.cluster_statistics(reference,control,repetitions=2000,seed=42)
        reports.append({"cohort":cohort,"adaptive_ap":et.classification_metrics(reference.label,reference.probability)["auprc"],
                        "matched_ap":met["auprc"],"paired":pair,"lag_agreement_by_seed":distances})
        print(cohort, reports[-1], flush=True)
    et.write_json(out/"LAG_MATCH_AGGREGATE.json",{"evaluation_lock_sha256":digest(scoring_path),
                  "holdout":reports, "run_receipts":{str(s):digest(p/"result.json") for s,p in models.items()}})


if __name__ == "__main__":
    main()
