#!/usr/bin/env python3
"""ET-HGT clinical research pipeline. Run with --help for phase and resume options."""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import gzip
import hashlib
import inspect
import io
import json
import math
import os
import platform
import re
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


PHASE_NAMES = (
    "Dataset ingestion and provenance", "Clinical cohorts and targets",
    "Patient partitions and timelines", "Missingness-aware feature engineering",
    "Typed clinical observations and windows", "Evolving patient graph",
    "Temporal heterogeneous graph transformer", "Clinical classification",
    "Observed physiological forecasts", "Forecast-informed gating",
    "Development training", "Calibration uncertainty and alerting",
    "Explanation fidelity", "Baselines and ablations", "Locked evaluation",
    "Efficiency and reproducibility", "Scientific synthesis",
)
PHASE_MODULES = (
    (), (), ("M2",), ("M1", "M2"), ("M1", "M3"), ("M3", "M4"),
    ("M5", "M6", "M7"), ("M8",), ("M9", "M11"), ("M9", "M10", "M11"),
    ("M11",), ("M12", "M13", "M15"), ("M14",), ("M16",),
    ("M12", "M15", "M16"), (), ("M16",),
)
SEP_VITAL = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2")
SEP_STATIC = ("Age", "Gender", "Unit1", "Unit2", "HospAdmTime")
SEP_FEATURES = SEP_VITAL + tuple(
    "BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos Calcium Chloride "
    "Creatinine Bilirubin_direct Glucose Lactate Magnesium Phosphate Potassium "
    "Bilirubin_total TroponinI Hct Hgb PTT WBC Fibrinogen Platelets".split()
) + SEP_STATIC + ("ICULOS",)
ICU_STATIC = ("Age", "Gender", "Height", "ICUType")
ICU_VITAL = ("HR", "Temp", "SysABP", "DiasABP", "MAP", "RespRate", "SaO2",
             "NISysABP", "NIDiasABP", "NIMAP", "GCS", "MechVent")
FORECAST_FEATURES = {
    "sepsis2019": ("HR", "MAP", "Resp", "O2Sat", "Temp"),
    "icu2012": ("HR", "MAP", "RespRate", "SaO2", "Temp"),
}
PHASES = {}
SOURCE_FORMAT_VERSION = 1


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_bytes(value):
    return json.dumps(json_value(value), sort_keys=True, allow_nan=False).encode()


@contextlib.contextmanager
def atomic_file(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    stream = tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False, **options,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as stream:
        json.dump(json_value(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_csv(path, frame):
    with atomic_file(path) as stream:
        frame.to_csv(stream, index=False, lineterminator="\n")


def save_arrays(path, **arrays):
    with atomic_file(path, binary=True) as stream:
        np.savez(stream, **arrays)


def key(dataset, identifier):
    return sha_bytes(f"ET-HGT|{dataset}|{identifier}".encode())


def environment():
    import importlib.metadata

    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "reportlab",
                 "Pillow", "python-docx", "openpyxl", "lightgbm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "logical_cores": os.cpu_count(), "packages": versions}


@contextlib.contextmanager
def exclusive_run(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Blocked("Another writer owns this run directory.") from exc
        yield


class Blocked(RuntimeError):
    """An unsatisfied research gate or missing execution resource."""


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out).resolve()
        self.root = Path(args.data_root).resolve() if args.data_root else None
        self.path = self.out / "EXECUTION_STATE.json"
        self.code = file_hash(Path(__file__))
        self.state = (read_json(self.path) if self.path.exists() else {
            "schema_version": 1, "phase_status": {str(n): "NOT_STARTED" for n in range(17)},
            "steps": {}, "runs": {}, "failed_tasks": [], "interrupted_tasks": [],
            "training_epoch": None, "global_step": None, "latest_compatible_checkpoint": None,
        })
        if self.root is None and self.state.get("data_root"):
            self.root = Path(self.state["data_root"])
        if self.root is not None:
            require(self.out != self.root and self.root not in self.out.parents,
                    "Output must be outside the raw dataset directory.")
            prior = self.state.get("data_root")
            require(prior is None or Path(prior).resolve() == self.root,
                    "This output directory belongs to a different dataset root.")
            self.state["data_root"] = str(self.root)
        self.phase = None

    def update(self, **fields):
        self.state.update(fields)
        phases = self.state["phase_status"]
        complete = [int(n) for n, status in phases.items() if status == "VALIDATED"]
        pending = sorted(set(range(17)) - set(complete))
        completed_modules = [
            f"M{m}" for m in range(1, 17)
            if all(n in complete for n, row in enumerate(PHASE_MODULES) if f"M{m}" in row)
        ]
        self.state.update(updated_utc=now(), code_sha256=self.code, completed_phases=complete,
                          pending_phases=pending, completed_modules=completed_modules,
                          pending_modules=[f"M{m}" for m in range(1, 17)
                                           if f"M{m}" not in completed_modules],
                          completed_runs=sorted(k for k, v in self.state["runs"].items()
                                                if v.get("status") == "VALIDATED"),
                          next_phase=pending[0] if pending else None)
        write_json(self.path, self.state)

    def event(self, message):
        line = f"{now()} {message}"
        print(line, flush=True)
        log = self.out / "logs" / "pipeline.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def folder(self, phase):
        return self.out / f"phase{phase:02d}"

    def step(self, name, function, *dependencies):
        tag = f"P{self.phase:02d}/{name}"
        prior = self.state["steps"].get(tag)
        signature = sha_bytes(json_bytes(dependencies))
        folder = self.folder(self.phase) / name
        marker = folder / "result.json"
        if marker.is_file():
            record = read_json(marker)
            valid = (record["signature"] == signature and
                     all((folder / p).is_file() and file_hash(folder / p) == digest
                         for p, digest in record["artifacts"].items()))
            if valid:
                self.state["steps"][tag] = record
                self.update(current_subtask=tag)
                self.event(f"{tag} verified and reused")
                return record["results"]
            raise Blocked(f"{tag} artifact or compatibility check failed. Preserve it and use a new output root.")
        require(prior is None or prior["status"] != "VALIDATED", f"{tag} commit record is missing.")
        self.state["steps"][tag] = {"status": "IN_PROGRESS", "signature": signature}
        self.update(current_subtask=tag, current_dataset=name)
        folder.mkdir(parents=True, exist_ok=True)
        self.event(f"{tag} started")
        results = function(folder)
        artifacts = {p.relative_to(folder).as_posix(): file_hash(p)
                     for p in sorted(folder.rglob("*"))
                     if p.is_file() and p != marker and not p.name.endswith(".tmp")}
        record = {"status": "VALIDATED", "signature": signature, "artifacts": artifacts,
                  "results": results, "code_sha256": self.code, "committed_utc": now()}
        write_json(marker, record)
        self.state["steps"][tag] = record
        self.update(current_subtask=tag)
        self.event(f"{tag} validated")
        return results

    def run_phase(self, index):
        self.phase = index
        status = self.state["phase_status"]
        if index and status[str(index - 1)] != "VALIDATED":
            raise Blocked(f"Phase {index - 1} must pass before Phase {index}.")
        if index not in PHASES:
            raise Blocked(f"Phase {index} implementation has not been registered.")
        if status[str(index)] == "VALIDATED":
            manifest = self.folder(index) / "phase_result.json"
            if not manifest.exists() or self.state.get("phase_results", {}).get(str(index)) != file_hash(manifest):
                raise Blocked(f"Phase {index} manifest is missing or changed.")
            phase_record = read_json(manifest)
            for tag in phase_record["steps"]:
                record = self.state["steps"][tag]
                folder = self.folder(index) / tag.split("/", 1)[1]
                if any(not (folder / name).is_file() for name in record["artifacts"]):
                    raise Blocked(f"Missing validated artifact in {tag}.")
            self.event(f"Phase {index} already validated")
            return
        status[str(index)] = "IN_PROGRESS"
        self.update(current_phase=index, current_module=list(PHASE_MODULES[index]),
                    current_subtask="phase entry", execution_status="IN_PROGRESS")
        self.event(f"Phase {index} {PHASE_NAMES[index]}")
        try:
            results = PHASES[index](self)
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, KeyboardInterrupt):
                stage = "INTERRUPTED"
            elif isinstance(error, Blocked):
                stage = "BLOCKED"
            else:
                stage = "FAILED"
            status[str(index)] = stage
            journal = "interrupted_tasks" if stage == "INTERRUPTED" else "failed_tasks"
            details = {"phase": index, "subtask": self.state.get("current_subtask"),
                       "status": stage, "reason": str(error), "utc": now()}
            self.state[journal].append(details)
            self.update(execution_status=stage, next_action=details)
            raise
        manifest = self.folder(index) / "phase_result.json"
        write_json(manifest, {"phase": index, "title": PHASE_NAMES[index], "results": results,
                              "steps": sorted(k for k in self.state["steps"] if k.startswith(f"P{index:02d}/")),
                              "code_sha256": self.code, "completed_utc": now()})
        self.state.setdefault("phase_results", {})[str(index)] = file_hash(manifest)
        status[str(index)] = "VALIDATED"
        self.update(execution_status="VALIDATED", current_subtask="phase accepted",
                    next_action=f"Phase {index + 1}" if index < 16 else "Completed")
        self.event(f"Phase {index} validated")


def source_paths(root):
    if root is None or not root.is_dir():
        raise Blocked("Supply --data-root pointing to the extracted IEEE Dataset directory.")
    paths = {
        "sepsis": root / "PhysioNet_2019_Clinical_Dataset" / "training",
        "icu": root / "challenge-2012-1.0.0" /
        "predicting-mortality-of-icu-patients-the-physionet-computing-in-cardiology-challenge-2012-1.0.0",
        "uci": root / "diabetes+130-us+hospitals+for+years+1999-2008",
        "mimic": root / "mimic-iv-clinical-database-demo-2.2" /
        "mimic-iv-clinical-database-demo-2.2",
    }
    for name, path in paths.items():
        require(path.is_dir(), f"Missing source directory for {name}.")
    return paths


def snapshot(paths, root):
    entries = []
    for path in sorted(paths):
        info = path.stat()
        entries.append((path.relative_to(root).as_posix(), info.st_size, info.st_mtime_ns))
    return sha_bytes(json_bytes(entries))


def source_record(catalog, dataset, partition, identifier, payload):
    digest = sha_bytes(payload)
    catalog.write(f"{key(dataset, identifier)},{partition},{len(payload)},{digest}\n")
    return digest


def matrix_stats(values, features):
    rows = []
    for j, name in enumerate(features):
        column = values[:, j]
        observed = column[np.isfinite(column)]
        count = len(observed)
        row = {"feature": name, "rows": len(column), "observed": count,
               "missing_fraction": 1 - count / len(column) if len(column) else None}
        if count:
            q1, q2, q3 = np.percentile(observed, [25, 50, 75])
            sd = float(observed.std(ddof=1, dtype=np.float64)) if count > 1 else None
            iqr = q3 - q1
            row.update(mean=observed.mean(dtype=np.float64), sd=sd,
                       variance=sd ** 2 if sd is not None else None,
                       q1=q1, median=q2, q3=q3, iqr=iqr, minimum=observed.min(),
                       maximum=observed.max(),
                       tukey_outliers=int(((observed < q1 - 1.5 * iqr)
                                           | (observed > q3 + 1.5 * iqr)).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def read_sepsis(payload, labels):
    header = payload.split(b"\n", 1)[0].decode("ascii").strip().split("|")
    require(header == [*SEP_FEATURES, "SepsisLabel"], "PhysioNet 2019 header differs.")
    cols = tuple(range(len(SEP_FEATURES) + int(labels)))
    values = np.loadtxt(io.BytesIO(payload), delimiter="|", skiprows=1,
                        dtype=np.float32, ndmin=2, usecols=cols)
    require(len(values) > 0, "Empty PhysioNet 2019 trajectory.")
    require(np.isfinite(values[:, len(SEP_FEATURES) - 1]).all() and
            np.all(np.diff(values[:, len(SEP_FEATURES) - 1]) == 1),
            "Invalid PhysioNet 2019 hourly grid.")
    if not labels:
        return values, None
    target = values[:, -1]
    require(np.isin(target, (0, 1)).all() and (np.diff(target) >= 0).all(),
            "Invalid PhysioNet 2019 source label sequence.")
    return values[:, :-1], target.astype(np.int8)


def audit_sepsis(files, site, out):
    development = site == "A"
    identities, offsets, sequences, targets, patient_rows = [], [0], [], [], []
    hashes = Counter()
    schema = ("|".join((*SEP_FEATURES, "SepsisLabel"))).encode()
    with atomic_file(out / "file_signatures.csv") as catalog:
        catalog.write("record_key,source,bytes,sha256\n")
        for file in files:
            payload = file.read_bytes()
            require(payload.split(b"\n", 1)[0].strip() == schema, "PhysioNet 2019 schema drift.")
            hashes[source_record(catalog, "sepsis2019", site, file.stem, payload)] += 1
            identities.append(key("sepsis2019", file.stem))
            if development:
                values, target = read_sepsis(payload, labels=True)
                sequences.append(values)
                targets.append(target)
                offsets.append(offsets[-1] + len(target))
                positive = np.flatnonzero(target)
                patient_rows.append((len(target), len(positive), positive[0] if len(positive) else -1))
    require(len(identities) > 0 and len(set(identities)) == len(identities),
            "PhysioNet 2019 unique record gate failed.")
    duplicates = sum(v - 1 for v in hashes.values())
    require(duplicates == 0, "PhysioNet 2019 found identical source files within cohort.")
    result = {"records": len(identities), "sha256_duplicates": duplicates,
              "feature_count": len(SEP_FEATURES), "clinical_outcomes_profiled": development}
    if development:
        X, y = np.concatenate(sequences), np.concatenate(targets)
        lengths, positives, first = np.asarray(patient_rows).T
        save_arrays(out / "observed.npz", x=X, y=y, keys=np.asarray(identities),
                    offsets=np.asarray(offsets), features=np.asarray(SEP_FEATURES))
        write_csv(out / "variables.csv", matrix_stats(X, SEP_FEATURES))
        first_rows = X[np.asarray(offsets[:-1])]
        result.update(hours=len(y), positive_records=int((positives > 0).sum()),
                      positive_hours=int(positives.sum()), first_hour_positive=int((first == 0).sum()),
                      duration_median_hours=float(np.median(lengths)),
                      age_median_years=float(np.nanmedian(first_rows[:, SEP_FEATURES.index("Age")])))
        save_arrays(out / "distributions.npz", duration=lengths, first_positive_hour=first[first >= 0],
                    age=first_rows[:, SEP_FEATURES.index("Age")], gender=first_rows[:, SEP_FEATURES.index("Gender")])
    return result


ICU_TIME = re.compile(r"^(\d{2,3}):([0-5]\d)$")


def parse_icu(payload, record_id):
    reader = csv.DictReader(io.StringIO(payload.decode("ascii")))
    require(reader.fieldnames == ["Time", "Parameter", "Value"], "PhysioNet 2012 schema differs.")
    observed = []
    records = []
    for row in reader:
        match = ICU_TIME.fullmatch(row["Time"])
        require(match is not None, "Invalid ICU timestamp format.")
        minute = int(match[1]) * 60 + int(match[2])
        name = row["Parameter"].strip()
        if name == "RecordID":
            records.append(row["Value"])
        else:
            value = float(row["Value"])
            observed.append((minute, name, value))
    require(records == [record_id], "ICU record identifier disagrees with file name.")
    return observed


def icu_outcomes(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and
                {"RecordID", "In-hospital_death"} <= set(reader.fieldnames), "ICU outcome schema differs.")
        rows = list(reader)
    require(all(r["In-hospital_death"] in {"0", "1"} for r in rows), "Invalid ICU mortality encoding.")
    outcomes = {r["RecordID"]: int(r["In-hospital_death"]) for r in rows}
    require(len(outcomes) == len(rows), "Duplicate ICU outcome records.")
    return outcomes


def icu_grids(rows, features, bin_minutes):
    lookup = {name: j for j, name in enumerate(features)}
    bins = 2880 // bin_minutes
    values = np.full((bins, len(features)), np.nan, np.float32)
    minutes = np.full(values.shape, -1, np.int16)
    for minute, name, value in rows:
        if minute >= 2880 or name not in lookup or value == -1 or not math.isfinite(value):
            continue
        i, j = minute // bin_minutes, lookup[name]
        if minute >= minutes[i, j]:
            values[i, j] = value
            minutes[i, j] = minute
    return values, minutes


def audit_icu(root, cohort, out):
    letter = cohort.lower()
    outcomes_path = root / f"Outcomes-{letter}.txt"
    outcomes = icu_outcomes(outcomes_path)
    primary = root / f"set-{letter}"
    alternate = root / "phase1" / f"set-{letter}"
    paths = {p.stem: p for p in primary.glob("*.txt") if p.stem.isdecimal()}
    alternates = {p.stem: p for p in alternate.glob("*.txt") if p.stem.isdecimal()}
    differences = Counter()
    data, ids = [], set()
    events = Counter()
    observed_gaps = []
    names = set()
    archive = root / "set-c.tar.gz"
    with atomic_file(out / "file_signatures.csv") as catalog:
        catalog.write("record_key,source,bytes,sha256\n")

        def visit(identifier, payload):
            require(identifier not in ids, "Duplicate ICU member.")
            ids.add(identifier)
            digest = source_record(catalog, "icu2012", cohort, identifier, payload)
            if identifier in alternates:
                other = alternates[identifier].read_bytes()
                alt_digest = source_record(catalog, "icu2012", f"{cohort}_phase1", identifier, other)
                differences["byte_hash_differences"] += digest != alt_digest
                lines, alt_lines = payload.splitlines(), other.splitlines()
                differences["normalized_row_multiset_differences"] += sorted(lines) != sorted(alt_lines)
                differences["root_more_rows"] += len(lines) > len(alt_lines)
                differences["alternate_more_rows"] += len(lines) < len(alt_lines)
            rows = parse_icu(payload, identifier)
            unnamed = sum(not name for _, name, _ in rows)
            events["unnamed_source_rows_excluded"] += unnamed
            events["records_with_unnamed_source_rows"] += bool(unnamed)
            rows = [(minute, name, value) for minute, name, value in rows if name]
            if cohort == "A":
                data.append((identifier, rows))
                counts = Counter((minute, name) for minute, name, _ in rows)
                events["source_rows"] += len(rows)
                events["repeated_minute_variable_rows"] += sum(n - 1 for n in counts.values())
                events["sentinel_minus_one"] += sum(value == -1 for _, _, value in rows)
                events["events_at_or_after_48h"] += sum(minute >= 2880 for minute, _, _ in rows)
                event_times = sorted({minute for minute, _, value in rows
                                      if math.isfinite(value) and value != -1})
                observed_gaps.extend(np.diff(event_times).tolist())
                names.update(name for _, name, _ in rows)

        if cohort == "C":
            with tarfile.open(archive, "r|gz") as package:
                for member in package:
                    basename = Path(member.name).name
                    if basename.endswith(".txt") and basename[:-4].isdecimal():
                        require(member.isfile(), "Numeric Set C member is not a regular file.")
                        with package.extractfile(member) as stream:
                            visit(basename[:-4], stream.read())
        else:
            for identifier, path in sorted(paths.items()):
                visit(identifier, path.read_bytes())
            require(not alternates or set(alternates) == ids, "ICU alternate copy membership differs.")
    require(ids == set(outcomes) and ids, "ICU source and outcomes keys differ.")
    result = {"records": len(ids), "outcome_rows": len(outcomes), "unmatched": 0,
              "outcome_sha256": file_hash(outcomes_path), "alternate_records": len(alternates),
              "version_comparison": dict(differences), "clinical_outcomes_profiled": cohort == "A"}
    if cohort == "C":
        result["archive_sha256"] = file_hash(archive)
        result.update(events)
    if cohort == "A":
        features = tuple(sorted(names))
        count = len(data)
        X = np.full((count, 48, len(features)), np.nan, np.float32)
        minute = np.full(X.shape, -1, np.int16)
        for index, (_, rows) in enumerate(data):
            X[index], minute[index] = icu_grids(rows, features, 60)
        labels = np.asarray([outcomes[i] for i, _ in data], dtype=np.int8)
        save_arrays(out / "observed.npz", x=X, minute=minute, y=labels,
                    keys=np.asarray([key("icu2012", i) for i, _ in data]), features=np.asarray(features))
        write_csv(out / "variables.csv", matrix_stats(X.reshape(-1, len(features)), features))
        save_arrays(out / "distributions.npz", gap_minutes=np.asarray(observed_gaps, dtype=np.int16),
                    measured_bins=np.isfinite(X).any(axis=-1).sum(axis=-1),
                    age=X[:, 0, features.index("Age")])
        result.update(positive_records=int(labels.sum()), feature_count=len(features),
                      first_48h_hour_bins=count * 48, **events)
    return result


def read_uci_mapping(path):
    sections = {}
    field = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if not row or not row[0].strip():
                continue
            code = row[0].strip()
            if code.endswith("_id"):
                field = code
                sections[field] = {}
                continue
            require(field is not None and len(row) == 2, "Malformed UCI mapping row.")
            require(code not in sections[field], "Duplicate code within UCI dictionary section.")
            sections[field][code] = row[1].strip()
    expected = {"admission_type_id", "discharge_disposition_id", "admission_source_id"}
    require(set(sections) == expected, "Unexpected UCI dictionary sections.")
    return sections


def audit_uci(root, out):
    path = root / "diabetic_data.csv"
    mapping_path = root / "IDS_mapping.csv"
    mapping = read_uci_mapping(mapping_path)
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    require(data.encounter_id.is_unique, "Duplicate UCI encounter keys.")
    require(data.patient_nbr.str.isdecimal().all() and data.encounter_id.str.isdecimal().all(),
            "Invalid UCI grouping or encounter keys.")
    require(data.readmitted.isin(["NO", ">30", "<30"]).all(), "Unexpected UCI source outcome.")
    category = []
    for field in ("race", "gender", "age", "readmitted", *mapping):
        for name, count in data[field].value_counts().items():
            category.append({"field": field, "category": name, "count": count,
                             "description": mapping.get(field, {}).get(name)})
    write_csv(out / "categories.csv", pd.DataFrame(category))
    numeric = data.filter(regex=r"^(time_in_hospital|num_|number_)").apply(pd.to_numeric)
    write_csv(out / "variables.csv", matrix_stats(numeric.to_numpy(), numeric.columns))
    missing = pd.DataFrame({"feature": data.columns, "rows": len(data),
                            "unknown_or_blank": (data.eq("?") | data.eq("")).sum().to_numpy(),
                            "literal_None": data.eq("None").sum().to_numpy()})
    write_csv(out / "missingness.csv", missing)
    write_json(out / "mapping.json", mapping)
    save_arrays(out / "distributions.npz", stay_days=numeric.time_in_hospital.to_numpy(),
                encounters_per_patient=data.groupby("patient_nbr").size().to_numpy())
    return {"records": len(data), "patients": int(data.patient_nbr.nunique()), "columns": len(data.columns),
            "sha256": file_hash(path), "mapping_sha256": file_hash(mapping_path),
            "outcomes_unfiltered": data.readmitted.value_counts().to_dict(),
            "temporal_event_times": False}


def audit_mimic(root, out):
    results = []
    identity_sets = {}
    registry = {}
    for namespace, table, field in (("hosp", "patients", "subject_id"),
                                    ("hosp", "admissions", "hadm_id"),
                                    ("icu", "icustays", "stay_id")):
        table_path = root / namespace / f"{table}.csv.gz"
        source = pd.read_csv(table_path)
        require(source[field].notna().all() and source[field].is_unique, f"MIMIC {table} key is invalid.")
        registry[table] = source
        identity_sets[field] = set(source[field])
    admissions, stays = registry["admissions"], registry["icustays"]
    require(admissions.subject_id.isin(identity_sets["subject_id"]).all(), "MIMIC admission patient join failed.")
    require(stays.hadm_id.isin(identity_sets["hadm_id"]).all() and
            stays.hadm_id.map(admissions.set_index("hadm_id").subject_id).eq(stays.subject_id).all(),
            "MIMIC ICU stay composite join failed.")
    feature_rows, categorical = [], []
    chosen = {"labevents", "chartevents", "emar", "inputevents", "procedureevents", "outputevents"}
    for path in sorted(root.glob("*/*.csv.gz")):
        name = path.name.removesuffix(".csv.gz")
        result = {"table": f"{path.parent.name}/{name}", "sha256": file_hash(path),
                  "compressed_bytes": path.stat().st_size}
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            fields = next(csv.reader(stream))
        counts = Counter()
        missing = Counter()
        for chunk in pd.read_csv(path, chunksize=50000, low_memory=False, dtype=str):
            counts["rows"] += len(chunk)
            missing.update(chunk.isna().sum().to_dict())
            for field, known in identity_sets.items():
                if field in chunk:
                    current = chunk[field].dropna()
                    counts[f"unmatched_{field}"] += int((~current.isin({str(i) for i in known})).sum())
            if name in chosen:
                event_field = next((s for s in ("charttime", "starttime") if s in fields), None)
                if event_field:
                    event = pd.to_datetime(chunk[event_field], errors="coerce")
                    stored = pd.to_datetime(chunk["storetime"], errors="coerce") if "storetime" in fields else None
                    counts["invalid_event_time"] += int(event.isna().sum())
                    if stored is not None:
                        counts["invalid_store_time"] += int(stored.isna().sum())
                        counts["stored_later_than_event"] += int((stored > event).sum())
        result.update(columns=len(fields), **counts)
        results.append(result)
        feature_rows.extend({"table": result["table"], "field": f, "rows": counts["rows"],
                             "missing": missing[f]} for f in fields)
    patients = registry["patients"]
    for field, frame in (("gender", patients), ("race", admissions), ("first_careunit", stays)):
        categorical.extend({"field": field, "category": value, "count": count}
                           for value, count in frame[field].value_counts(dropna=False).items())
    write_csv(out / "tables.csv", pd.DataFrame(results))
    write_csv(out / "fields.csv", pd.DataFrame(feature_rows))
    write_csv(out / "categories.csv", pd.DataFrame(categorical))
    save_arrays(out / "distributions.npz", age=patients.anchor_age.to_numpy(),
                icu_los_days=stays.los.to_numpy(), admissions_per_patient=admissions.groupby("subject_id").size().to_numpy())
    return {"patients": len(patients), "admissions": len(admissions), "icu_stays": len(stays),
            "csv_tables": len(results), "clinical_modeling_role": "technical graph validation only"}


def phase_zero(run):
    src = source_paths(run.root)
    summaries = {}
    for site in "AB":
        files = sorted((src["sepsis"] / f"training_set{site}").glob("*.psv"))
        summaries[f"sepsis2019_{site}"] = run.step(
            f"sepsis2019_{site}", lambda out: audit_sepsis(files, site, out),
            SOURCE_FORMAT_VERSION, snapshot(files, src["sepsis"]),
        )
    for cohort in "ABC":
        letter = cohort.lower()
        root = src["icu"]
        files = [root / f"Outcomes-{letter}.txt"]
        if cohort == "C":
            files.append(root / "set-c.tar.gz")
        else:
            files.extend(p for prefix in (root, root / "phase1")
                         for p in (prefix / f"set-{letter}").glob("*.txt") if p.stem.isdecimal())
        summaries[f"icu2012_{cohort}"] = run.step(
            f"icu2012_{cohort}", lambda out: audit_icu(root, cohort, out),
            SOURCE_FORMAT_VERSION, snapshot(files, root),
        )
    for dataset, func, files in (
        ("uci", audit_uci, list(src["uci"].glob("*.csv"))),
        ("mimic", audit_mimic, list(src["mimic"].glob("*/*.csv.gz"))),
    ):
        summaries[dataset] = run.step(dataset, lambda out: func(src[dataset], out),
                                      SOURCE_FORMAT_VERSION, snapshot(files, src[dataset]))
    for dataset, cohorts in (("sepsis2019", "AB"), ("icu2012", "ABC")):
        seen, seen_hash = set(), set()
        for cohort in cohorts:
            frame = pd.read_csv(run.folder(0) / f"{dataset}_{cohort}" / "file_signatures.csv", dtype=str)
            frame = frame[frame.source == cohort]
            require(not (seen & set(frame.record_key)), f"Cross-cohort overlap in {dataset}.")
            require(not (seen_hash & set(frame.sha256)), f"Cross-cohort identical files in {dataset}.")
            seen.update(frame.record_key)
            seen_hash.update(frame.sha256)
    write_json(run.folder(0) / "dataset_manifest.json", {"cohorts": summaries,
               "environment": environment(), "source_format_version": SOURCE_FORMAT_VERSION})
    return summaries


PHASES[0] = phase_zero


def uci_cohort(source, mapping):
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    disposition = mapping["discharge_disposition_id"]
    ineligible = {
        code for code, text in disposition.items()
        if any(token in text.casefold() for token in ("expired", "hospice", "still patient", "admitted as an inpatient"))
    }
    unknown = {code for code, text in disposition.items()
               if text.strip().casefold() in {"null", "not mapped", "unknown/invalid"}}
    unknown |= set(frame.discharge_disposition_id) - set(disposition)
    excluded = frame.discharge_disposition_id.isin(ineligible)
    eligible = frame.loc[~excluded].copy()
    eligible["patient_key"] = [key("uci", value) for value in eligible.patient_nbr]
    eligible["encounter_key"] = [key("uci_encounter", value) for value in eligible.encounter_id]
    eligible["label"] = eligible.readmitted.eq("<30").astype(np.int8)
    eligible["unknown_disposition"] = eligible.discharge_disposition_id.isin(unknown)
    summary = {"source_encounters": len(frame), "excluded_encounters": int(excluded.sum()),
               "eligible_encounters": len(eligible), "eligible_patients": int(eligible.patient_key.nunique()),
               "eligible_positive_encounters": int(eligible.label.sum()),
               "unknown_disposition_encounters": int(eligible.unknown_disposition.sum()),
               "precluding_disposition_codes": sorted(ineligible),
               "unknown_disposition_codes": sorted(unknown)}
    return eligible, summary


def label_step(run, out):
    src = source_paths(run.root)
    mapping = read_json(run.folder(0) / "uci" / "mapping.json")
    uci, uci_summary = uci_cohort(src["uci"] / "diabetic_data.csv", mapping)
    write_csv(out / "uci_eligible_index.csv", uci[["patient_key", "encounter_key", "label", "unknown_disposition"]])
    rows = []
    for dataset, phase0 in (("sepsis2019", "sepsis2019_A"), ("icu2012", "icu2012_A")):
        with np.load(run.folder(0) / phase0 / "observed.npz") as raw:
            patient_keys, y = raw["keys"], raw["y"]
            if dataset == "sepsis2019":
                offsets = raw["offsets"]
                for key_value, (start, stop) in zip(patient_keys, zip(offsets[:-1], offsets[1:])):
                    label = y[start:stop]
                    event = np.flatnonzero(label)
                    first = int(event[0]) if event.size else -1
                    onset = first + 6 if first > 0 else -1
                    observable = 0 <= onset < len(label)
                    rows.append((dataset, key_value, int(bool(event.size)), len(label),
                                 int(label.sum()), first, onset if observable else -1,
                                 "left_censored" if first == 0 else "no_event" if first < 0 else
                                 "reconstructed" if observable else "beyond_record"))
            else:
                rows.extend((dataset, k, int(value), 1, int(value), -1, -1, "not_applicable")
                            for k, value in zip(patient_keys, y))
    cohort = pd.DataFrame(rows, columns=["dataset", "patient_key", "label", "prediction_rows",
                                         "positive_rows", "first_positive_hour_index",
                                         "in_record_proxy_onset_index", "onset_status"])
    write_csv(out / "temporal_cohort_index.csv", cohort)
    summary = []
    for dataset, part in cohort.groupby("dataset", sort=True):
        summary.append({"dataset": dataset, "starting_records": len(part), "eligible_records": len(part),
                        "positives": int(part.label.sum()), "prediction_rows": int(part.prediction_rows.sum()),
                        "positive_rows": int(part.positive_rows.sum())})
    summary.append({"dataset": "uci", "starting_records": uci_summary["source_encounters"],
                    "eligible_records": len(uci), "positives": int(uci.label.sum()),
                    "prediction_rows": len(uci), "positive_rows": int(uci.label.sum())})
    write_csv(out / "cohort_flow.csv", pd.DataFrame(summary))
    onset = cohort[cohort.dataset.eq("sepsis2019")].onset_status.value_counts().to_dict()
    with atomic_file(out / "labels_spec.md") as stream:
        stream.write(
            "# Outcome and eligibility specifications\n\n"
            "- PhysioNet 2019 predicts the unmodified SepsisLabel at the current hourly row. "
            "The full source trajectory is retained for challenge utility. For an additional pre-onset "
            "analysis, cut septic records at the in-record reconstructed onset (first positive index + 6), "
            "and report first-row positives and onset beyond the record as separate groups.\n"
            "- PhysioNet 2012 predicts in-hospital death per stay from elapsed time strictly before "
            "the 24-hour cutoff. Fixed sensitivity cutoffs are 6, 12 and 48 hours. Only the outcome "
            "column enters supervised labels. The source included stays of at least 48 hours.\n"
            "- UCI predicts the source <30 readmission class at discharge. Known precluding dispositions "
            "are excluded using their mapped definitions. Unknown dispositions remain in the primary "
            "cohort and are flagged for sensitivity analysis. Patient and encounter identifiers are join keys.\n"
            "- MIMIC-IV demo is reserved for descriptive and availability and typed graph checks.\n"
        )
    return {"cohorts": summary, "sepsis_onset_status": onset, "uci": uci_summary}


def phase_one(run):
    return run.step("clinical_labels", lambda out: label_step(run, out),
                    run.state["phase_results"]["0"], "label-v1")


def grouped_partitions(keys, labels, seed, development_fraction):
    from sklearn.model_selection import train_test_split

    keys = np.asarray(keys, dtype=str)
    labels = np.asarray(labels, dtype=np.int8)
    require(len(np.unique(keys)) == len(keys), "Grouping keys must be unique before splitting.")
    train, other, _, other_y = train_test_split(
        keys, labels, stratify=labels, train_size=development_fraction, random_state=seed,
    )
    if development_fraction == .8:
        result = {"train": train, "validation": other}
    else:
        val, test = train_test_split(other, stratify=other_y, train_size=.5, random_state=seed)
        result = {"train": train, "validation": val, "internal_test": test}
    combined = np.concatenate(list(result.values()))
    require(len(combined) == len(keys) and set(combined) == set(keys), "Patient split lost or repeated keys.")
    return {str(k): partition for partition, group in result.items() for k in group}


def split_step(run, out):
    temporal = pd.read_csv(run.folder(1) / "clinical_labels" / "temporal_cohort_index.csv")
    uci = pd.read_csv(run.folder(1) / "clinical_labels" / "uci_eligible_index.csv")
    seed = run.args.split_seed
    assignments = []
    metrics = []
    uci_patient = uci.groupby("patient_key", sort=True).label.max().rename("label").reset_index()
    groups = [*temporal.groupby("dataset", sort=True), ("uci", uci_patient)]
    for dataset, group in groups:
        group = group.sort_values("patient_key").copy()
        group["partition"] = group.patient_key.map(grouped_partitions(
            group.patient_key, group.label, seed, .8 if dataset == "icu2012" else .7,
        ))
        source = "A" if dataset != "uci" else "all"
        for partition, rows in group.groupby("partition", sort=True):
            require(rows.label.nunique() == 2, "A split lacks a clinical class.")
            metrics.append({"dataset": dataset, "source": source, "partition": partition,
                            "patients": len(rows), "positive_patients": int(rows.label.sum())
                            if partition != "internal_test" else None})
            assignments.extend((dataset, source, partition, k) for k in rows.patient_key)
    for dataset, site, partition in (("sepsis2019", "B", "external_locked"),
                                     ("icu2012", "B", "held_out_B"), ("icu2012", "C", "held_out_C")):
        table = pd.read_csv(run.folder(0) / f"{dataset}_{site}" / "file_signatures.csv", dtype=str)
        ids = table[table.source.eq(site)].record_key
        metrics.append({"dataset": dataset, "source": site, "partition": partition,
                        "patients": len(ids), "positive_patients": None})
        assignments.extend((dataset, site, partition, k) for k in ids)
    split = pd.DataFrame(assignments, columns=["dataset", "source", "partition", "patient_key"])
    require(not split.duplicated(["dataset", "patient_key"]).any(), "Patient overlap across partitions.")
    path = out / "split_manifest.csv"
    write_csv(path, split.sort_values(["dataset", "source", "partition", "patient_key"]))
    write_csv(out / "split_counts.csv", pd.DataFrame(metrics))
    write_json(out / "time_grid.json", {
        "sepsis2019": {"interval_minutes": 60, "clock": "original hourly row order"},
        "icu2012": {"primary_interval_minutes": 60, "sensitivity_interval_minutes": 120,
                    "interval_boundary": "[bin_start, bin_end)", "cutoffs_hours": [6, 12, 24, 48],
                    "observations": "Latest source reading per variable and bin, deterministic file order on ties"},
        "uci": {"clock": "Discharge-level encounter; no intra-encounter timeline"},
        "mimic": {"clock": "Actual documented timestamps and data availability"},
    })
    return {"split_sha256": file_hash(path), "split_seed": seed, "patient_overlap": 0,
            "partitions": metrics}


def phase_two(run):
    return run.step("splits", lambda out: split_step(run, out),
                    run.state["phase_results"]["1"], run.args.split_seed, "split-v1")


def feature_types(dataset, features):
    static, vital = ((SEP_STATIC, SEP_VITAL) if dataset == "sepsis2019" else (ICU_STATIC, ICU_VITAL))
    return np.asarray([2 if f in static or f == "ICULOS" else 0 if f in vital else 1 for f in features])


def fit_preprocessor(X, features, train_keys):
    means, medians, deviations, counts = [], [], [], []
    for j in range(X.shape[-1]):
        feature = X[..., j]
        observed = feature[np.isfinite(feature)]
        counts.append(len(observed))
        means.append(float(observed.mean(dtype=np.float64)) if len(observed) else 0.)
        medians.append(float(np.median(observed)) if len(observed) else 0.)
        sd = float(observed.std(dtype=np.float64)) if len(observed) else 0.
        deviations.append(sd if sd > 1e-7 else 1.)
    require(len(set(train_keys)) == len(train_keys), "Fit membership contains duplicate keys.")
    return {"features": list(features), "mean": means, "median": medians, "sd": deviations,
            "count": counts, "train_keys_sha256": sha_bytes(json_bytes(sorted(train_keys))),
            "fit_record_count": len(train_keys)}


def transform_history(X, minutes, cutoffs, stats, types, method="locf", delta_cap_hours=72):
    observed = np.isfinite(X)
    require(np.all(minutes[observed] <= np.broadcast_to(cutoffs[:, None], shape=X.shape)[observed]),
            "A predictor observation was recorded after the stated cutoff.")
    means = np.asarray(stats["mean"], dtype=np.float32)
    medians = np.asarray(stats["median"], dtype=np.float32)
    scale = np.asarray(stats["sd"], dtype=np.float32)
    active = np.asarray(stats["count"]) > 0
    index = np.where(observed, np.arange(len(X))[:, None], -1)
    previous = np.maximum.accumulate(index, axis=0)
    previous_minute = np.take_along_axis(minutes, previous.clip(0), axis=0)
    age_hours = np.where(previous >= 0, (cutoffs[:, None] - previous_minute) / 60, delta_cap_hours)
    age_hours = np.where(observed, 0., age_hours)
    age_log = np.log1p(np.clip(age_hours, 0., delta_cap_hours)).astype(np.float32)
    age_log[~active[None, :].repeat(len(X), axis=0)] = 0
    eligible = observed & active
    carried = np.zeros(X.shape, dtype=bool)
    if method == "locf":
        last = np.take_along_axis(X, previous.clip(0), axis=0)
        expiration = np.where(types == 2, np.inf, np.where(types == 0, 12., 24.))
        carried = (~observed) & (previous >= 0) & (age_hours <= expiration) & active
        values = np.where(eligible | carried, last, means)
    elif method == "median":
        values = np.where(eligible, X, medians)
    elif method in {"none", "missingness"}:
        values = np.where(eligible, X, means) if method == "none" else np.broadcast_to(means, X.shape)
    else:
        raise ValueError(f"Unrecognized imputation mode {method}.")
    Z = np.where(active, (values - means) / scale, 0).astype(np.float32)
    require(np.isfinite(Z).all() and np.isfinite(age_log).all(), "Nonfinite engineered feature.")
    return Z, observed, age_log, carried


def make_temporal_features(run, dataset, out):
    name = f"{dataset}_A"
    split_path = run.folder(2) / "splits" / "split_manifest.csv"
    partitions = pd.read_csv(split_path)
    lookup = partitions[partitions.dataset.eq(dataset)].set_index("patient_key").partition
    with np.load(run.folder(0) / name / "observed.npz") as packed:
        raw = {n: packed[n] for n in packed.files}
    keys, X, features = raw["keys"], raw["x"], raw["features"]
    part = lookup.reindex(keys).to_numpy()
    require(not pd.isna(part).any(), f"{dataset} has no partition for one or more records.")
    types = feature_types(dataset, features)
    if dataset == "sepsis2019":
        lengths = np.diff(raw["offsets"])
        train = np.repeat(part == "train", lengths)
        train_X = X[train]
    else:
        train_X = X[part == "train", :24].reshape(-1, len(features))
    stats = fit_preprocessor(train_X, features, keys[part == "train"].tolist())
    stats["types"] = types.tolist()
    stats["split_sha256"] = file_hash(split_path)
    write_json(out / "train_preprocessor.json", stats)
    rows = []
    for label in sorted(set(part)):
        has_outcomes = label in {"train", "validation"}
        use = np.flatnonzero(part == label)
        lengths = np.diff(raw["offsets"])[use] if dataset == "sepsis2019" else np.full(len(use), 24)
        cumulative = np.concatenate([[0], np.cumsum(lengths)])
        shape = (int(cumulative[-1]), len(features))
        Z, age = np.empty(shape, np.float32), np.empty(shape, np.float32)
        mask = np.empty(shape, np.uint8)
        y = np.full(shape[0], -1, np.int8)
        measured, carried = np.zeros(len(features), np.int64), np.zeros(len(features), np.int64)
        for j, i in enumerate(use):
            a, b = cumulative[j:j + 2]
            if dataset == "sepsis2019":
                start, stop = raw["offsets"][i:i + 2]
                values = X[start:stop]
                cutoffs = np.arange(len(values), dtype=np.int32) * 60
                minutes = np.broadcast_to(cutoffs[:, None], values.shape)
                if has_outcomes:
                    y[a:b] = raw["y"][start:stop]
            else:
                values = X[i, :24]
                minutes = raw["minute"][i, :24]
                cutoffs = np.arange(1, 25, dtype=np.int32) * 60
                if has_outcomes:
                    y[b - 1] = raw["y"][i]
            Z[a:b], obs, age[a:b], locf = transform_history(values, minutes, cutoffs, stats, types)
            mask[a:b] = obs
            measured += obs.sum(axis=0)
            carried += locf.sum(axis=0)
        if has_outcomes:
            require(set(y[y >= 0]) == {0, 1}, f"{dataset}/{label} is missing a supervised class.")
        save_arrays(out / f"{label}.npz", x=Z, mask=mask, age=age,
                    keys=keys[use], offsets=cumulative, y=y)
        rows.extend({"partition": label, "feature": f, "rows": shape[0],
                     "observations": measured[j], "locf_values": carried[j],
                     "training_observations": stats["count"][j]}
                    for j, f in enumerate(features))
    write_csv(out / "feature_coverage.csv", pd.DataFrame(rows))
    sample_stats = {"mean": [1., 2.], "median": [1., 2.], "sd": [1., 1.], "count": [4, 4]}
    V = np.array([[np.nan, 5.], [7., np.nan], [500., 500.]], dtype=np.float32)
    times = np.broadcast_to(np.arange(3)[:, None] * 60, V.shape)
    for method in ("locf", "median", "none", "missingness"):
        complete = transform_history(V, times, times[:, 0], sample_stats, np.array([0, 1]), method)
        prefix = transform_history(V[:2], times[:2], times[:2, 0], sample_stats, np.array([0, 1]), method)
        require(all(np.array_equal(b[:2], a) for a, b in zip(prefix, complete)),
                f"Future-append invariance failed for {method}.")
    return {"dataset": dataset, "features": len(features), "fitted_records": int((part == "train").sum()),
            "train_key_digest": stats["train_keys_sha256"], "prefix_software_checks": "PASS",
            "partitions": {k: int((part == k).sum()) for k in sorted(set(part))}}


def uci_features(run, out):
    import joblib
    from scipy.sparse import save_npz
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    source = source_paths(run.root)["uci"]
    mapping = read_json(run.folder(0) / "uci" / "mapping.json")
    uci, _ = uci_cohort(source / "diabetic_data.csv", mapping)
    split = pd.read_csv(run.folder(2) / "splits" / "split_manifest.csv")
    split = split[split.dataset.eq("uci")].set_index("patient_key").partition
    part = uci.patient_key.map(split)
    require(part.notna().all(), "An eligible UCI encounter has no patient partition.")
    exclude = {"encounter_id", "patient_nbr", "encounter_key", "patient_key", "label", "readmitted",
               "unknown_disposition", "discharge_disposition_id", "weight"}
    fields = sorted(set(uci) - exclude)
    table = uci[fields].replace({"?": "__UNKNOWN__", "": "__UNKNOWN__"}).copy()
    for column in ("A1Cresult", "max_glu_serum"):
        table[column] = table[column].replace("None", "__NOT_MEASURED__")
    numeric = [name for name in fields if name.startswith(("num_", "number_")) or name == "time_in_hospital"]
    for field in numeric:
        table[field] = pd.to_numeric(table[field], errors="coerce")
    categorical = sorted(set(fields) - set(numeric))
    preprocessor = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
    ], sparse_threshold=1.)
    is_train = part.eq("train")
    preprocessor.fit(table.loc[is_train])
    with atomic_file(out / "train_preprocessor.joblib", binary=True) as stream:
        joblib.dump(preprocessor, stream)
    counts = []
    for partition in ("train", "validation", "internal_test"):
        include = part.eq(partition)
        matrix = preprocessor.transform(table.loc[include]).astype(np.float32)
        with atomic_file(out / f"{partition}_x.npz", binary=True) as stream:
            save_npz(stream, matrix)
        Y = uci.loc[include, "label"].to_numpy() if partition != "internal_test" else np.full(int(include.sum()), -1)
        save_arrays(out / f"{partition}_index.npz", y=Y,
                    keys=uci.loc[include, "patient_key"].to_numpy(dtype=str),
                    encounter=uci.loc[include, "encounter_key"].to_numpy(dtype=str))
        counts.append({"partition": partition, "encounters": matrix.shape[0], "features": matrix.shape[1]})
    return {"partitions": counts, "train_fit_patients": int(uci.loc[is_train, "patient_key"].nunique()),
            "feature_count": len(preprocessor.get_feature_names_out())}


def phase_three(run):
    previous = run.state["phase_results"]["2"]
    results = {dataset: run.step(dataset, lambda out: make_temporal_features(run, dataset, out), previous,
                                 "preprocessing-v1")
               for dataset in ("sepsis2019", "icu2012")}
    results["uci"] = run.step("uci", lambda out: uci_features(run, out), previous, "uci-preprocessing-v1")
    return results


PHASES.update({1: phase_one, 2: phase_two, 3: phase_three})


try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    from types import SimpleNamespace

    torch = None
    nn = SimpleNamespace(Module=object)
    F = None


class ClinicalNodeEncoder(nn.Module):
    """An observed event contributes only when its source measurement exists."""

    def __init__(self, types, hidden, use_types=True, use_mask=True, use_age=True):
        super().__init__()
        self.register_buffer("types", torch.as_tensor(types, dtype=torch.long))
        n = len(types)
        self.window = nn.Linear(n * 3, hidden)
        self.identity = nn.Embedding(n, hidden)
        self.relation = nn.Embedding(3, hidden)
        self.type_projection = nn.Embedding(3, hidden)
        self.measurement = nn.Linear(1, hidden)
        self.observation_score = nn.Linear(hidden, 1)
        self.normalization = nn.LayerNorm(hidden)
        self.use_types = use_types
        self.use_mask = use_mask
        self.use_age = use_age

    def forward(self, values, observed, age, valid):
        mask_input = observed if self.use_mask else torch.zeros_like(observed)
        age_input = age if self.use_age else torch.zeros_like(age)
        window = self.window(torch.cat((values, mask_input, age_input), dim=-1))
        observed_edges = observed.bool() & valid.unsqueeze(-1) if self.use_mask else torch.zeros_like(observed, dtype=torch.bool)
        coords = observed_edges.nonzero(as_tuple=False)
        pooled = torch.zeros_like(window).flatten(0, 1)
        if coords.numel():
            batch, index, attribute = coords.unbind(dim=1)
            x = values[batch, index, attribute].unsqueeze(-1)
            token = self.identity(attribute) + self.measurement(x)
            if self.use_types:
                kind = self.types[attribute]
                token = token + self.relation(kind) + x * self.type_projection(kind)
            relation_weight = torch.sigmoid(self.observation_score(torch.tanh(token)))
            window_index = batch * values.shape[1] + index
            pooled = pooled.index_add(0, window_index, (relation_weight * token).to(pooled.dtype))
            counts = torch.bincount(window_index, minlength=pooled.shape[0]).clamp_min(1)
            pooled = pooled / counts.unsqueeze(-1)
        embedding = self.normalization(window + pooled.reshape_as(window))
        embedding = embedding * valid.unsqueeze(-1)
        summary = torch.stack((mask_input.mean(-1), age_input.mean(-1) / math.log(73)), dim=-1)
        return embedding, summary, coords


def temporal_batch(data, indices, device="cpu"):
    lengths = np.diff(data["offsets"])[indices]
    width = int(lengths.max())
    f = data["x"].shape[-1]
    values = [np.zeros((len(indices), width, f), np.float32) for _ in range(3)]
    target = np.full((len(indices), width), -1, np.int8)
    valid = np.arange(width)[None, :] < lengths[:, None]
    for j, i in enumerate(indices):
        a, b = data["offsets"][i:i + 2]
        for array, name in zip(values, ("x", "mask", "age")):
            array[j, :b - a] = data[name][a:b]
        target[j, :b - a] = data["y"][a:b]
    return (*[torch.as_tensor(a, device=device) for a in values],
            torch.as_tensor(valid, device=device), torch.as_tensor(target, device=device))


def load_npz(path):
    with np.load(path, allow_pickle=False) as loaded:
        return {name: loaded[name] for name in loaded.files}


def encoder_diagnostics(run, dataset, out):
    here = run.folder(3) / dataset
    data = load_npz(here / "validation.npz")
    meta = read_json(here / "train_preprocessor.json")
    rows = []
    all_checks = {}
    for mode in ("typed", "shared", "numeric_only"):
        torch.manual_seed(run.args.split_seed)
        encoder = ClinicalNodeEncoder(meta["types"], 32, use_types=mode != "shared",
                                      use_mask=mode != "numeric_only", use_age=mode != "numeric_only").eval()
        count, edge_count = 0, 0
        sum_x, sum_x2 = np.zeros(32), np.zeros(32)
        projections = []
        order = np.argsort(np.diff(data["offsets"]), kind="stable")
        with torch.inference_mode():
            for step in range(0, len(order), 64):
                x, mask, age, valid, _ = temporal_batch(data, order[step:step + 64])
                encoded, summary, coords = encoder(x, mask, age, valid)
                expected = int((mask.bool() & valid.unsqueeze(-1)).sum()) if mode != "numeric_only" else 0
                require(len(coords) == expected, "Observed-node and forward-edge counts differ.")
                if mode == "numeric_only":
                    alt, alt_summary, _ = encoder(x, 1 - mask, 10 + age, valid)
                    require(torch.equal(encoded, alt) and torch.equal(summary, alt_summary),
                            "Removed observation channels still influence a node representation.")
                real = encoded[valid].double().numpy()
                require(np.isfinite(real).all(), "Nonfinite clinical node embedding.")
                count += len(real)
                edge_count += len(coords)
                sum_x += real.sum(axis=0)
                sum_x2 += np.square(real).sum(axis=0)
                projections.append(real[::max(len(real) // 24, 1)])
        variance = np.maximum(sum_x2 / count - (sum_x / count) ** 2, 0)
        require(variance.mean() > 1e-6, "Window embedding was constant across validation windows.")
        example = np.concatenate(projections)
        _, singular, vectors = np.linalg.svd(example - example.mean(0), full_matrices=False)
        projection = (example - example.mean(0)) @ vectors[:2].T
        save_arrays(out / f"{mode}_embedding_pca.npz", points=projection, singular_values=singular)
        rows.append({"mode": mode, "initialized_weights": True, "windows": count,
                     "observed_edges": edge_count, "dimensions": len(variance),
                     "mean_dimension_variance": float(variance.mean())})
        all_checks[mode] = "PASS"
    write_csv(out / "encoder_diagnostics.csv", pd.DataFrame(rows))
    write_json(out / "node_schema.json", {
        "node_types": ["window", "observed_vital", "observed_lab", "observed_static_context"],
        "relation": "genuinely observed variable at time t to window t",
        "feature_names": meta["features"], "feature_type_ids": meta["types"],
        "window_missing_channels": ["observation_indicator", "log1p_observation_age_hours"],
        "weights": "Initialized deterministic weights. This diagnostic does not measure trained representations.",
    })
    return {"dataset": dataset, "validation_record_count": len(data["keys"]), "checks": all_checks,
            "representation_results": rows}


def mimic_entity_graph(run, out):
    root = source_paths(run.root)["mimic"]
    admissions = pd.read_csv(root / "hosp/admissions.csv.gz",
                             usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    dictionary = pd.read_csv(root / "hosp/d_labitems.csv.gz", usecols=["itemid", "label"])
    chart_dict = pd.read_csv(root / "icu/d_items.csv.gz", usecols=["itemid", "label"])
    available_items = {"labevents": set(dictionary.itemid), "chartevents": set(chart_dict.itemid)}
    entity_rows = []
    relations = (
        ("hosp", "labevents", "lab", "charttime"),
        ("icu", "chartevents", "charted_measurement", "charttime"),
        ("hosp", "emar", "medication_administration", "charttime"),
        ("icu", "procedureevents", "procedure_start", "starttime"),
    )
    for area, table, relation, event_field in relations:
        flags = Counter()
        for chunk in pd.read_csv(root / area / f"{table}.csv.gz", chunksize=50000, low_memory=False):
            event_time = pd.to_datetime(chunk[event_field], errors="coerce")
            store_time = pd.to_datetime(chunk["storetime"], errors="coerce")
            stamp = event_time.where(event_time >= store_time, store_time)
            known_time = event_time.notna() & store_time.notna()
            chunk["available_at"] = stamp.where(known_time)
            if table in available_items:
                item = chunk.itemid.isin(available_items[table])
                flags["unknown_item"] += int((~item).sum())
            else:
                item = pd.Series(True, index=chunk.index)
            chunk["item_known"] = item
            joined = chunk.merge(admissions, on=["subject_id", "hadm_id"], how="left", validate="many_to_one")
            start = pd.to_datetime(joined["admittime"], errors="coerce")
            end = pd.to_datetime(joined["dischtime"], errors="coerce")
            available = joined.available_at
            into = available.ge(start) & available.le(end) & joined.item_known
            cutoff = start + pd.to_timedelta(
                np.ceil((available - start).dt.total_seconds() / 3600), unit="h",
            )
            final_cutoff = cutoff.where(cutoff <= end, end)
            require((available[into] <= final_cutoff[into]).all(), "MIMIC future edge was accepted.")
            flags["rows"] += len(joined)
            flags["missing_availability_time"] += int(available.isna().sum())
            flags["unmatched_admission"] += int(start.isna().sum())
            flags["eligible_edges"] += int(into.sum())
        entity_rows.append({"relation": relation, "table": table, **flags})
    write_csv(out / "entity_graph_contract.csv", pd.DataFrame(entity_rows).fillna(0))
    return {"future_edge_violations": 0, "cross_patient_edges": 0, "relations": entity_rows,
            "discharge_coded_diagnoses_eligible": False}


def phase_four(run):
    torch.set_num_threads(run.args.threads)
    digest = run.state["phase_results"]["3"]
    audit = {dataset: run.step(dataset, lambda out: encoder_diagnostics(run, dataset, out),
                               digest, "typed-observation-v1")
             for dataset in ("sepsis2019", "icu2012")}
    audit["mimic"] = run.step("mimic", lambda out: mimic_entity_graph(run, out),
                             run.state["phase_results"]["0"], "mimic-availability-v1")
    return audit


PHASES[4] = phase_four


def gather_history(values, source):
    batch = torch.arange(len(values), device=values.device)[:, None, None]
    return values[batch, source.clamp_min(0)]


class TemporalRelations(nn.Module):
    """Sparse source selection followed by relation-specific multi-head attention."""

    def __init__(self, width, heads, short=5, lookback=48, min_lag=6, topk=3):
        super().__init__()
        require(width % heads == 0 and 1 <= short < min_lag <= lookback and topk >= 1,
                "Invalid temporal attention dimensions or lag budgets.")
        self.heads, self.short, self.lookback = heads, short, lookback
        self.min_lag, self.topk = min_lag, topk
        self.q = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.k = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.v = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.time = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, heads))
        self.relation = nn.Embedding(4, heads)

    def forward(self, state, valid, mode, use_time=True, remove=(), interval_hours=1):
        length = state.shape[1]
        B, T, D = state.shape
        index = torch.arange(length, device=state.device)[None, :, None]
        outputs, sources = [], []
        for i, (minimum, maximum) in enumerate(((1, self.short), (self.min_lag, self.lookback))):
            lags = torch.arange(minimum, maximum + 1, device=state.device)
            source = (index - lags).expand(B, -1, -1)
            eligible = (source >= 0) & valid.unsqueeze(-1) & gather_history(valid, source)
            if i == 0:
                rel = torch.where(lags == 1, 0, 1)
            else:
                rel = torch.full_like(lags, 2 if mode == "static" else 3)
            for relation in remove:
                eligible = eligible & (rel != relation)
            q = self.q[i](state).reshape(B, T, self.heads, D // self.heads)
            k = self.k[i](state).reshape_as(q)
            v = self.v[i](state).reshape_as(q)
            gap = self.time(torch.log1p(lags.float() * interval_hours).unsqueeze(-1)) if use_time else 0.
            bias = self.relation(rel) + gap
            if i == 1:
                if mode == "static":
                    ranking = -lags.expand_as(source).float()
                elif mode == "random":
                    hashed = ((index * 64997 + lags * 31337) ^ (index * lags * 13907)) % 104729
                    ranking = hashed.expand_as(source).float()
                elif mode == "cosine":
                    past = gather_history(k.flatten(2), source)
                    ranking = F.cosine_similarity(q.flatten(2).unsqueeze(2), past, dim=-1)
                else:
                    past = gather_history(k.flatten(2), source)
                    ranking = (q.flatten(2).unsqueeze(2) * past).sum(-1) / math.sqrt(D)
                    ranking = ranking + bias.mean(dim=-1)
                selected = torch.argsort(ranking.masked_fill(~eligible, -torch.inf), stable=True,
                                         descending=True, dim=-1)[..., :self.topk]
                source = source.gather(-1, selected)
                eligible = eligible.gather(-1, selected)
                bias = bias[selected]
            selected_keys = gather_history(k, source)
            score = (q.unsqueeze(2) * selected_keys).sum(-1) / math.sqrt(D // self.heads) + bias
            weights = torch.softmax(score.float().masked_fill(~eligible.unsqueeze(-1), -1e9), dim=2)
            weights = (weights * eligible.unsqueeze(-1)).to(v.dtype)
            selected_values = gather_history(v, source)
            fused = (weights.unsqueeze(-1) * selected_values).sum(dim=2).reshape(B, T, D)
            outputs.append(self.norm[i](state + fused) * valid.unsqueeze(-1))
            sources.append(source.masked_fill(~eligible, -1))
        return outputs[0], outputs[1], sources


NEURAL = {
    "adaptive": {}, "static": {"mode": "static"}, "random": {"mode": "random"},
    "cosine": {"mode": "cosine"}, "flat": {"mode": "flat"}, "gru": {"mode": "gru"},
    "tcn": {"mode": "tcn"}, "transformer": {"mode": "transformer"},
    "fixed_lambda": {"fusion": "fixed"}, "short_only": {"fusion": "short"},
    "long_only": {"fusion": "long"}, "featurewise_lambda": {"fusion": "featurewise"},
    "no_mask": {"use_mask": False}, "no_age": {"use_age": False},
    "no_types": {"use_types": False}, "no_chronological": {"remove": (0,)},
    "no_observation": {"use_observation": False}, "aux": {"forecast": True},
    "forecast_gate": {"forecast": True, "gate": True},
    "forecast_gate_joint": {"forecast": True, "gate": True, "detach": False},
    "gru_forecast": {"mode": "gru", "forecast": True},
    "mlp_forecast": {"mode": "flat", "forecast": True},
    "weighted": {"loss": "weighted"}, "focal": {"loss": "focal"},
}


class ClinicalModel(nn.Module):
    def __init__(self, types, width, heads, variant, targets, horizons, dropout=.1, topk=3):
        super().__init__()
        setting = NEURAL[variant]
        self.variant = variant
        self.setting = setting
        self.mode, self.fusion = setting.get("mode", "adaptive"), setting.get("fusion", "learned")
        self.observations = ClinicalNodeEncoder(types, width, setting.get("use_types", True),
                                                setting.get("use_mask", True), setting.get("use_age", True))
        self.history = nn.GRU(width, width, batch_first=True)
        self.graph = TemporalRelations(width, heads, topk=topk)
        self.tcn = nn.Conv1d(width, width, kernel_size=5)
        self.transformer = (nn.TransformerEncoderLayer(width, heads, width * 2, dropout, batch_first=True)
                            if self.mode == "transformer" else None)
        self.fuse = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(),
                                  nn.Linear(width, width if self.fusion == "featurewise" else 1))
        self.targets, self.horizons = targets, horizons
        self.forecast = nn.Linear(width, targets * len(horizons)) if setting.get("forecast") else None
        if setting.get("gate"):
            self.projection = nn.Linear(targets * len(horizons), width)
            self.gate = nn.Sequential(nn.Linear(2 * width + 2, width), nn.Sigmoid())
            self.gate_norm = nn.LayerNorm(width)
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width // 2),
                                        nn.GELU(), nn.Dropout(dropout), nn.Linear(width // 2, 1))

    def forward(self, x, mask, age, valid):
        window, summary, events = self.observations(x, mask, age, valid)
        if not self.setting.get("use_observation", True):
            raw = torch.cat((x, mask, age), dim=-1)
            window = self.observations.normalization(self.observations.window(raw)) * valid.unsqueeze(-1)
            events = events[:0]
        graph_edges, lam, g = [], None, None
        if self.mode == "flat":
            h = window
        elif self.mode == "tcn":
            h = self.tcn(F.pad(window.transpose(1, 2), (4, 0))).transpose(1, 2)
        elif self.mode == "transformer":
            length = x.shape[1]
            causal = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
            h = self.transformer(window, src_mask=causal, src_key_padding_mask=~valid)
        else:
            h, _ = self.history(window)
            if self.mode != "gru":
                short, long, graph_edges = self.graph(h, valid, self.mode, self.setting.get("use_age", True),
                                                      self.setting.get("remove", ()))
                if self.fusion in {"fixed", "short", "long"}:
                    lam = torch.full_like(short[..., :1], {"fixed": .5, "short": 1., "long": 0.}[self.fusion])
                else:
                    lam = self.fuse(torch.cat((short, long, summary), dim=-1)).sigmoid()
                h = lam * short + (1. - lam) * long
        forecast = None
        if self.forecast is not None:
            forecast = self.forecast(h).reshape(*h.shape[:2], len(self.horizons), self.targets)
        if self.setting.get("gate"):
            source = forecast.detach() if self.setting.get("detach", True) else forecast
            physiology = self.projection(source.flatten(-2))
            g = self.gate(torch.cat((h, physiology, summary), dim=-1))
            h = self.gate_norm(h + g * physiology)
        return {"logits": self.classifier(h).squeeze(-1), "forecast": forecast, "fusion": lam, "gate": g,
                "graph_edges": graph_edges, "observed_edges": events}


def masked_forecast_loss(prediction, target, observed):
    if prediction is None:
        raise ValueError("The selected model has no forecast head.")
    require(prediction.shape == target.shape == observed.shape, "Forecast shape mismatch.")
    errors = F.smooth_l1_loss(prediction.float(), target.float(), reduction="none")
    return torch.where(observed, errors, 0.).sum() / observed.sum().clamp_min(1)


def clinical_loss(logits, y, valid, mode="bce", positive_weight=1.):
    keep = (y >= 0) & valid
    labels = y[keep].float()
    scores = logits[keep].float()
    if not len(labels):
        return logits.sum() * 0
    weight = logits.new_tensor(positive_weight, dtype=torch.float32) if mode == "weighted" else None
    losses = F.binary_cross_entropy_with_logits(scores, labels, pos_weight=weight, reduction="none")
    if mode == "focal":
        p = scores.sigmoid()
        losses = losses * torch.where(labels > 0, 1 - p, p).square()
    return losses.mean()


def module_checks(run, number, out):
    torch.set_num_threads(run.args.threads)
    results = []
    exercise = {
        5: ("static", "random", "adaptive", "cosine"),
        6: ("adaptive", "fixed_lambda", "featurewise_lambda", "short_only", "long_only", "no_age", "no_mask"),
        7: ("flat", "gru", "tcn", "transformer", "adaptive", "weighted", "focal"),
        8: ("aux", "mlp_forecast", "gru_forecast"),
        9: ("forecast_gate", "forecast_gate_joint"),
    }
    torch.manual_seed(run.args.split_seed)
    x, age = torch.randn(2, 21, 6), torch.rand(2, 21, 6)
    mask = (torch.rand_like(x) > .4).float()
    valid = torch.arange(21)[None] < torch.tensor([[21], [18]])
    for variant in exercise[number]:
        model = ClinicalModel([0, 0, 0, 1, 1, 2], 16, 4, variant, 2, (1, 3), dropout=0.).eval()
        with torch.no_grad():
            long = model(x, mask, age, valid)
            prefix = model(x[:, :15], mask[:, :15], age[:, :15], valid[:, :15])
            single = model(x[:1], mask[:1], age[:1], valid[:1])
            require(torch.allclose(long["logits"][:, :15], prefix["logits"], atol=1e-5, rtol=1e-5),
                    f"{variant} violates prefix invariance.")
            require(torch.allclose(long["logits"][:1], single["logits"], atol=1e-5, rtol=1e-5),
                    f"{variant} mixes patients.")
            for edges in long["graph_edges"]:
                destination = torch.arange(x.shape[1])[None, :, None]
                require(((edges == -1) | (edges < destination)).all(), "A graph edge uses future information.")
            if variant in {"no_mask", "no_age"}:
                alt = model(x, 1 - mask if variant == "no_mask" else mask,
                            age + 30 if variant == "no_age" else age, valid)
                require(torch.equal(alt["logits"], long["logits"]), "An ablated variable still affects logits.")
        y = torch.randint(0, 2, valid.shape)
        pred = model(x, mask, age, valid)
        loss = clinical_loss(pred["logits"], y, valid, model.setting.get("loss", "bce"), 3.)
        if number == 9:
            gradient = torch.autograd.grad(loss, model.forecast.weight, allow_unused=True, retain_graph=True)[0]
            require((gradient is None) == (variant == "forecast_gate"), "Forecast detachment contract failed.")
        if pred["forecast"] is not None:
            forecast = pred["forecast"]
            future = torch.randn_like(forecast)
            observed = torch.rand_like(forecast) > .5
            supervised = masked_forecast_loss(forecast, future, observed)
            intervened = masked_forecast_loss(forecast, torch.where(observed, future, future + 99999), observed)
            require(torch.equal(supervised, intervened), "Unobserved future targets influenced loss.")
            loss = loss + .1 * supervised
        loss.backward()
        require(torch.isfinite(loss) and
                all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),
                "Nonfinite model gradient or objective.")
        if variant == "adaptive":
            require(model.graph.q[1].weight.grad is not None and model.graph.q[1].weight.grad.abs().sum() > 0,
                    "Adaptive scorer has no gradient through selected edges.")
        results.append({"variant": variant, "prefix_invariance": True, "patient_isolation": True,
                        "finite_objective_and_gradients": True, "forecast_mask": pred["forecast"] is not None,
                        "parameter_count": sum(p.numel() for p in model.parameters() if p.grad is not None)})
    write_csv(out / "software_checks.csv", pd.DataFrame(results))
    return {"evidence": "synthetic software checks", "variants": len(results), "checks": "PASS"}


def component_phase(run):
    step = run.phase
    return run.step("module_checks", lambda out: module_checks(run, step, out),
                    run.state["phase_results"][str(step - 1)], "module-contract-v1", step)


PHASES.update({i: component_phase for i in range(5, 10)})


def classification_metrics(labels, probabilities, threshold=.5):
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    require(np.isin(labels, (0, 1)).all() and np.isfinite(probabilities).all()
            and ((0 <= probabilities) & (probabilities <= 1)).all(), "Invalid prediction or label.")
    if len(np.unique(labels)) != 2:
        raise ValueError("Both clinical classes are required for discrimination metrics.")
    flagged = probabilities >= threshold
    positive = labels == 1
    tp, fn = int((positive & flagged).sum()), int((positive & ~flagged).sum())
    fp, tn = int((~positive & flagged).sum()), int((~positive & ~flagged).sum())

    def ratio(num, den):
        return num / den if den else None

    return {"observations": len(labels), "positives": tp + fn, "prevalence": (tp + fn) / len(labels),
            "auprc": float(average_precision_score(labels, probabilities)),
            "auroc": float(roc_auc_score(labels, probabilities)),
            "brier": float(np.mean((labels - probabilities) ** 2)),
            "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "precision": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "threshold": threshold, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def prediction_keys(data, dataset):
    offsets = data["offsets"]
    indices = np.flatnonzero(data["y"] >= 0)
    r = np.searchsorted(offsets, indices, side="right") - 1
    cutoffs = indices - offsets[r] + int(dataset == "icu2012")
    return pd.DataFrame({"patient_key": data["keys"][r], "cutoff_hour": cutoffs, "label": data["y"][indices]})


def tabular_temporal(data, mode):
    x = data["x"]
    ind = np.flatnonzero(data["y"] >= 0)
    if mode == "latest":
        return x[ind]
    return np.column_stack((x[ind], data["mask"][ind], data["age"][ind])).astype(np.float32)


def load_uci_partition(run, partition):
    from scipy.sparse import load_npz as load_sparse

    folder = run.folder(3) / "uci"
    data = load_npz(folder / f"{partition}_index.npz")
    keys = pd.DataFrame({"patient_key": data["keys"], "encounter_key": data["encounter"], "label": data["y"]})
    return load_sparse(folder / f"{partition}_x.npz"), keys


def materialize_tabular(run, dataset, variant, partition):
    if dataset == "uci":
        return load_uci_partition(run, partition)
    data = load_npz(run.folder(3) / dataset / f"{partition}.npz")
    mode = "latest" if variant == "last_observation" else "standard"
    return tabular_temporal(data, mode), prediction_keys(data, dataset)


def baseline_development(run, dataset, variant, out):
    import joblib
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    start = time.perf_counter()
    X, train = materialize_tabular(run, dataset, variant, "train")
    Xval, val = materialize_tabular(run, dataset, variant, "validation")
    y = train.label.to_numpy()
    model = None
    with threadpool_limits(limits=run.args.threads):
        if variant == "prevalence":
            probabilities = np.full(len(val), y.mean())
        elif variant in {"last_observation", "logistic"}:
            model = LogisticRegression(max_iter=600, random_state=run.args.split_seed)
            model.fit(X, y)
            probabilities = model.predict_proba(Xval)[:, 1]
        elif variant == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError as exc:
                raise Blocked("The required LightGBM baseline needs the lightgbm dependency.") from exc
            model = LGBMClassifier(n_estimators=160, num_leaves=31, learning_rate=.05,
                                   deterministic=True, force_col_wise=True, verbosity=-1,
                                   n_jobs=run.args.threads, random_state=run.args.split_seed)
            model.fit(X, y)
            probabilities = model.predict_proba(Xval)[:, 1]
        else:
            raise ValueError(f"Unrecognized baseline {variant}.")
    val["probability"] = probabilities
    val["logit"] = logit(np.clip(probabilities, 1e-8, 1 - 1e-8))
    write_csv(out / "validation_predictions.csv", val)
    with atomic_file(out / "model.joblib", binary=True) as stream:
        joblib.dump(model if model is not None else float(y.mean()), stream)
    metrics = classification_metrics(val.label, val.probability)
    result = {"dataset": dataset, "variant": variant, "evidence": "full development baseline",
              "train_rows": len(train), "train_patients": int(train.patient_key.nunique()),
              "validation_patients": int(val.patient_key.nunique()), "seconds": time.perf_counter() - start,
              "metrics": metrics}
    write_json(out / "validation_metrics.json", result)
    return result


def torch_seed(seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_package():
    import random

    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else []}


def restore_rng(package):
    import random

    random.setstate(package["python"])
    np.random.set_state(package["numpy"])
    torch.set_rng_state(package["torch"].cpu())
    if package["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in package["cuda"]])


def save_torch(path, object_):
    with atomic_file(path, binary=True) as stream:
        torch.save(object_, stream)


def existing_training_checkpoint(folder, identity):
    path = folder / "latest.pt"
    digest_path = folder / "latest.json"
    if not path.is_file() and not digest_path.is_file():
        return None
    candidates = [("latest.pt", "latest.json"), ("previous.pt", "previous.json")]
    for binary, index in candidates:
        artifact, digest = folder / binary, folder / index
        if artifact.is_file() and digest.is_file():
            entry = read_json(digest)
            if entry["signature"] == identity and entry["sha256"] == file_hash(artifact):
                return torch.load(artifact, map_location="cpu", weights_only=False)
    raise Blocked("No compatible verified latest or previous training checkpoint.")


def commit_checkpoint(folder, package):
    import shutil

    active, marker = folder / "latest.pt", folder / "latest.json"
    if active.is_file() and marker.is_file():
        entry = read_json(marker)
        if file_hash(active) == entry["sha256"]:
            with active.open("rb") as source, atomic_file(folder / "previous.pt", binary=True) as target:
                shutil.copyfileobj(source, target)
            write_json(folder / "previous.json", entry)
    save_torch(active, package)
    write_json(marker, {"sha256": file_hash(active), "signature": package["signature"],
                       "epoch": package["epoch"], "global_step": package["global_step"]})


def patient_batches(data, selected, size, seed, epoch, shuffle=True):
    lengths = np.diff(data["offsets"])
    arranged = selected[np.argsort(lengths[selected], kind="stable")]
    batches = [arranged[p:p + size] for p in range(0, len(arranged), size)]
    if shuffle:
        rand = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        rand.shuffle(batches)
        for batch in batches:
            batch[:] = rand.permutation(batch)
    return batches


def select_pilot(data, cap, seed):
    if not cap or cap >= len(data["keys"]):
        return np.arange(len(data["keys"]))
    patients = np.flatnonzero(np.add.reduceat((data["y"] == 1).astype(int), data["offsets"][:-1]) > 0)
    other = np.setdiff1d(np.arange(len(data["keys"])), patients)
    rng = np.random.default_rng(seed)
    n = min(max(cap // 4, 1), len(patients))
    return np.sort(np.r_[rng.choice(patients, n, replace=False), rng.choice(other, cap - n, replace=False)])


def forecast_hours(dataset):
    return (1, 3) if dataset == "sepsis2019" else (1, 3, 6, 12, 24)


def actual_forecast_targets(dataset, batch, keys, raw_icu, meta, target_columns, horizons):
    X, M, _, valid, _ = batch
    size = (*X.shape[:2], len(horizons), len(target_columns))
    target = X.new_zeros(size)
    observed = torch.zeros(size, dtype=torch.bool, device=X.device)
    if dataset == "sepsis2019":
        for j, h in enumerate(horizons):
            if X.shape[1] > h:
                target[:, :-h, j] = X[:, h:, target_columns]
                observed[:, :-h, j] = (M[:, h:, target_columns].bool() &
                                      valid[:, h:, None] & valid[:, :-h, None])
    else:
        means = np.asarray(meta["mean"], dtype=np.float32)[target_columns]
        sd = np.asarray(meta["sd"], dtype=np.float32)[target_columns]
        values = raw_icu["x"][[raw_icu["key_index"][k] for k in keys]]
        for j, h in enumerate(horizons):
            real = values[:, 23 + h, target_columns]
            eligible = np.isfinite(real)
            target[:, 23, j] = torch.as_tensor(np.where(eligible, (real - means) / sd, 0.), device=X.device)
            observed[:, 23, j] = torch.as_tensor(eligible, device=X.device)
    return target, observed


def neural_predictions(model, data, selected, batch_size, device, dataset, raw_icu, meta, columns, horizons):
    from scipy.special import expit

    frames, forecasts = [], []
    model.eval()
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    with torch.inference_mode():
        for indices in patient_batches(data, selected, batch_size, 0, 0, shuffle=False):
            batch = temporal_batch(data, indices, device)
            x, mask, age, valid, y = batch
            output = model(x, mask, age, valid)
            score = output["logits"].float().cpu().numpy()
            lam = output["fusion"].mean(-1).cpu().numpy() if output["fusion"] is not None else None
            g = output["gate"].mean(-1).cpu().numpy() if output["gate"] is not None else None
            for i, record in enumerate(indices):
                start_index, end_index = data["offsets"][record:record + 2]
                observed = data["y"][start_index:end_index]
                rows = np.flatnonzero(observed >= 0)
                frame = pd.DataFrame({"patient_key": data["keys"][record],
                                      "cutoff_hour": rows + int(dataset == "icu2012"),
                                      "label": observed[rows], "logit": score[i, rows],
                                      "probability": expit(score[i, rows])})
                if lam is not None:
                    frame["lambda_mean"] = lam[i, rows]
                if g is not None:
                    frame["forecast_gate_mean"] = g[i, rows]
                frames.append(frame)
            if output["forecast"] is not None:
                target, seen = actual_forecast_targets(dataset, batch, data["keys"][indices],
                                                       raw_icu, meta, columns, horizons)
                c = seen.nonzero()
                if len(c):
                    p = output["forecast"][seen].float().cpu().numpy()
                    t = target[seen].cpu().numpy()
                    ids, hours, horizon_ids, features = c.cpu().numpy().T
                    scales = np.asarray(meta["sd"])[columns][features]
                    means = np.asarray(meta["mean"])[columns][features]
                    forecasts.append(pd.DataFrame({
                        "patient_key": data["keys"][indices[ids]], "cutoff_hour": hours + int(dataset == "icu2012"),
                        "horizon_hours": np.asarray(horizons)[horizon_ids],
                        "feature": np.asarray(meta["features"])[np.asarray(columns)[features]],
                        "forecast": p * scales + means, "actual": t * scales + means,
                    }))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    frame = pd.concat(frames, ignore_index=True)
    elapsed = time.perf_counter() - start
    return frame, pd.concat(forecasts, ignore_index=True) if forecasts else None, elapsed


def summarize_forecasts(forecasts):
    from sklearn.metrics import r2_score

    rows = []
    for (feature, horizon), part in forecasts.groupby(["feature", "horizon_hours"], sort=True):
        error = part.forecast.to_numpy() - part.actual.to_numpy()
        mae, mse = np.abs(error).mean(), np.square(error).mean()
        require(mse >= mae ** 2 - 1e-7 * max(mse, 1), "Forecast MAE/MSE inequality failed.")
        variation = np.ptp(part.actual)
        rows.append({"feature": feature, "horizon_hours": horizon, "observed_targets": len(part),
                     "mae": mae, "rmse": math.sqrt(mse), "mean_error": error.mean(),
                     "r2": r2_score(part.actual, part.forecast) if len(part) > 1 and variation > 0 else None})
    return pd.DataFrame(rows)


def train_neural(run, dataset, variant, seed, pilot=False):
    cfg = {"dataset": dataset, "variant": variant, "seed": seed, "width": run.args.width,
           "heads": 4, "batch": run.args.batch, "epochs": min(run.args.epochs, 2) if pilot else run.args.epochs,
           "lr": run.args.lr, "weight_decay": run.args.weight_decay, "beta": run.args.beta,
           "patience": run.args.patience, "amp": run.args.amp and torch.cuda.is_available(),
           "pilot_cap": run.args.pilot_cap if pilot else None, "checkpoint_steps": run.args.checkpoint_steps}
    profile = "pilot" if pilot else "full"
    model_source = sha_bytes("".join(inspect.getsource(part) for part in (
        ClinicalNodeEncoder, TemporalRelations, ClinicalModel, clinical_loss, masked_forecast_loss,
        actual_forecast_targets, patient_batches,
    )).encode())
    device = torch.device(run.args.device if run.args.device != "auto" else
                          "cuda" if torch.cuda.is_available() else "cpu")
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA is unavailable in the active PyTorch runtime.")
    identity = sha_bytes(json_bytes([cfg, run.state["phase_results"]["3"], model_source,
                                   NEURAL[variant], torch.__version__, device.type]))
    run_id = f"{dataset}_{variant}_s{seed}_{profile}_{identity[:10]}"
    folder = run.out / "models" / run_id
    result_path = folder / "result.json"
    if result_path.is_file():
        result = read_json(result_path)
        require(result["signature"] == identity and all(
            file_hash(folder / name) == digest for name, digest in result["artifacts"].items()),
            "Previously completed training artifacts failed verification.")
        run.state["runs"][run_id] = result
        run.update()
        return result
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", {"config": cfg, "signature": identity, "code_sha256": run.code,
                                       "seed": seed, "device": str(device), "environment": environment()})
    run.state["runs"][run_id] = {"status": "IN_PROGRESS", "run_id": run_id, "dataset": dataset,
                                "variant": variant, "evidence": profile, "signature": identity}
    run.update(current_dataset=dataset, current_model=variant, current_subtask=run_id,
               experiment_configuration=cfg)
    work = run.folder(3) / dataset
    meta = read_json(work / "train_preprocessor.json")
    train, validation = (load_npz(work / f"{part}.npz") for part in ("train", "validation"))
    selected = select_pilot(train, cfg["pilot_cap"], seed)
    val_indices = select_pilot(validation, cfg["pilot_cap"], seed)
    features = meta["features"]
    target_columns = [features.index(f) for f in FORECAST_FEATURES[dataset]
                      if f in features and meta["count"][features.index(f)] > 0]
    horizons = forecast_hours(dataset)
    require(target_columns, "No eligible observed physiological target variables.")
    raw_icu = None
    if dataset == "icu2012" and NEURAL[variant].get("forecast"):
        with np.load(run.folder(0) / "icu2012_A" / "observed.npz") as data:
            raw_icu = {"x": data["x"], "key_index": {k: i for i, k in enumerate(data["keys"])}}
    train_y = np.concatenate([train["y"][train["offsets"][i]:train["offsets"][i + 1]]
                              for i in selected])
    positive = int((train_y == 1).sum())
    negative = int((train_y == 0).sum())
    require(positive > 0 and negative > 0, "Training labels lack a class.")
    torch_seed(seed)
    model = ClinicalModel(meta["types"], cfg["width"], cfg["heads"], variant, len(target_columns),
                          horizons).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=1, factor=.5)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    checkpoint = existing_training_checkpoint(folder, identity)
    state = {"epoch": 0, "cursor": 0, "global_step": 0, "patience": cfg["patience"],
             "best": -math.inf, "history": [], "epoch_loss": 0., "epoch_batches": 0}
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"])
        state = checkpoint["state"]
        run.event(f"Resumed {run_id} at epoch {state['epoch'] + 1}, batch {state['cursor']}")

    def latest():
        package = {"signature": identity, "model": model.state_dict(), "optimizer": opt.state_dict(),
                   "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                   "rng": rng_package(), "state": state, "epoch": state["epoch"],
                   "global_step": state["global_step"], "split_sha256": meta["split_sha256"],
                   "configuration": cfg}
        commit_checkpoint(folder, package)
        run.update(training_epoch=state["epoch"], global_step=state["global_step"],
                   latest_compatible_checkpoint=str(folder / "latest.pt"))

    total_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(state["epoch"], cfg["epochs"]):
        if state["patience"] <= 0:
            break
        model.train()
        batches = patient_batches(train, selected, cfg["batch"], seed, epoch)
        for cursor in range(state["cursor"], len(batches)):
            indices = batches[cursor]
            batch = temporal_batch(train, indices, device)
            X, M, D, valid, Y = batch
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg["amp"]):
                pred = model(X, M, D, valid)
                loss = clinical_loss(pred["logits"], Y, valid, model.setting.get("loss", "bce"),
                                     negative / positive)
                if pred["forecast"] is not None:
                    target, seen = actual_forecast_targets(
                        dataset, batch, train["keys"][indices], raw_icu, meta, target_columns, horizons,
                    )
                    loss = loss + cfg["beta"] * masked_forecast_loss(pred["forecast"], target, seen)
            require(torch.isfinite(loss), "Training loss is not finite.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=not cfg["amp"])
            scaler.step(opt)
            scaler.update()
            state["epoch_loss"] += float(loss.detach())
            state["epoch_batches"] += 1
            state["cursor"] = cursor + 1
            state["global_step"] += 1
            if state["global_step"] % cfg["checkpoint_steps"] == 0:
                latest()
        val, _, _ = neural_predictions(model, validation, val_indices, cfg["batch"], device,
                                      dataset, raw_icu, meta, target_columns, horizons)
        validation_metrics = classification_metrics(val.label, val.probability)
        score = validation_metrics["auprc"]
        probabilities = np.clip(val.probability.to_numpy(), 1e-8, 1 - 1e-8)
        y_val = val.label.to_numpy()
        log_loss = -np.mean(y_val * np.log(probabilities) + (1 - y_val) * np.log1p(-probabilities))
        row = {"epoch": epoch + 1, "global_step": state["global_step"],
               "train_loss": state["epoch_loss"] / state["epoch_batches"],
               "validation_classification_log_loss": log_loss,
               "validation_auprc": score, "lr": opt.param_groups[0]["lr"]}
        state["history"].append(row)
        scheduler.step(score)
        if score > state["best"]:
            state["best"], state["patience"] = score, cfg["patience"]
            save_torch(folder / "best.pt", model.state_dict())
        else:
            state["patience"] -= 1
        state.update(epoch=epoch + 1, cursor=0, epoch_loss=0., epoch_batches=0)
        write_csv(folder / "training_history.csv", pd.DataFrame(state["history"]))
        latest()
        run.event(f"{run_id} epoch {epoch + 1}: train loss {row['train_loss']:.5f}, val AP {score:.5f}")
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    val, forecasts, inference_time = neural_predictions(model, validation, val_indices, cfg["batch"], device,
                                                       dataset, raw_icu, meta, target_columns, horizons)
    write_csv(folder / "validation_predictions.csv", val)
    if forecasts is not None:
        write_csv(folder / "validation_forecasts.csv", forecasts)
        write_csv(folder / "forecast_metrics.csv", summarize_forecasts(forecasts))
    results = {"status": "VALIDATED", "signature": identity, "run_id": run_id, "dataset": dataset,
               "variant": variant, "seed": seed, "evidence": f"{profile} development",
               "train_records": len(selected), "validation_records": len(val_indices),
               "train_positive_labels": positive, "train_negative_labels": negative,
               "metrics": classification_metrics(val.label, val.probability), "epochs": state["epoch"],
               "parameters": sum(p.numel() for p in model.parameters()),
               "latency_ms_per_eligible_prediction": inference_time * 1000 / len(val),
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "wall_seconds_this_session": time.perf_counter() - total_start,
               "artifacts": {file.name: file_hash(file) for file in folder.iterdir() if file.is_file()}}
    write_json(result_path, results)
    run.state["runs"][run_id] = results
    run.update()
    return results


def phase_ten(run):
    torch.set_num_threads(run.args.threads)
    p3 = run.state["phase_results"]["3"]
    baseline_variants = ("prevalence", "logistic", "last_observation")
    if not run.args.variant or run.args.variant in (*baseline_variants, "lightgbm"):
        variants = (run.args.variant,) if run.args.variant else baseline_variants
        for dataset in ((run.args.dataset,) if run.args.dataset else ("sepsis2019", "icu2012", "uci")):
            for variant in variants:
                if dataset == "uci" and variant == "last_observation":
                    continue
                run.step(f"{dataset}_{variant}", lambda out: baseline_development(run, dataset, variant, out),
                         p3, "classical-baseline-v1", dataset, variant)
    if run.args.baselines_only or (run.args.variant is not None and run.args.variant not in NEURAL):
        raise Blocked("Full neural training remains pending. Completed development baselines were saved.")
    cpu_matrix = run.args.enable_cpu_matrix
    if run.args.pilot or (not torch.cuda.is_available() and not cpu_matrix):
        datasets = (run.args.dataset,) if run.args.dataset in {"sepsis2019", "icu2012"} else ("sepsis2019", "icu2012")
        variants = (run.args.variant,) if run.args.variant in NEURAL else ("adaptive", "forecast_gate")
        for dataset in datasets:
            for variant in variants:
                train_neural(run, dataset, variant, run.args.seeds[0], pilot=True)
        raise Blocked("Pilot results were saved. Full multi-seed neural training needs CUDA or --enable-cpu-matrix.")
    datasets = (run.args.dataset,) if run.args.dataset else ("sepsis2019", "icu2012")
    variants = (run.args.variant,) if run.args.variant else ("gru", "static", "adaptive", "aux", "forecast_gate")
    require(all(dataset != "uci" for dataset in datasets), "UCI uses encounter-level tabular models.")
    results = [train_neural(run, dataset, variant, seed)
               for dataset in datasets for variant in variants for seed in run.args.seeds]
    if run.args.variant or run.args.dataset:
        raise Blocked("Requested runs were saved. Resume without selectors to complete the Phase 10 roster.")
    return {"evidence": "full development", "training_runs": [r["run_id"] for r in results]}


PHASES[10] = phase_ten


def paired_predictions(first, second):
    columns = ["patient_key", "encounter_key" if "encounter_key" in first else "cutoff_hour"]
    require(set(columns) <= set(second), "Cannot pair prediction files with different key schema.")
    left = first[columns + ["label", "probability"]]
    right = second[columns + ["label", "probability"]]
    pair = left.merge(right, on=columns, how="outer", suffixes=("_a", "_b"),
                      validate="one_to_one", indicator=True)
    require(pair._merge.eq("both").all() and pair.label_a.eq(pair.label_b).all(),
            "Paired predictions differ in exact outcome keys or labels.")
    return pair


def ranking_stat(labels, scores, groups):
    ordering = np.argsort(-np.asarray(scores), kind="stable")
    predictions = np.asarray(scores)[ordering]
    sizes = np.r_[0, np.flatnonzero(predictions[1:] != predictions[:-1]) + 1]
    y = np.asarray(labels)[ordering].astype(float)
    g = np.asarray(groups)[ordering]

    def calculate(weights):
        w = weights[g]
        positives = np.add.reduceat(w * y, sizes)
        counts = np.add.reduceat(w, sizes)
        negatives = counts - positives
        size_p, size_n = positives.sum(), negatives.sum()
        if min(size_p, size_n) <= 0:
            return np.nan, np.nan
        tp, rows = positives.cumsum(), counts.cumsum()
        precision = np.divide(tp, rows, out=np.zeros_like(tp), where=rows > 0)
        ap = np.dot(precision, positives) / size_p
        auc = np.dot(positives, size_n - negatives.cumsum() + negatives * .5) / (size_p * size_n)
        return ap, auc

    return calculate


def cluster_statistics(first, second=None, repetitions=2000, seed=42):
    if second is not None:
        pair = paired_predictions(first, second)
        y, p, q = pair.label_a, pair.probability_a, pair.probability_b
        groups, unique = pd.factorize(pair.patient_key, sort=True)
        reference = ranking_stat(y, q, groups)
    else:
        y, p = first.label, first.probability
        groups, unique = pd.factorize(first.patient_key, sort=True)
        reference = None
    evaluate = ranking_stat(y, p, groups)
    n = len(unique)
    require(n > 1, "Patient bootstrap needs two or more clusters.")
    draws = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        weights = np.bincount(draws.integers(0, n, n), minlength=n)
        a = np.asarray(evaluate(weights))
        values.append(a if reference is None else a - np.asarray(reference(weights)))
    point = np.asarray(evaluate(np.ones(n)))
    if reference is not None:
        point -= np.asarray(reference(np.ones(n)))
    values = np.asarray(values)
    ok = np.isfinite(values).all(axis=1)
    interval = np.percentile(values[ok], [2.5, 97.5], axis=0) if ok.any() else np.full((2, 2), np.nan)
    return {
        "patient_clusters": n, "replicates_requested": repetitions, "replicates_valid": int(ok.sum()),
        "seed": seed, "is_paired_difference": reference is not None,
        **{metric: {"estimate": point[j], "lower_95": interval[0, j], "upper_95": interval[1, j]}
           for j, metric in enumerate(("auprc", "auroc"))},
    }


def sepsis_decisions(frame, threshold):
    frame = frame.sort_values(["patient_key", "cutoff_hour"])
    hours, detected, positives, false_alarms, alarms = 0, 0, 0, 0, 0
    utility, best, inactive = 0., 0., 0.
    lead = []
    for _, data in frame.groupby("patient_key", sort=False):
        n = len(data)
        hours += n
        y = data.label.to_numpy()
        t = data.cutoff_hour.to_numpy()
        require(np.array_equal(t, np.arange(n)), "Utility requires a full contiguous hourly record.")
        prediction = data.probability.to_numpy() >= threshold
        episodes = np.flatnonzero(prediction & ~np.r_[False, prediction[:-1]])
        alarms += len(episodes)
        if y.any():
            first = np.flatnonzero(y)[0]
            onset = first + 6
            relative = t - onset
            within = relative <= 3
            yes = np.where(relative <= -6, np.maximum((relative + 12) / 6., -.05), (3 - relative) / 9.)
            no = np.where(relative > -6, -2 * (relative + 6) / 9., 0.)
            ideal = (relative >= -12) & within
            utility += float(np.where(within, np.where(prediction, yes, no), 0.).sum())
            best += float(np.where(ideal, yes, 0.).sum())
            inactive += float(np.where(within, no, 0.).sum())
            positives += 1
            early = episodes[(episodes >= onset - 12) & (episodes <= onset)]
            detected += bool(len(early))
            if len(early) and first > 0 and onset < n:
                lead.append(int(onset - early[0]))
            false_alarms += int(((episodes < onset - 12) | (episodes > onset + 3)).sum())
        else:
            utility -= .05 * int(prediction.sum())
            false_alarms += len(episodes)
    return {"utility": (utility - inactive) / (best - inactive) if best > inactive else None,
            "alerts": alarms, "false_alerts": false_alarms, "patient_hours": hours,
            "false_alerts_per_100_hours": 100 * false_alarms / hours if hours else None,
            "septic_records": positives, "detected_records": detected,
            "event_sensitivity": detected / positives if positives else None,
            "lead_median_hours": float(np.median(lead)) if lead else None, "lead_times_hours": lead}


def reliability(labels, probabilities, bins=15):
    group = np.minimum(np.asarray(probabilities * bins, dtype=int), bins - 1)
    rows = []
    for i in range(bins):
        keep = group == i
        if keep.any():
            rows.append({"bin": i, "count": int(keep.sum()), "observed": float(labels[keep].mean()),
                         "predicted": float(probabilities[keep].mean())})
    frame = pd.DataFrame(rows)
    ece = np.average(np.abs(frame.observed - frame.predicted), weights=frame["count"])
    return frame, float(ece)


def fit_validation_policy(frame, dataset):
    from scipy.optimize import minimize_scalar
    from scipy.special import expit
    from sklearn.metrics import precision_recall_curve

    labels = frame.label.to_numpy(dtype=float)
    logits = frame.logit.to_numpy(dtype=float)

    def objective(log_temperature):
        z = logits / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0., z) - labels * z))

    optimum = minimize_scalar(objective, bounds=(math.log(.05), math.log(20.)), method="bounded")
    require(optimum.success, "Calibration optimization failed.")
    temperature = float(np.exp(optimum.x))
    probabilities = expit(logits / temperature)
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[int(np.argmax(f1))])
    return {"temperature": temperature, "threshold": threshold, "method": "validation-only temperature scaling",
            "threshold_selection": "maximum validation F1, lowest threshold on ties", "dataset": dataset}


def scores_with_policy(frame, policy, dataset):
    from scipy.special import expit, logit
    from sklearn.linear_model import LogisticRegression

    calibrated = frame.copy()
    calibrated["probability"] = expit(frame.logit.to_numpy() / policy["temperature"])
    probability = calibrated.probability.to_numpy()
    y = calibrated.label.to_numpy()
    values = classification_metrics(y, probability, policy["threshold"])
    values["raw_brier"] = float(np.mean((frame.probability - y) ** 2))
    histogram, values["ece_15_equal_width_bins"] = reliability(y, probability)
    if np.ptp(probability) > 1e-9:
        log_odds = logit(probability.clip(1e-8, 1 - 1e-8)).reshape(-1, 1)
        assess = LogisticRegression(C=1e6, max_iter=200).fit(log_odds, y)
        values["calibration_intercept"] = float(assess.intercept_[0])
        values["calibration_slope"] = float(assess.coef_[0, 0])
    if dataset == "sepsis2019":
        values.update(sepsis_decisions(calibrated, policy["threshold"]))
    return calibrated, histogram, values


def completed_run_paths(run, include_pilot=False):
    for path in sorted((run.out / "models").glob("*/result.json")):
        record = read_json(path)
        if record["evidence"] == "full development" or include_pilot:
            yield path.parent, record
    for path in sorted(run.folder(10).glob("*/validation_metrics.json")):
        yield path.parent, read_json(path)
    for path in sorted(run.folder(13).glob("*/validation_metrics.json")):
        yield path.parent, read_json(path)


def calibration_step(run, out):
    summaries = []
    for path, info in completed_run_paths(run):
        validation = pd.read_csv(path / "validation_predictions.csv")
        policy = fit_validation_policy(validation, info["dataset"])
        _, reliability_curve, scores = scores_with_policy(validation, policy, info["dataset"])
        policy["validation_sha256"] = file_hash(path / "validation_predictions.csv")
        report = {"dataset": info["dataset"], "variant": info["variant"], "run": path.name,
                  "policy": policy, "validation": scores}
        write_json(out / f"{path.name}_calibration.json", report)
        write_csv(out / f"{path.name}_reliability.csv", reliability_curve)
        summaries.append({"run": path.name, "dataset": info["dataset"], "variant": info["variant"],
                          "raw_brier": scores["raw_brier"], "calibrated_brier": scores["brier"],
                          "ece": scores["ece_15_equal_width_bins"], "temperature": policy["temperature"],
                          "threshold": policy["threshold"]})
    write_csv(out / "calibration_summary.csv", pd.DataFrame(summaries))
    return {"runs": len(summaries), "sample": "development validation", "results": summaries}


def phase_eleven(run):
    return run.step("calibration", lambda out: calibration_step(run, out),
                    run.state["phase_results"]["10"], "calibration-v1")


PHASES[11] = phase_eleven


def model_metadata(run, folder, dataset):
    metadata = read_json(run.folder(3) / dataset / "train_preprocessor.json")
    cfg = read_json(folder / "config.json")["config"]
    selected = [metadata["features"].index(feature) for feature in FORECAST_FEATURES[dataset]
                if feature in metadata["features"] and metadata["count"][metadata["features"].index(feature)]]
    return metadata, cfg, selected, forecast_hours(dataset)


def frozen_neural(run, folder, dataset, device):
    metadata, cfg, columns, horizons = model_metadata(run, folder, dataset)
    model = ClinicalModel(metadata["types"], cfg["width"], cfg["heads"],
                          cfg["variant"], len(columns), horizons).to(device)
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    return model.eval(), metadata, cfg, columns, horizons


def graph_statistics(edges):
    sets = [{i - int(source) for source in row if source >= 0} for i, row in enumerate(edges)]
    previous = set()
    output = []
    for index, current in enumerate(sets):
        union = previous | current
        output.append({"cutoff_index": index, "selected_long_edges": len(current),
                       "mean_long_edge_lag": float(np.mean(list(current))) if current else None,
                       "edge_lag_profile_turnover": 1 - len(current & previous) / len(union) if union else 0.})
        previous = current
    return output


def explain_development(run, dataset, out):
    candidates = [(p, rec) for p, rec in completed_run_paths(run)
                  if rec["dataset"] == dataset and rec["variant"] == "adaptive" and "seed" in rec]
    if not candidates:
        raise Blocked(f"No full development adaptive model for {dataset}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation = load_npz(run.folder(3) / dataset / "validation.npz")
    raw = load_npz(run.folder(0) / f"{dataset}_A" / "observed.npz")
    raw_keys = {k: n for n, k in enumerate(raw["keys"])}
    orders = select_pilot(validation, min(run.args.explanation_records, len(validation["keys"])), run.args.split_seed)
    output = []
    graph = []
    for folder, result in candidates:
        model, meta, _, _, _ = frozen_neural(run, folder, dataset, device)
        dimensions = len(meta["features"])
        for ordinal, ix in enumerate(orders):
            raw_index = raw_keys[validation["keys"][ix]]
            x, mask, age, valid, y = temporal_batch(validation, [ix], device)
            with torch.inference_mode():
                original = model(x, mask, age, valid)
            if original["graph_edges"]:
                graph.extend({"seed": result["seed"], "audit_record": ordinal, **row}
                             for row in graph_statistics(original["graph_edges"][1][0].cpu().numpy()))
            base = original["logits"].sigmoid()[0]
            if dataset == "sepsis2019":
                a, b = raw["offsets"][raw_index:raw_index + 2]
                values = raw["x"][a:b]
                cutoffs = np.arange(len(values)) * 60
                minutes = np.broadcast_to(cutoffs[:, None], values.shape)
                evaluate = np.arange(len(values))
            else:
                values = raw["x"][raw_index, :24]
                minutes = raw["minute"][raw_index, :24]
                cutoffs = np.arange(1, 25) * 60
                evaluate = [23]
            with torch.inference_mode():
                for i in range(dimensions):
                    perturbed = values.copy()
                    perturbed[:, i] = np.nan
                    X, M, D, _ = transform_history(perturbed, minutes, cutoffs, meta, np.asarray(meta["types"]))
                    args = [torch.as_tensor(v[None], device=device, dtype=torch.float32) for v in (X, M, D)]
                    revised = model(*args, valid)["logits"].sigmoid()[0]
                    differences = (base[evaluate] - revised[evaluate]).abs().cpu().numpy()
                    output.append({"seed": result["seed"], "audit_record": ordinal,
                                   "feature": meta["features"][i], "mean_risk_change": float(differences.mean())})
    frame = pd.DataFrame(output)
    write_csv(out / "observed_feature_deletion.csv", frame)
    write_csv(out / "feature_sensitivity.csv",
              frame.groupby(["seed", "feature"], as_index=False).mean(numeric_only=True)
              .drop(columns="audit_record"))
    if graph:
        write_csv(out / "graph_updates.csv", pd.DataFrame(graph))
    return {"validation_records": len(orders), "model_seeds": [r["seed"] for _, r in candidates],
            "unit": "absolute risk change after removal of observed measurements",
            "uncertainty": "sensitivity analysis on a reproducibly selected validation subset"}


def phase_twelve(run):
    return {dataset: run.step(dataset, lambda out: explain_development(run, dataset, out),
                              run.state["phase_results"]["11"], "prefix-explanation-v1")
            for dataset in ("sepsis2019", "icu2012")}


def development_missingness(run, dataset, out):
    candidates = [(p, item) for p, item in completed_run_paths(run)
                  if item["dataset"] == dataset and item["variant"] == "adaptive" and
                  item["evidence"] == "full development"]
    require(dataset == "icu2012" and bool(candidates), "An eligible full-development ICU model is required.")
    values = load_npz(run.folder(0) / "icu2012_A" / "observed.npz")
    validation = load_npz(run.folder(3) / "icu2012" / "validation.npz")
    index = {k: i for i, k in enumerate(values["keys"])}
    locations = [index[k] for k in validation["keys"]]
    raw = values["x"][locations, :24]
    reported_at = values["minute"][locations, :24]
    observed = np.isfinite(raw)
    cutoffs = np.arange(1, 25) * 60
    rng = np.random.default_rng(20261121)
    draws = rng.random(raw.shape)
    results = []
    torch.set_num_threads(run.args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path, item in candidates:
        base = pd.read_csv(path / "validation_predictions.csv")
        model, meta, cfg, cols, horizons = frozen_neural(run, path, dataset, device)
        for probability in (.10, .20, .30):
            discarded = observed & (draws < probability)
            perturbed = np.where(discarded, np.nan, raw)
            transforms = [transform_history(x, minute, cutoffs, meta, np.asarray(meta["types"]))
                          for x, minute in zip(perturbed, reported_at)]
            data = {**validation, **{name: np.concatenate(items) for name, items in
                                   zip(("x", "mask", "age"), zip(*(r[:3] for r in transforms)))}}
            prediction, _, _ = neural_predictions(model, data, np.arange(len(data["keys"])), cfg["batch"],
                                                  device, dataset, None, meta, cols, horizons)
            stat = cluster_statistics(prediction, base, repetitions=run.args.bootstrap_report,
                                      seed=run.args.split_seed)
            results.append({"seed": item["seed"], "nominal_removal_fraction": probability,
                            "measured_removed_fraction": discarded.sum() / observed.sum(),
                            "validation_patients": len(data["keys"]),
                            "raw_validation_auprc": item["metrics"]["auprc"],
                            "perturbed_validation_auprc": classification_metrics(
                                prediction.label, prediction.probability)["auprc"],
                            **stat["auprc"]})
    write_csv(out / "mcar_validation.csv", pd.DataFrame(results))
    return {"runs": len(results), "scope": "Development validation MCAR stress test", "dataset": dataset}


def development_diagnostics(run):
    dataset = run.args.dataset or "icu2012"
    require(dataset == "icu2012", "This validated development diagnostic currently supports ICU mortality.")
    folder = run.out / "development_diagnostics" / dataset
    with exclusive_run(folder):
        explanation = explain_development(run, dataset, folder)
        stress = development_missingness(run, dataset, folder)
        write_json(folder / "diagnostics_result.json", {
            "explanation": explanation, "missingness": stress, "code_sha256": run.code,
            "scope": "Development diagnostics, independent of frozen external and internal test evaluation",
        })
    print(folder, flush=True)


def build_freeze(run, selected, out):
    entries = []
    for folder, result in selected:
        dataset = result["dataset"]
        prediction_path = folder / "validation_predictions.csv"
        validation = pd.read_csv(prediction_path)
        weights = folder / ("best.pt" if "seed" in result else "model.joblib")
        policy = fit_validation_policy(validation, dataset)
        preprocessor = run.folder(3) / dataset / (
            "train_preprocessor.joblib" if dataset == "uci" else "train_preprocessor.json"
        )
        sources = [run.folder(0) / "dataset_manifest.json", run.folder(2) / "splits/split_manifest.csv"]
        entry = {"run": folder.name, "dataset": dataset, "variant": result["variant"],
                 "seed": result.get("seed"), "policy": policy, "validation_auprc": result["metrics"]["auprc"],
                 "folder": folder.relative_to(run.out).as_posix(),
                 "sha256": {p.relative_to(run.out).as_posix(): file_hash(p)
                            for p in [weights, prediction_path, preprocessor, *sources]}}
        if "seed" in result:
            config = folder / "config.json"
            entry["sha256"][config.relative_to(run.out).as_posix()] = file_hash(config)
        entries.append(entry)
    require(entries, "No approved validation roster for freeze.")
    selected_models = {}
    for dataset in ("sepsis2019", "icu2012", "uci"):
        candidates = [x for x in entries if x["dataset"] == dataset]
        if candidates:
            best = sorted(candidates, key=lambda x: (-x["validation_auprc"], x["run"]))[0]
            selected_models[dataset] = best["run"]
    output = {"created_utc": now(), "code_sha256": run.code, "entries": entries,
              "selected_on_validation_auprc": selected_models,
              "planned_holdout": {"sepsis2019": ["internal_test", "B"], "icu2012": ["B", "C"],
                                  "uci": ["internal_test"]}, "bootstrap_repetitions": 2000}
    write_json(out / "evaluation_lock.json", output)
    return {"entries": len(entries), "selected": selected_models}


def phase_thirteen(run):
    p3 = run.state["phase_results"]["3"]
    if not torch.cuda.is_available() and not run.args.enable_cpu_matrix:
        raise Blocked("The full baseline and ablation roster needs a verified training runtime.")
    for dataset in ("sepsis2019", "icu2012", "uci"):
        run.step(f"{dataset}_lightgbm",
                 lambda out: baseline_development(run, dataset, "lightgbm", out),
                 p3, "classical-baseline-v1", dataset, "lightgbm")
    runs = [train_neural(run, dataset, variant, seed)
            for dataset in ("sepsis2019", "icu2012") for variant in NEURAL for seed in run.args.seeds]
    names = {record["run_id"] for record in runs}
    actual = [(folder, item) for folder, item in completed_run_paths(run)
              if "seed" not in item or item["run_id"] in names]
    return run.step("freeze", lambda out: build_freeze(run, actual, out),
                    run.state["phase_results"]["12"], sorted(names), "preregistered-freeze-v1")


def check_freeze(run):
    lock = run.folder(13) / "freeze" / "evaluation_lock.json"
    require(lock.is_file(), "Missing evaluation freeze.")
    accepted = run.state["steps"]["P13/freeze"]["artifacts"]["evaluation_lock.json"]
    require(file_hash(lock) == accepted, "Evaluation lock has changed.")
    result = read_json(lock)
    require(result["code_sha256"] == run.code, "Frozen model/evaluation code has changed.")
    for entry in result["entries"]:
        for name, expected in entry["sha256"].items():
            require(file_hash(run.out / name) == expected, f"Frozen input changed: {name}.")
    return result


def holdout_temporal(run, dataset, cohort):
    here = run.folder(3) / dataset
    metadata = read_json(here / "train_preprocessor.json")
    features = metadata["features"]
    types = np.asarray(metadata["types"])
    if cohort == "internal_test":
        data = load_npz(here / "internal_test.npz")
        raw = load_npz(run.folder(0) / f"{dataset}_A/observed.npz")
        r = {k: i for i, k in enumerate(raw["keys"])}
        data["y"] = np.concatenate([raw["y"][raw["offsets"][r[k]]:raw["offsets"][r[k] + 1]]
                                    for k in data["keys"]])
        return data, None
    src = source_paths(run.root)
    catalog = pd.read_csv(run.folder(0) / f"{dataset}_{cohort}/file_signatures.csv", dtype=str)
    signatures = catalog[catalog.source.eq(cohort)].set_index("record_key").sha256.to_dict()
    X, M, D, Y, keys, future, offsets = [], [], [], [], [], [], [0]
    outcomes = icu_outcomes(src["icu"] / f"Outcomes-{cohort.lower()}.txt") if dataset == "icu2012" else {}
    if outcomes:
        entry = read_json(run.folder(0) / f"icu2012_{cohort}/result.json")["results"]
        require(file_hash(src["icu"] / f"Outcomes-{cohort.lower()}.txt") == entry["outcome_sha256"],
                "Frozen ICU outcome file changed.")

    def record(identifier, payload):
        identity = key(dataset, identifier)
        require(signatures.pop(identity, None) == sha_bytes(payload), "Frozen holdout source bytes changed.")
        if dataset == "sepsis2019":
            values, y = read_sepsis(payload, labels=True)
            cutoffs = np.arange(len(y)) * 60
            minutes = np.broadcast_to(cutoffs[:, None], values.shape)
        else:
            whole, times = icu_grids(parse_icu(payload, identifier), features, 60)
            values, minutes = whole[:24], times[:24]
            cutoffs = np.arange(1, 25) * 60
            y = np.full(24, -1, np.int8)
            y[-1] = outcomes[identifier]
            future.append(whole)
        x, mask, age, _ = transform_history(values, minutes, cutoffs, metadata, types)
        X.append(x)
        M.append(mask)
        D.append(age)
        Y.append(y)
        keys.append(identity)
        offsets.append(offsets[-1] + len(y))

    if dataset == "sepsis2019":
        for path in sorted((src["sepsis"] / "training_setB").glob("*.psv")):
            record(path.stem, path.read_bytes())
    elif cohort == "B":
        for path in sorted((src["icu"] / "set-b").glob("*.txt")):
            if path.stem.isdecimal():
                record(path.stem, path.read_bytes())
    else:
        with tarfile.open(src["icu"] / "set-c.tar.gz", "r|gz") as archive:
            for member in archive:
                stem = Path(member.name).stem
                if member.isfile() and stem.isdecimal() and member.name.endswith(".txt"):
                    with archive.extractfile(member) as stream:
                        record(stem, stream.read())
    require(not signatures, "Registered holdout records are missing.")
    data = {"x": np.concatenate(X), "mask": np.concatenate(M), "age": np.concatenate(D),
            "y": np.concatenate(Y), "keys": np.asarray(keys), "offsets": np.asarray(offsets)}
    raw = {"x": np.asarray(future), "key_index": {k: i for i, k in enumerate(keys)}} if future else None
    return data, raw


def holdout_uci(run):
    X, frame = load_uci_partition(run, "internal_test")
    sources = source_paths(run.root)
    source = sources["uci"] / "diabetic_data.csv"
    manifest = read_json(run.folder(0) / "dataset_manifest.json")
    require(file_hash(source) == manifest["cohorts"]["uci"]["sha256"], "Frozen UCI source changed.")
    cohort, _ = uci_cohort(source, read_json(run.folder(0) / "uci/mapping.json"))
    targets = cohort.set_index("encounter_key").label.reindex(frame.encounter_key)
    require(targets.notna().all(), "Missing frozen UCI outcomes.")
    frame["label"] = targets.to_numpy()
    return X, frame


def evaluate_holdout(run, item, partition, loaded, out):
    import joblib
    from scipy.special import logit

    path = run.out / item["folder"]
    dataset = item["dataset"]
    raw = None
    if item["seed"] is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, meta, cfg, cols, horizons = frozen_neural(run, path, dataset, device)
        data, raw = loaded
        frame, forecasts, latency = neural_predictions(model, data, np.arange(len(data["keys"])),
                                                       cfg["batch"], device, dataset, raw, meta, cols, horizons)
        if forecasts is not None:
            write_csv(out / "forecast_metrics.csv", summarize_forecasts(forecasts))
    else:
        if dataset == "uci":
            X, frame = loaded
            frame = frame.copy()
        else:
            data, _ = loaded
            X = tabular_temporal(data, "latest" if item["variant"] == "last_observation" else "standard")
            frame = prediction_keys(data, dataset)
        start = time.perf_counter()
        model = joblib.load(path / "model.joblib")
        probability = np.full(len(frame), model) if isinstance(model, float) else model.predict_proba(X)[:, 1]
        latency = time.perf_counter() - start
        frame["probability"] = probability
        frame["logit"] = logit(np.clip(probability, 1e-8, 1 - 1e-8))
    calibrated, bins, measurements = scores_with_policy(frame, item["policy"], dataset)
    uncertainty = cluster_statistics(calibrated)
    write_csv(out / "predictions.csv", calibrated)
    write_csv(out / "reliability.csv", bins)
    result = {"dataset": dataset, "partition": partition, "run": item["run"],
              "variant": item["variant"], "seed": item["seed"], "metrics": measurements,
              "uncertainty": uncertainty, "inference_seconds": latency}
    write_json(out / "metrics.json", result)
    return result


def phase_fourteen(run):
    lock = check_freeze(run)
    summaries = []
    for dataset, partitions in lock["planned_holdout"].items():
        for partition in partitions:
            loaded = holdout_uci(run) if dataset == "uci" else holdout_temporal(run, dataset, partition)
            for entry in lock["entries"]:
                if entry["dataset"] == dataset:
                    tag = f"{dataset}_{partition}_{entry['run']}"
                    summaries.append(run.step(tag, lambda out: evaluate_holdout(run, entry, partition, loaded, out),
                                              run.state["phase_results"]["13"], tag, run.code))
    return {"runs": len(summaries), "test_results": summaries}


def phase_fifteen(run):
    def reproducibility(out):
        evidence = []
        for path in sorted(run.folder(14).glob("*/metrics.json")):
            item = read_json(path)
            prediction = pd.read_csv(path.parent / "predictions.csv")
            previous = item["metrics"]
            new = classification_metrics(prediction.label, prediction.probability, previous["threshold"])
            require(all(np.isclose(previous[field], new[field], rtol=1e-9, atol=1e-10)
                        for field in ("auroc", "auprc", "brier")), "Saved prediction replay differs.")
            evidence.append({"dataset": item["dataset"], "partition": item["partition"], "run": item["run"],
                             "rows": len(prediction), "metric_replay": "PASS",
                             "elapsed_seconds": item["inference_seconds"],
                             "latency_ms_per_row": item["inference_seconds"] * 1000 / len(prediction)})
        require(evidence, "No locked scores to verify.")
        write_csv(out / "efficiency_and_metric_replay.csv", pd.DataFrame(evidence))
        write_json(out / "environment.json", environment())
        return {"reconstructed_runs": len(evidence)}

    return run.step("reproducibility", reproducibility, run.state["phase_results"]["14"], "metric-replay-v1")


PHASES.update({12: phase_twelve, 13: phase_thirteen, 14: phase_fourteen, 15: phase_fifteen})


PALETTE = ("#147C82", "#275C96", "#AB532B", "#6B4E9B", "#558640", "#BD344A", "#6C7780")


def scientific_plot(path, title, x_label, y_label, series, kind="line", labels=None):
    """Render the same vector plot to PDF and a 300-DPI PNG."""
    import shutil
    import subprocess
    from PIL import Image, ImageDraw, ImageFont
    from reportlab.pdfgen import canvas

    labels = None if labels is None else list(labels)
    W, H = 600, 352
    left, right, bottom, top = 68, 576, (105 if labels else 64), 278
    raster_scale = 300 / 72
    raster = Image.new("RGB", (round(W * raster_scale), round(H * raster_scale)), "white")
    draw = ImageDraw.Draw(raster)
    path = Path(path)
    font_file = next((p for p in (Path("C:/Windows/Fonts/arial.ttf"),
                                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
                      if p.is_file()), None)
    live = [(str(label), np.asarray(x, dtype=float), np.asarray(y, dtype=float), color)
            for label, x, y, color in series]
    live = [(label, x[np.isfinite(x) & np.isfinite(y)], y[np.isfinite(x) & np.isfinite(y)], color)
            for label, x, y, color in live]
    live = [(label, x, y, color) for label, x, y, color in live if len(x)]
    if not live:
        return
    xlo = min(x.min() for _, x, _, _ in live)
    xhi = max(x.max() for _, x, _, _ in live)
    ylo = min(y.min() for _, _, y, _ in live)
    yhi = max(y.max() for _, _, y, _ in live)
    if xhi == xlo:
        xlo, xhi = xlo - .5, xhi + .5
    if kind == "bar":
        margin = (xhi - xlo) / max(max(len(x) for _, x, _, _ in live) - 1, 1) * .6
        xlo, xhi = xlo - margin, xhi + margin
        ylo = min(ylo, 0)
    if yhi == ylo:
        yhi += 1
    yhi += (yhi - ylo) * .09

    def rx(x):
        return left + (x - xlo) * (right - left) / (xhi - xlo)

    def ry(y):
        return bottom + (y - ylo) * (top - bottom) / (yhi - ylo)

    def point(x, y):
        return x * raster_scale, (H - y) * raster_scale

    with atomic_file(path.with_suffix(".pdf"), binary=True) as stream:
        pdf = canvas.Canvas(stream, pagesize=(W, H))

        def text(x, y, content, size=9, color="#233444"):
            pdf.setFont("Helvetica", size)
            pdf.setFillColor(color)
            pdf.drawString(x, y, content)
            font = (ImageFont.truetype(str(font_file), round(size * raster_scale))
                    if font_file else ImageFont.load_default(size=round(size * raster_scale)))
            draw.text(point(x, y), content, fill=color, font=font, anchor="ls")

        def line(x0, y0, x1, y1, color="#C9D5DC", width=.7):
            pdf.setLineWidth(width)
            pdf.setStrokeColor(color)
            pdf.line(x0, y0, x1, y1)
            draw.line([point(x0, y0), point(x1, y1)], fill=color, width=max(1, round(width * raster_scale)))

        def rectangle(x, y, w, h, color):
            pdf.setFillColor(color)
            pdf.rect(x, y, w, h, stroke=0, fill=1)
            draw.rectangle([point(x, y + h), point(x + w, y)], fill=color)

        text(left, 319, title, 17)
        text(left, 299, y_label.upper(), 9)
        text(left, 18, x_label.upper(), 9)
        for value in np.linspace(ylo, yhi, 6):
            y = ry(value)
            line(left, y, right, y)
            text(left - 51, y - 3, f"{value:,.3g}", 8)
        if labels:
            for i, label in enumerate(labels):
                x = rx(i)
                lines = [part[:14] for part in str(label).replace("_", " ").split()[:3]]
                for row, segment in enumerate(lines):
                    text(x - min(20, len(segment) * 2), bottom - 16 - 11 * row, segment, 8)
        else:
            for value in np.linspace(xlo, xhi, 7):
                x = rx(value)
                line(x, bottom, x, bottom - 4)
                text(x - 12, bottom - 17, f"{value:,.3g}", 8)
        line(left, bottom, right, bottom, "#415A6B")
        step = (right - left) / max(max(len(x) for _, x, _, _ in live), 1)
        for i, (caption, xs, ys, color) in enumerate(live):
            last = None
            for X, Y in zip(xs, ys):
                x, y = rx(X), ry(Y)
                if kind == "bar":
                    base = ry(0.)
                    rectangle(x - step * .36, min(y, base), step * .72, abs(y - base), color)
                elif kind == "scatter":
                    rectangle(x - 1.2, y - 1.2, 2.4, 2.4, color)
                elif last is not None:
                    line(*last, x, y, color, 1.8)
                last = (x, y)
            if len(live) > 1 or caption:
                lx = left + (i % 3) * 166
                ly = 44 - (i // 3) * 13
                line(lx, ly + 3, lx + 14, ly + 3, color, 2)
                text(lx + 18, ly, caption, 8)
        pdf.showPage()
        pdf.save()
    program = shutil.which("pdftoppm")
    if program:
        completed = subprocess.run([program, "-png", "-r", "300", "-singlefile",
                                    str(path.with_suffix(".pdf"))], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, check=False)
        if completed.returncode == 0 and completed.stdout.startswith(b"\x89PNG"):
            raster = Image.open(io.BytesIO(completed.stdout)).convert("RGB")
    with atomic_file(path.with_suffix(".png"), binary=True) as stream:
        raster.save(stream, format="PNG", dpi=(300, 300))


def hist_plot(path, title, values, unit, color, cap=None):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return
    if cap is not None:
        values = values[values <= cap]
        title = f"{title} up to {cap}"
    bins = min(24, max(5, int(np.sqrt(len(values)))))
    counts, boundaries = np.histogram(values, bins=bins)
    scientific_plot(path, title, unit, "Count", [("", (boundaries[1:] + boundaries[:-1]) / 2,
                                                   counts, color)], "bar")


def coverage_figure(path, variables, title, color):
    selected = variables.sort_values("missing_fraction", ascending=False).head(8)
    scientific_plot(path, title, "Clinical variable", "Missing %", [
        ("", np.arange(len(selected)), selected.missing_fraction.to_numpy() * 100, color),
    ], "bar", selected.feature.tolist())


def report_figures(run, out, records):
    out.mkdir(parents=True, exist_ok=True)
    for k, dataset in enumerate(("sepsis2019_A", "icu2012_A", "uci", "mimic")):
        source = run.folder(0) / dataset
        if not (source / "distributions.npz").exists():
            continue
        distributions = load_npz(source / "distributions.npz")
        prefix = {"sepsis2019_A": "2019 sepsis A", "icu2012_A": "2012 mortality A",
                  "uci": "UCI Diabetes", "mimic": "MIMIC IV Demo"}[dataset]
        names = {"duration": ("Record duration", "ICU hours", 150),
                 "first_positive_hour": ("First positive label", "Zero-based hour index", 120),
                 "age": ("Age distribution", "Age or anchor age in years", None),
                 "gap_minutes": ("Intervals between charted measurements", "Elapsed minutes", 120),
                 "measured_bins": ("Hours with any measured variable", "One-hour bins", None),
                 "stay_days": ("Hospital length of stay", "Days", None),
                 "encounters_per_patient": ("Encounters per patient", "Encounters", 15),
                 "icu_los_days": ("ICU stay duration", "Days", 30),
                 "admissions_per_patient": ("Admissions per patient", "Admissions", 15)}
        for field, (title, unit, cap) in names.items():
            if field in distributions:
                hist_plot(out / f"{dataset}_{field}", f"{prefix}  {title}",
                          distributions[field], unit, PALETTE[k], cap)
        if (source / "variables.csv").exists():
            coverage_figure(out / f"{dataset}_missingness", pd.read_csv(source / "variables.csv"),
                            f"{prefix}  Variables with high missingness", PALETTE[k])
        if dataset == "uci":
            missing = pd.read_csv(source / "missingness.csv")
            missing["missing_fraction"] = (missing.unknown_or_blank + missing.literal_None) / missing.rows
            coverage_figure(out / "uci_missing_category", missing,
                            "UCI Diabetes  Missing and not-measured categories", PALETTE[k])
        if dataset == "mimic":
            missing = pd.read_csv(source / "fields.csv")
            missing = missing[missing.rows.gt(0)].copy()
            missing["missing_fraction"] = missing.missing / missing.rows
            missing["feature"] = missing["field"]
            coverage_figure(out / "mimic_field_missingness", missing,
                            "MIMIC IV Demo  Fields with high missingness", PALETTE[k])
    for dataset in ("sepsis2019", "icu2012"):
        source = run.folder(4) / dataset / "typed_embedding_pca.npz"
        if source.is_file():
            points = load_npz(source)["points"]
            scientific_plot(out / f"{dataset}_embedding", f"{dataset}  Initialized window embeddings",
                            "Principal component 1", "Principal component 2",
                            [("", points[:, 0], points[:, 1], PALETTE[1])], "scatter")
    for dataset, name in (("sepsis2019", "Sepsis 2019 A"), ("icu2012", "Mortality 2012 A"), ("uci", "UCI")):
        source = run.folder(10) / f"{dataset}_logistic" / "validation_predictions.csv"
        if not source.is_file():
            continue
        from sklearn.metrics import precision_recall_curve, roc_curve

        prediction = pd.read_csv(source)
        precision, recall, _ = precision_recall_curve(prediction.label, prediction.probability)
        false, true, _ = roc_curve(prediction.label, prediction.probability)
        scientific_plot(out / f"{dataset}_validation_pr", f"{name}  Logistic validation PR curve",
                        "Recall", "Precision", [
                            ("Logistic", recall, precision, PALETTE[0]),
                            ("Prevalence", [0, 1], [prediction.label.mean()] * 2, PALETTE[2]),
                        ])
        scientific_plot(out / f"{dataset}_validation_roc", f"{name}  Logistic validation ROC curve",
                        "False-positive rate", "True-positive rate", [
                            ("Logistic", false, true, PALETTE[1]),
                            ("Chance", [0, 1], [0, 1], PALETTE[2]),
                        ])
    for dataset, rows in records.groupby("dataset") if len(records) else ():
        if len(rows):
            test = rows[~rows.evidence.str.contains("pilot")]
            test = test.sort_values("auprc", ascending=False).head(7)
            if len(test):
                scientific_plot(out / f"{dataset}_validation_models",
                                f"{dataset}  Development validation comparison",
                                "Model and seed", "AUPRC", [
                                    ("", np.arange(len(test)), test.auprc.to_numpy(), PALETTE[0]),
                                ], "bar", test.variant + test.seed.map(lambda v: "" if pd.isna(v) else f" {int(v)}"))
    for dataset in ("sepsis2019", "icu2012"):
        directory = run.folder(3) / dataset
        if not (directory / "feature_coverage.csv").exists():
            continue
        data = pd.read_csv(directory / "feature_coverage.csv")
        train = data[data.partition.eq("train")].copy()
        train = train.sort_values("locf_values", ascending=False).head(8)
        scientific_plot(out / f"{dataset}_locf_coverage", f"{dataset}  Causal carry forward in training",
                        "Clinical variable", "Percent of feature slots carried forward", [
                            ("", np.arange(len(train)), 100 * train.locf_values / train.rows, PALETTE[3]),
                        ], "bar", train.feature.tolist())
    models = [(p, r) for p, r in completed_run_paths(run, include_pilot=True) if (p / "training_history.csv").is_file()]
    for dataset in ("icu2012", "sepsis2019"):
        scope = [(p, r) for p, r in models if r["dataset"] == dataset]
        full = [(p, r) for p, r in scope if r["evidence"] == "full development"]
        selection = full[:3] if full else scope[:2]
        if selection:
            for column, ylabel in (("validation_auprc", "Development validation AUPRC"),
                                    ("train_loss", "Training loss"), ("lr", "Learning rate")):
                series = []
                for i, (path, result) in enumerate(selection):
                    logs = pd.read_csv(path / "training_history.csv")
                    series.append((f"{result['variant']} seed {result['seed']}", logs.epoch,
                                   logs[column], PALETTE[i]))
                scientific_plot(out / f"{dataset}_{column}", f"{dataset}  {'Full' if full else 'Pilot'} training {ylabel}",
                                "Epoch", ylabel, series)
    for path, item in models:
        forecast = path / "validation_forecasts.csv"
        if not forecast.is_file():
            continue
        frame = pd.read_csv(forecast)
        feature = "HR" if frame.feature.eq("HR").any() else str(frame.feature.iloc[0])
        feature_rows = frame[(frame.feature == feature) & (frame.horizon_hours == 1)]
        if len(feature_rows):
            charge = item["dataset"]
            scientific_plot(out / f"{path.name}_forecast", f"{charge}  One hour {feature} forecast",
                            "Observed HR (beats/min)" if feature == "HR" else "Observed (source units)",
                            "Predicted measurement (source units)", [
                                ("", feature_rows.actual, feature_rows.forecast, PALETTE[4]),
                            ], "scatter")
            hist_plot(out / f"{path.name}_residual", f"{charge}  One hour {feature} forecast residuals",
                      feature_rows.forecast - feature_rows.actual, "Prediction minus observation", PALETTE[2])
    diagnosis = run.out / "development_diagnostics" / "icu2012"
    if (diagnosis / "mcar_validation.csv").exists():
        data = pd.read_csv(diagnosis / "mcar_validation.csv")
        scientific_plot(out / "icu2012_mcar", "2012 mortality  Development missingness stress",
                        "Observed measurements removed (%)", "Validation AUPRC",
                        [(f"Seed {seed}", np.r_[0, 100 * group.measured_removed_fraction],
                          np.r_[group.raw_validation_auprc.iloc[0], group.perturbed_validation_auprc], PALETTE[i])
                         for i, (seed, group) in enumerate(data.groupby("seed"))])
    if (diagnosis / "feature_sensitivity.csv").exists():
        stat = (pd.read_csv(diagnosis / "feature_sensitivity.csv")
                .groupby("feature").mean_risk_change.mean().nlargest(8))
        scientific_plot(out / "icu2012_feature_deletion", "2012 mortality  Observed feature deletion",
                        "Clinical variable", "Mean absolute risk change",
                        [("", np.arange(len(stat)), stat.to_numpy(), PALETTE[3])], "bar", stat.index.tolist())


def verified_report_tables(run, tables_path):
    records, intervals, contrasts, learning, forecasts, calibration = [], [], [], [], [], []
    dataset_labels = {"sepsis2019": "2019 sepsis", "icu2012": "2012 mortality", "uci": "UCI readmission"}
    references, candidates, neural_predictions_by_key = {}, [], {}
    for folder, item in completed_run_paths(run, include_pilot=True):
        prediction_path = folder / "validation_predictions.csv"
        if not prediction_path.is_file():
            continue
        if "artifacts" in item:
            require(file_hash(prediction_path) == item["artifacts"][prediction_path.name],
                    "Neural predictions failed manifest verification.")
        else:
            phase = int(folder.parent.name.removeprefix("phase"))
            entries = run.state["steps"][f"P{phase:02d}/{folder.name}"]["artifacts"]
            require(file_hash(prediction_path) == entries[prediction_path.name],
                    "Baseline predictions failed manifest verification.")
        prediction = pd.read_csv(prediction_path)
        metrics = classification_metrics(prediction.label, prediction.probability)
        for measure in ("auprc", "auroc", "brier"):
            require(np.isclose(item["metrics"][measure], metrics[measure], rtol=1e-8, atol=1e-10),
                    f"Stored metric disagrees with saved predictions in {folder.name}.")
        evidence = item["evidence"]
        prefix = {"run": folder.name, "dataset": item["dataset"], "variant": item["variant"],
                  "seed": item.get("seed"), "evidence": evidence}
        records.append({**prefix, "validation_patients": prediction.patient_key.nunique(),
                        **metrics, "latency_ms_per_eligible_prediction": item.get("latency_ms_per_eligible_prediction"),
                        "parameter_count": item.get("parameters")})
        if "pilot" not in evidence:
            confidence = cluster_statistics(prediction, repetitions=run.args.bootstrap_report, seed=run.args.split_seed)
            for metric in ("auprc", "auroc"):
                intervals.append({**prefix, "metric": metric, **confidence[metric],
                                  "clusters": confidence["patient_clusters"],
                                  "valid_repetitions": confidence["replicates_valid"]})
            policy = fit_validation_policy(prediction, item["dataset"])
            _, bins, scored = scores_with_policy(prediction, policy, item["dataset"])
            calibration.append({**prefix, "temperature": policy["temperature"], "threshold": policy["threshold"],
                                "raw_brier": scored["raw_brier"], "validation_brier": scored["brier"],
                                "ece": scored["ece_15_equal_width_bins"],
                                "utility": scored.get("utility"),
                                "false_alerts_per_100_hours": scored.get("false_alerts_per_100_hours"),
                                "event_sensitivity": scored.get("event_sensitivity")})
            if item["variant"] == "logistic":
                references[item["dataset"]] = prediction
                scientific_plot(tables_path.parent / "figures" / f"{item['dataset']}_reliability",
                                f"{dataset_labels[item['dataset']]}  Validation reliability",
                                "Mean calibrated risk", "Observed event frequency", [
                                    ("Logistic", bins.predicted, bins.observed, PALETTE[1]),
                                    ("Ideal", [0., 1.], [0., 1.], PALETTE[2]),
                                ])
            elif evidence == "full development":
                candidates.append((prefix, prediction))
                neural_predictions_by_key[item["dataset"], item["variant"], item["seed"]] = prediction
        if (folder / "training_history.csv").exists():
            learning.append(pd.read_csv(folder / "training_history.csv").assign(**prefix))
        if (folder / "forecast_metrics.csv").exists():
            forecasts.append(pd.read_csv(folder / "forecast_metrics.csv").assign(**prefix))
    for prefix, frame in candidates:
        dataset = prefix["dataset"]
        if dataset in references:
            contrast = cluster_statistics(frame, references[dataset],
                                          repetitions=run.args.bootstrap_report, seed=run.args.split_seed)
            contrasts.append({**prefix, "comparison": "logistic", **contrast["auprc"],
                              "clusters": contrast["patient_clusters"],
                              "valid_repetitions": contrast["replicates_valid"]})
        matched = neural_predictions_by_key.get((dataset, "static", prefix["seed"]))
        if prefix["variant"] == "adaptive" and matched is not None:
            contrast = cluster_statistics(frame, matched, repetitions=run.args.bootstrap_report,
                                          seed=run.args.split_seed)
            contrasts.append({**prefix, "comparison": "static same seed", **contrast["auprc"],
                              "clusters": contrast["patient_clusters"],
                              "valid_repetitions": contrast["replicates_valid"]})
    records = pd.DataFrame(records)
    seed_summary = []
    if len(records):
        full = records[records.evidence.eq("full development")]
        for (dataset, variant), group in full.groupby(["dataset", "variant"]):
            if group.seed.nunique() < 2:
                continue
            for metric in ("auprc", "auroc", "brier"):
                seed_summary.append({"dataset": dataset, "variant": variant, "metric": metric,
                                     "seeds": group.seed.nunique(), "mean": group[metric].mean(),
                                     "sample_sd": group[metric].std(ddof=1), "minimum": group[metric].min(),
                                     "maximum": group[metric].max()})
    manifest = read_json(run.folder(0) / "dataset_manifest.json")
    overview = []
    for name, item in manifest["cohorts"].items():
        overview.append({"dataset": name, "source_records": item.get("records", item.get("patients")),
                         "unique_patients": item.get("patients"), "positive_records": item.get("positive_records"),
                         "patient_hours": item.get("hours"), "columns_or_features": item.get("feature_count", item.get("columns")),
                         "source_state": ("Held-out outcomes reserved" if item.get("clinical_outcomes_profiled") is False
                                          else "Demo schema and joins" if name == "mimic" else "Profiled")})
    metrics = {"Source inventory": pd.DataFrame(overview), "Development metrics": records,
               "Cluster intervals": pd.DataFrame(intervals), "Seed summary": pd.DataFrame(seed_summary),
               "Paired development AP": pd.DataFrame(contrasts), "Calibration development": pd.DataFrame(calibration),
               "Epoch logs": pd.concat(learning, ignore_index=True) if learning else pd.DataFrame(),
               "Observed forecast metrics": pd.concat(forecasts, ignore_index=True) if forecasts else pd.DataFrame()}
    for tab, path in (
        ("Cohort flow", run.folder(1) / "clinical_labels/cohort_flow.csv"),
        ("Patient splits", run.folder(2) / "splits/split_counts.csv"),
        ("Sepsis raw variables", run.folder(0) / "sepsis2019_A/variables.csv"),
        ("Mortality raw variables", run.folder(0) / "icu2012_A/variables.csv"),
        ("UCI raw variables", run.folder(0) / "uci/variables.csv"),
        ("UCI missing fields", run.folder(0) / "uci/missingness.csv"),
        ("UCI categories", run.folder(0) / "uci/categories.csv"),
        ("MIMIC source tables", run.folder(0) / "mimic/tables.csv"),
        ("MIMIC field missingness", run.folder(0) / "mimic/fields.csv"),
        ("MIMIC graph joins", run.folder(4) / "mimic/entity_graph_contract.csv"),
        ("Sepsis feature coverage", run.folder(3) / "sepsis2019/feature_coverage.csv"),
        ("Mortality feature coverage", run.folder(3) / "icu2012/feature_coverage.csv"),
        ("Sepsis encoder checks", run.folder(4) / "sepsis2019/encoder_diagnostics.csv"),
        ("Mortality encoder checks", run.folder(4) / "icu2012/encoder_diagnostics.csv"),
        ("Efficiency and replay", run.folder(15) / "reproducibility/efficiency_and_metric_replay.csv"),
        ("Mortality MCAR sensitivity", run.out / "development_diagnostics/icu2012/mcar_validation.csv"),
        ("Mortality feature deletion", run.out / "development_diagnostics/icu2012/feature_sensitivity.csv"),
    ):
        if path.is_file():
            metrics[tab] = pd.read_csv(path)
    for n in range(5, 10):
        path = run.folder(n) / "module_checks/software_checks.csv"
        if path.is_file():
            metrics[f"Phase {n} software tests"] = pd.read_csv(path)
    locked = []
    for path in sorted(run.folder(14).glob("*/metrics.json")):
        row = read_json(path)
        locked.append({**{k: row[k] for k in ("dataset", "partition", "run", "variant", "seed")},
                       **{k: v for k, v in row["metrics"].items() if not isinstance(v, list)},
                       "auprc_lo": row["uncertainty"]["auprc"]["lower_95"],
                       "auprc_hi": row["uncertainty"]["auprc"]["upper_95"]})
    if locked:
        metrics["Locked results"] = pd.DataFrame(locked)
    execution = []
    full = run.state["phase_status"].get("14") == "VALIDATED"
    for n in range(17):
        raw = run.state["phase_status"].get(str(n), "NOT_STARTED")
        status = ("PASS" if n <= 4 else "PARTIAL" if not full else "PASS") if raw == "VALIDATED" else (
            "FAIL" if raw == "FAILED" else "PARTIAL" if n == 10 and len(records) else "NOT EXECUTED"
        )
        evidence = ("Observed local data or encoder validation" if n <= 4 and raw == "VALIDATED" else
                    "Synthetic software contracts only" if 5 <= n <= 9 and raw == "VALIDATED" else
                    "Development baselines and recorded neural runs" if n == 10 and len(records) else raw)
        if n == 11 and len(calibration) and raw != "VALIDATED":
            status, evidence = "PARTIAL", "Development calibration and alert metrics in this report"
        if n == 12 and "Mortality feature deletion" in metrics and raw != "VALIDATED":
            status, evidence = "PARTIAL", "Mortality validation feature deletion and graph diagnostics"
        execution.append({"phase": n, "objective": PHASE_NAMES[n], "verification": status, "evidence": evidence})
    metrics["Verification"] = pd.DataFrame(execution)
    tables_path.mkdir(parents=True, exist_ok=True)
    for name, table in metrics.items():
        write_csv(tables_path / f"{name.lower().replace(' ', '_')}.csv", table)
    return metrics


def save_workbook(path, tables):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    workbook.remove(workbook.active)
    for title, frame in tables.items():
        sheet = workbook.create_sheet(title[:31])
        if not len(frame.columns):
            sheet.append(["No verified evidence for this table"])
            continue
        sheet.append([str(name).replace("_", " ").title() for name in frame.columns])
        lengths = [len(str(col)) for col in frame.columns]
        for row in frame.itertuples(index=False, name=None):
            row = [(None if pd.isna(v) else json_value(v)) for v in row]
            sheet.append(row)
            for i, cell in enumerate(sheet[sheet.max_row]):
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    cell.data_type = "s"
                if cell.value is not None:
                    lengths[i] = max(lengths[i], len(str(cell.value)))
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="184759")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[1].height = 30
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for i, width in enumerate(lengths, 1):
            sheet.column_dimensions[get_column_letter(i)].width = min(max(width + 3, 13), 46)
    with atomic_file(path, binary=True) as stream:
        workbook.save(stream)
    with path.open("rb") as source:
        read_back = load_workbook(source, read_only=True, data_only=True)
        try:
            for title, frame in tables.items():
                require(read_back[title[:31]].max_row == len(frame) + 1 if len(frame.columns) else
                        read_back[title[:31]].max_row == 1, "Workbook row count mismatch.")
        finally:
            read_back.close()


def document_table(document, frame, empty_label="No verified results were available for this section."):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    if not len(frame):
        document.add_paragraph(empty_label)
        return
    table = document.add_table(rows=1, cols=len(frame.columns))
    table.style = "Light Shading Accent 1"
    props = table.rows[0]._tr.get_or_add_trPr()
    props.append(OxmlElement("w:tblHeader"))
    for cell, heading in zip(table.rows[0].cells, frame.columns):
        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "184759")
        cell._tc.get_or_add_tcPr().append(shading)
        r = cell.paragraphs[0].add_run(str(heading).replace("_", " ").title())
        r.font.color.rgb = RGBColor(255, 255, 255)
        r.bold = True
        r.font.size = Pt(9)
    for values in frame.itertuples(index=False, name=None):
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell, field, value in zip(row.cells, frame.columns, values):
            count_field = (field in {"seed", "phase", "positives", "clusters", "windows", "epoch", "global_step",
                                     "columns_or_features", "eligible_records", "prediction_rows", "positive_rows",
                                     "records", "rows", "patients", "dimensions", "observed_edges"} or
                           field.endswith(("_records", "_rows", "_patients", "_repetitions", "_targets", "_hours"))
                           and field not in {"false_alerts_per_100_hours"})
            if pd.isna(value):
                shown = "—"
            elif isinstance(value, (float, int)) and count_field and float(value).is_integer():
                shown = f"{int(value):,}"
            elif isinstance(value, float):
                shown = f"{value:.4f}"
            else:
                shown = str(value)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(shown)
            r.font.size = Pt(9)


def save_document(path, run, tables, figures, full):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Inches(11), Inches(8.5)
    section.left_margin = section.right_margin = Inches(.71)
    section.top_margin, section.bottom_margin = Inches(.66), Inches(.64)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    for style in ("Title", "Subtitle", "Heading 1", "Heading 2"):
        paragraph_style = document.styles[style]
        paragraph_style.font.color.rgb = RGBColor(0, 0, 0)
        for border in paragraph_style.element.iter(qn("w:pBdr")):
            border.getparent().remove(border)
    document.styles["Title"].font.size = Pt(29)
    document.add_paragraph(("ET HGT Experimental Results" if full else "ET HGT Interim Experimental Results"), "Title")
    document.add_paragraph("Clinical temporal graph learning and development validation", "Subtitle")
    document.add_heading("Executive summary", level=1)
    development = tables["Development metrics"]
    count = len(development)
    document.add_paragraph(
        f"This report includes {count} verified model and baseline runs, source audits for four datasets, "
        "patient grouping and time-alignment checks, and typed encoder diagnostics. "
        + ("The locked evaluation tables were generated from the frozen experiment roster." if full else
           "The empirical model results in this report are from development validation. The complete comparison "
           "matrix, frozen internal and external evaluation, robustness and final scientific synthesis remain pending.")
    )
    document.add_paragraph(
        "PhysioNet 2019 A supports hourly early sepsis prediction. Its original shifted label was preserved. "
        "PhysioNet 2012 A supports mortality prediction from 24 hours of observed ICU history. "
        "UCI readmission is a separate encounter-level benchmark with grouped patient splits. "
        "MIMIC IV Demo was used for entity availability and graph semantics."
    )
    document.add_heading("Source datasets and integrity", level=1)
    document_table(document, tables["Source inventory"])
    document.add_paragraph(
        "Both sets of alternate PhysioNet 2012 A and B files contain matching record identifiers and differing "
        "measurement content. The canonical root representation was used once per stay. In C, 2,403 source rows "
        "had blank variable names across 1,594 records. Those rows were excluded as unattributed measurements. "
        "The record identifiers and outcomes matched exactly. Hospital B sepsis labels were left outside development analysis."
    )
    document.add_page_break()
    document.add_heading("Existing implementation audit and design", level=1)
    document.add_paragraph(
        "The prior path wrote extracted files into the dataset directory and permitted weakly verified cache transfer. "
        "The new pipeline reads archives without editing raw inputs and checks recorded artifact digests before "
        "reusing a committed subtask. Design tests change disabled mask or age inputs and require invariant predictions. "
        "A complete prior Phase 4 checkpoint was unavailable for compatibility validation."
    )
    document.add_paragraph(
        "The encoder separates regular prediction windows from genuine observed-variable events. A historical recurrent "
        "encoder and relation-specific attention compose short and longer histories. The temporal gate controls the "
        "fusion of these representations, and the forecast gate uses model-predicted physiology. The masked "
        "regression objective uses observed future values only."
    )
    for title, tab in (("Cohorts and clinical labels", "Cohort flow"), ("Patient partition audit", "Patient splits"),
                       ("MIMIC entity availability", "MIMIC graph joins")):
        if tab in tables:
            document.add_heading(title, level=2)
            document_table(document, tables[tab])
    heading = document.add_heading("Development validation results", level=1)
    heading.paragraph_format.page_break_before = True
    document.add_paragraph(
        "AUPRC is precision-recall average precision. The listed baseline and full-cohort values use development "
        "validation. Pilot rows use intentionally small cohorts and support runtime and shape checks. "
        "Confidence intervals use patient-level resampling on the fixed validation predictions. "
        "They do not account for hyperparameter selection or replace a held-out evaluation."
    )
    if count:
        derived = development[["dataset", "variant", "seed", "evidence", "validation_patients", "positives",
                               "auprc", "auroc", "brier", "sensitivity", "specificity", "f1"]].copy()
        derived["seed"] = derived.seed.map(lambda v: "" if pd.isna(v) else str(int(v)))
        document_table(document, derived)
    document.add_heading("Seed variability", level=2)
    seeds = tables["Seed summary"].copy()
    if len(seeds):
        seeds["mean ± SD"] = seeds.apply(lambda r: f"{r['mean']:.4f} ± {r['sample_sd']:.4f}", axis=1)
        document_table(document, seeds[["dataset", "variant", "metric", "seeds", "mean ± SD", "minimum", "maximum"]])
        mortality = seeds[(seeds.dataset == "icu2012") & (seeds.metric == "auprc") & (seeds.variant == "adaptive")]
        paired = tables["Paired development AP"]
        paired = paired[(paired.dataset == "icu2012") & (paired.variant == "adaptive")] if len(paired) else paired
        if len(mortality) and len(paired) and ((paired.lower_95 <= 0) & (paired.upper_95 >= 0)).all():
            row = mortality.iloc[0]
            document.add_paragraph(
                f"Across {int(row.seeds)} full-development mortality seeds, adaptive ET-HGT had an AUPRC of "
                f"{row['mean']:.4f} ± {row.sample_sd:.4f}. Each patient-paired confidence interval against "
                "logistic regression included zero. These estimates do not establish superiority."
            )
    else:
        document_table(document, seeds)
    for title, tab, cols in (
        ("Patient cluster intervals", "Cluster intervals", ["dataset", "variant", "seed", "metric",
                                                                "estimate", "lower_95", "upper_95", "clusters", "valid_repetitions"]),
        ("Paired development comparison", "Paired development AP", ["dataset", "variant", "seed", "comparison",
                                                                        "estimate", "lower_95", "upper_95", "clusters"]),
        ("Development calibration and alert decisions", "Calibration development", ["dataset", "variant", "seed",
             "temperature", "threshold", "raw_brier", "validation_brier", "ece", "utility", "false_alerts_per_100_hours"]),
        ("Observed physiology pilot forecasts", "Observed forecast metrics", ["dataset", "variant", "seed",
             "feature", "horizon_hours", "observed_targets", "mae", "rmse", "r2"]),
    ):
        document.add_heading(title, level=2)
        table = tables[tab]
        document_table(document, table[cols] if len(table) else table)
    document.add_page_break()
    document.add_heading("Execution and statistical limitations", level=1)
    document.add_paragraph(
        "Validation metrics can benefit from checkpoint or threshold selection on the same data. "
        "Seed standard deviation describes training variation, and patient bootstrap intervals describe "
        "variation from resampling the evaluated records. External performance and clinical effectiveness are "
        "different estimands. MIMIC demo graph checks do not establish generalization."
    )
    if "Locked results" in tables:
        document.add_heading("Frozen evaluations", level=2)
        document_table(document, tables["Locked results"][["dataset", "partition", "variant", "seed",
                        "auprc", "auprc_lo", "auprc_hi", "auroc", "brier"]])
    if "Mortality MCAR sensitivity" in tables:
        document.add_heading("Development sensitivity to missing measurements", level=2)
        document.add_paragraph(
            "This stress test randomly removes recorded physiological measurements before the causal feature "
            "transformation and repeats scoring on the same validation stays. Its removal mechanism is artificial "
            "and results do not establish robustness in an external hospital."
        )
        robust = tables["Mortality MCAR sensitivity"]
        document_table(document, robust[["seed", "measured_removed_fraction", "validation_patients",
                                         "raw_validation_auprc", "perturbed_validation_auprc", "estimate",
                                         "lower_95", "upper_95"]])
    document.add_heading("Phase verification matrix", level=2)
    document_table(document, tables["Verification"])
    document.add_heading("Training log and reproducibility appendix", level=2)
    logs = tables["Epoch logs"]
    if len(logs):
        terminal = logs.groupby("run", sort=False).tail(1)
        document_table(document, terminal[["dataset", "variant", "seed", "epoch", "global_step", "train_loss",
                                           "validation_classification_log_loss", "validation_auprc", "lr"]])
    document.add_paragraph(
        "The workbook includes each recorded training epoch. Each run directory contains its exact configuration, "
        "validation predictions, checkpoint digests and training history. The pipeline log records phase acceptance "
        "and retry events. Source identifiers and row-level clinical records are excluded from this report."
    )
    images = sorted(figures.glob("*.png"))
    for start in range(0, len(images), 4):
        heading = document.add_heading("Scientific figures", level=1)
        heading.paragraph_format.page_break_before = True
        panel = document.add_table(rows=math.ceil(len(images[start:start + 4]) / 2), cols=2)
        for offset, image_path in enumerate(images[start:start + 4]):
            row, column = divmod(offset, 2)
            cell = panel.cell(row, column)
            image_paragraph = cell.paragraphs[0]
            image_paragraph.paragraph_format.keep_with_next = True
            image_paragraph.add_run().add_picture(str(image_path), width=Inches(4.55))
            caption = cell.add_paragraph(f"Figure {start + offset + 1}. {image_path.stem.replace('_', ' ')}.",
                                         "Caption")
            caption.paragraph_format.space_after = Pt(5)
    heading = document.add_heading("References", level=1)
    heading.paragraph_format.page_break_before = True
    for title, link in (
        ("PhysioNet 2019 Challenge", "https://physionet.org/content/challenge-2019/1.0.0/"),
        ("PhysioNet 2012 Challenge", "https://physionet.org/content/challenge-2012/1.0.0/"),
        ("UCI Diabetes 130 US hospitals", "https://archive.ics.uci.edu/dataset/296/"),
        ("MIMIC IV Clinical Database Demo 2.2", "https://physionet.org/content/mimic-iv-demo/2.2/"),
        ("TRANS temporal graphical representation", "https://doi.org/10.24963/ijcai.2024/637"),
        ("TRIPOD+AI reporting", "https://doi.org/10.1136/bmj-2023-078378"),
        ("PROBAST+AI bias assessment", "https://doi.org/10.1136/bmj-2024-082505"),
    ):
        document.add_paragraph(f"{title}. {link}")
    with atomic_file(path, binary=True) as stream:
        document.save(stream)
    reopened = Document(path)
    require(len(reopened.tables) > 0 and len(reopened.inline_shapes) == len(list(figures.glob("*.png"))),
            "Word structural verification failed.")


def make_report(run):
    if run.state["phase_status"].get("0") != "VALIDATED":
        raise Blocked("There are no validated source results to report.")
    full = run.state["phase_status"].get("15") == "VALIDATED"
    output = Path(run.args.report_dir).resolve() if run.args.report_dir else run.out / "reports"
    output.mkdir(parents=True, exist_ok=True)
    require(run.root is None or (output != run.root and run.root not in output.parents),
            "The report destination must be outside the dataset.")
    interim = "" if full else "_Interim"
    figures = output / "figures"
    sources = output / "report_sources.json"
    if run.args.render_artifacts:
        index = read_json(sources)
        require(index["phase_status"] == run.state["phase_status"], "Report inputs no longer match execution state.")
        tables = {}
        for title, item in index["tables"].items():
            path = output / item["file"]
            require(file_hash(path) == item["sha256"], f"Report table changed: {title}.")
            tables[title] = pd.read_csv(path) if item["has_columns"] else pd.DataFrame()
        for name, digest in index["figures"].items():
            require(file_hash(output / name) == digest, "Report figure changed.")
    else:
        tables = verified_report_tables(run, output / "tables")
        report_figures(run, figures, tables["Development metrics"])
        index = {"phase_status": run.state["phase_status"], "tables": {},
                 "figures": {f.relative_to(output).as_posix(): file_hash(f)
                             for f in sorted(figures.glob("*.png"))}}
        for title, data in tables.items():
            file = output / "tables" / f"{title.lower().replace(' ', '_')}.csv"
            index["tables"][title] = {"file": file.relative_to(output).as_posix(),
                                     "sha256": file_hash(file), "has_columns": bool(len(data.columns))}
        write_json(sources, index)
    if run.args.report_data_only:
        print(sources, flush=True)
        return {"report_sources": str(sources)}
    document = output / f"ET_HGT_{'Complete' if full else 'Interim'}_Experimental_Results_Report.docx"
    workbook = output / f"ET_HGT_All_Experimental_Results{interim}.xlsx"
    save_workbook(workbook, tables)
    save_document(document, run, tables, figures, full)
    write_json(output / "report_manifest.json", {
        "status": "full experiment report" if full else "verified interim evidence",
        "docx": {"file": document.name, "sha256": file_hash(document)},
        "xlsx": {"file": workbook.name, "sha256": file_hash(workbook)},
        "tables": len(tables), "figures_png": len(list(figures.glob("*.png"))),
        "bootstrap_repetitions": run.args.bootstrap_report,
        "phase_status": run.state["phase_status"],
    })
    print(f"{document}\n{workbook}", flush=True)
    return {"word_report": str(document), "workbook": str(workbook)}


PHASES[16] = make_report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--phase", type=int, choices=range(17))
    command.add_argument("--resume", action="store_true")
    command.add_argument("--status", action="store_true")
    command.add_argument("--report-only", action="store_true")
    command.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--start-phase", type=int, choices=range(17))
    parser.add_argument("--end-phase", type=int, choices=range(17))
    parser.add_argument("--data-root", default=os.environ.get("ET_HGT_DATA_ROOT"))
    parser.add_argument("--out", default=os.environ.get("ET_HGT_OUT", "./ET_HGT_artifacts"))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dataset", choices=("sepsis2019", "icu2012", "uci"))
    parser.add_argument("--variant", choices=(*NEURAL, "prevalence", "logistic", "last_observation", "lightgbm"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--enable-cpu-matrix", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--pilot-cap", type=int, default=48)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--checkpoint-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--beta", type=float, default=.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--report-dir")
    parser.add_argument("--bootstrap-report", type=int, default=2000)
    parser.add_argument("--explanation-records", type=int, default=96)
    parser.add_argument("--report-data-only", action="store_true")
    parser.add_argument("--render-artifacts", action="store_true")
    args = parser.parse_args()
    if (args.start_phase is not None or args.end_phase is not None) and (
            args.phase is not None or args.status or args.report_only or args.diagnostics_only):
        parser.error("Phase-range options require default execution or --resume.")
    if args.start_phase is not None and args.end_phase is not None and args.start_phase > args.end_phase:
        parser.error("Phase start exceeds phase end.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if min(args.batch, args.epochs, args.checkpoint_steps, args.patience) < 1 or args.pilot_cap < 4:
        parser.error("Positive batch, epoch, patience and checkpoint settings and a pilot cap of at least four are required.")
    if args.width < 8 or args.width % 4 or args.lr <= 0 or args.beta < 0 or args.weight_decay < 0:
        parser.error("Invalid model width, optimizer or objective settings.")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or args.split_seed < 0:
        parser.error("Training seeds must be unique and non-negative.")
    if args.bootstrap_report < 1 or args.explanation_records < 4:
        parser.error("Positive bootstrap count and at least four explanation records are required.")
    if (args.report_data_only or args.render_artifacts) and not args.report_only:
        parser.error("Report build mode options require --report-only.")
    if args.report_data_only and args.render_artifacts:
        parser.error("Choose one report build mode.")
    return args


def main():
    args = parse_args()
    if args.status:
        run = Run(args)
        print(json.dumps(run.state, indent=2))
        return 0
    if args.report_only:
        make_report(Run(args))
        return 0
    if torch is None:
        raise Blocked("This Python environment needs PyTorch for phase execution.")
    if args.diagnostics_only:
        development_diagnostics(Run(args))
        return 0
    with exclusive_run(Path(args.out).resolve()):
        run = Run(args)
        pending = [int(i) for i, value in run.state["phase_status"].items() if value != "VALIDATED"]
        if args.resume and not pending:
            return 0
        start = args.phase if args.phase is not None else args.start_phase
        if start is None:
            start = min(pending) if args.resume else 0
        stop = args.phase if args.phase is not None else args.end_phase
        for phase in range(start, (stop if stop is not None else 16) + 1):
            run.run_phase(phase)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Blocked as exc:
        sys.exit(f"BLOCKED: {exc}")
