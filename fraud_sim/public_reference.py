"""No-upload external fidelity benchmarks with explicit provenance and gates."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from fraud_sim.fidelity import (
    compare_transaction_data, distribution_distances, standardize_transactions,
)
from fraud_detection.run_registry import sha256_file


REFERENCE_DIR = Path(__file__).resolve().parent / "reference_data"
REFERENCE_PATH = REFERENCE_DIR / "openml_creditcard_1597.parquet"
BANKSIM_PROFILE_PATH = REFERENCE_DIR / "banksim_profile.json"
REFERENCE_METADATA = {
    "label": "Public external reference — ULB/Worldline credit-card transactions",
    "openml_dataset_id": 1597,
    "source_url": "https://www.openml.org/api/v1/json/data/1597",
    "download_url": "https://data.openml.org/datasets/0000/1597/dataset_1597.pq",
    "paper_url": "https://di.ulb.ac.be/map/adalpozz/pdf/FraudDetectionPaper_8.pdf",
    "creators": ["Andrea Dal Pozzolo", "Olivier Caelen", "Gianluca Bontempi"],
    "collection": "284,807 real credit-card transactions over two days in September 2013",
    "license_or_access_terms": "Public (as recorded by OpenML dataset 1597)",
    "limitations": [
        "Only elapsed time, amount and fraud label are externally comparable; PCA fields are excluded.",
        "Payment rail, customer, merchant, device, status and campaign fields are unavailable.",
        "The reference is historical European card traffic and is not a certification of every simulated rail.",
        "The simulator intentionally uses a higher fraud rate for red-team stress testing.",
    ],
}

# Every supported distribution has a predeclared ceiling for all three distance
# families. Normalized Wasserstein is dimensionless (see fidelity.py), avoiding
# invalid comparisons between dollars, seconds and entity frequencies.
ULB_DISTANCE_GATES = {
    "amount_overall": {
        "ks_statistic": .35, "normalized_wasserstein_distance": .75,
        "jensen_shannon_divergence": .20,
    },
    "hour_of_day": {
        "ks_statistic": .25, "normalized_wasserstein_distance": .50,
        "jensen_shannon_divergence": .10,
    },
    "fraud_rate": {
        "ks_statistic": .06, "normalized_wasserstein_distance": .06,
        "jensen_shannon_divergence": .06,
    },
}
BANKSIM_DISTANCE_GATES = {
    "customer_transaction_frequency": {
        "ks_statistic": .45, "normalized_wasserstein_distance": 1.50,
        "jensen_shannon_divergence": .30,
    },
    "merchant_concentration": {
        "ks_statistic": .50, "normalized_wasserstein_distance": 4.00,
        "jensen_shannon_divergence": .40,
    },
    "customer_interarrival_seconds": {
        "ks_statistic": .50, "normalized_wasserstein_distance": 2.00,
        "jensen_shannon_divergence": .30,
    },
    "receiver_account_reuse_frequency": {
        "ks_statistic": .50, "normalized_wasserstein_distance": 2.00,
        "jensen_shannon_divergence": .40,
    },
}


def load_public_reference() -> pd.DataFrame:
    if not REFERENCE_PATH.is_file():
        raise FileNotFoundError(f"Bundled public reference is missing: {REFERENCE_PATH}")
    return pd.read_parquet(REFERENCE_PATH, columns=["Time", "Amount", "Class"])


def load_banksim_profile() -> dict:
    if not BANKSIM_PROFILE_PATH.is_file():
        raise FileNotFoundError(f"Bundled BankSim profile is missing: {BANKSIM_PROFILE_PATH}")
    return json.loads(BANKSIM_PROFILE_PATH.read_text(encoding="utf-8"))


def _gate_rows(records: list[dict], declared: dict) -> dict:
    indexed = {row["dimension"]: row for row in records}
    results = {}
    for dimension, limits in declared.items():
        row = indexed.get(dimension, {})
        checks = {
            metric: bool(
                row.get("available") and row.get(metric) is not None
                and np.isfinite(float(row[metric])) and float(row[metric]) <= maximum
            )
            for metric, maximum in limits.items()
        }
        results[dimension] = {
            "passed": all(checks.values()), "checks": checks, "limits": limits,
        }
    return results


def _ulb_report(simulated_std: pd.DataFrame) -> dict:
    reference_raw = load_public_reference()
    reference_std = standardize_transactions(reference_raw, "ulb_creditcard")
    card_rails = {"CARD_CNP", "CARD_CP", "CARD_PRESENT"}
    simulated_card = simulated_std[
        simulated_std["payment_rail"].astype("string").isin(card_rails)
    ].copy()
    table = compare_transaction_data(simulated_card, reference_std)
    weekday = table["dimension"].eq("weekday")
    table.loc[weekday, "available"] = False
    table.loc[weekday, "reason"] = (
        "ULB provides elapsed seconds over two days; calendar weekday is unavailable"
    )
    for column in (
        "ks_statistic", "ks_pvalue", "wasserstein_distance",
        "normalized_wasserstein_distance", "wasserstein_reference_scale",
        "jensen_shannon_divergence",
    ):
        table.loc[weekday, column] = float("nan")
    records = json.loads(table.to_json(orient="records"))
    gates = _gate_rows(records, ULB_DISTANCE_GATES)
    return {
        "reference": {
            **REFERENCE_METADATA,
            "reference_type": "external_real_card_reference",
            "bundled_path": str(REFERENCE_PATH.relative_to(REFERENCE_PATH.parents[2])),
            "bundled_sha256": sha256_file(REFERENCE_PATH),
            "rows": int(len(reference_raw)),
            "fraud_rows": int(pd.to_numeric(reference_raw["Class"]).sum()),
        },
        "comparison_cohort": {
            "description": "all simulated card transactions versus ULB card transactions",
            "simulated_card_rows": int(len(simulated_card)),
            "included_simulated_rails": sorted(card_rails),
            "purpose": "card amount/time sanity check and production base-rate context",
        },
        "distance_gates": gates,
        "passed": all(item["passed"] for item in gates.values()),
        "available_dimensions": [row["dimension"] for row in records if row["available"]],
        "unavailable_dimensions": [row["dimension"] for row in records if not row["available"]],
        "distances": records,
    }


def _group_frequency(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame.dropna(subset=[column]).groupby(column).size().to_numpy(float)


def _lorenz_curve(frequencies, points: int = 1_001) -> np.ndarray:
    values = np.sort(np.asarray(frequencies, dtype=float))
    if not len(values) or values.sum() <= 0:
        return np.array([])
    cumulative = np.concatenate([[0.0], np.cumsum(values) / values.sum()])
    population = np.linspace(0, 1, len(cumulative))
    return np.interp(np.linspace(0, 1, points), population, cumulative)


def _banksim_report(simulated_std: pd.DataFrame) -> dict:
    profile = load_banksim_profile()
    legitimate = simulated_std.loc[simulated_std["is_fraud"].eq(False)].copy()
    receiver_frequency = _group_frequency(legitimate, "receiver_id")
    timestamps = legitimate["timestamp"].dropna()
    observation_days = max(
        1.0, float(np.ceil((timestamps.max() - timestamps.min()).total_seconds() / 86_400))
    ) if len(timestamps) else 1.0
    ordered = legitimate.dropna(subset=["sender_id", "timestamp"]).sort_values(
        ["sender_id", "timestamp"], kind="stable"
    )
    # BankSim exposes integer-day event time. Quantize the simulated interval to
    # the same resolution instead of inventing sub-day precision in the reference.
    interarrival = np.floor(
        ordered.groupby("sender_id")["timestamp"].diff().dt.total_seconds().dropna()
        / 86_400
    ) * 86_400
    simulated = {
        "customer_transaction_frequency": (
            _group_frequency(legitimate, "sender_id") / observation_days
        ),
        "merchant_concentration": _lorenz_curve(receiver_frequency),
        "customer_interarrival_seconds": interarrival,
        "receiver_account_reuse_frequency": (
            _group_frequency(legitimate, "receiver_account") / observation_days
        ),
    }
    samples = profile["legitimate_distribution_samples"]
    reference = {
        "customer_transaction_frequency": samples["customer_transaction_frequency_per_day"],
        "merchant_concentration": samples["merchant_concentration_lorenz_curve"],
        "customer_interarrival_seconds": samples["customer_interarrival_seconds"],
        "receiver_account_reuse_frequency": samples["receiver_account_reuse_frequency_per_day"],
    }
    records = []
    for dimension in BANKSIM_DISTANCE_GATES:
        sim_values = simulated[dimension]
        ref_values = reference[dimension]
        transform = "identity"
        smoothing = 0.0
        if dimension in {
            "customer_transaction_frequency", "receiver_account_reuse_frequency"
        }:
            smoothing = 1.0
        if dimension == "receiver_account_reuse_frequency":
            # Reuse frequency is heavy-tailed in both systems; log1p preserves
            # ranks/KS while making Wasserstein scale interpretable.
            sim_values = np.log1p(sim_values)
            ref_values = np.log1p(ref_values)
            transform = "log1p(events_per_day)"
        distances = distribution_distances(
            sim_values, ref_values, histogram_smoothing_sigma=smoothing
        )
        records.append({
            "dimension": dimension, "available": distances is not None,
            "reason": "" if distances is not None else "insufficient comparable data",
            "comparison_transform": transform,
            **(distances or {}),
        })
    gates = _gate_rows(records, BANKSIM_DISTANCE_GATES)
    return {
        "reference": {
            **{key: value for key, value in profile.items()
               if key not in {"legitimate_distribution_samples"}},
            "bundled_profile_path": str(
                BANKSIM_PROFILE_PATH.relative_to(BANKSIM_PROFILE_PATH.parents[2])
            ),
            "bundled_profile_sha256": sha256_file(BANKSIM_PROFILE_PATH),
        },
        "comparison_cohort": {
            "description": "simulated legitimate traffic versus BankSim legitimate profile",
            "simulated_legitimate_rows": int(len(legitimate)),
            "simulated_observation_days": observation_days,
            "reference_observation_days": profile["observation_days"],
            "purpose": "customer frequency, beneficiary reuse, merchant concentration and inter-arrival structure",
        },
        "profile_method": (
            "Distances use deterministic empirical-quantile samples; raw BankSim rows and identifiers "
            "are not redistributed. Frequency rates are normalized by observation days; receiver "
            "reuse uses log1p; JS frequency histograms use declared sigma=1 smoothing to avoid "
            "30-day versus 180-day bin-resolution artifacts. P-values are descriptive only."
        ),
        "distance_gates": gates,
        "passed": all(item["passed"] for item in gates.values()),
        "available_dimensions": [row["dimension"] for row in records if row["available"]],
        "unavailable_dimensions": [row["dimension"] for row in records if not row["available"]],
        "distances": records,
    }


def build_external_fidelity_report(simulated: pd.DataFrame) -> dict:
    simulated_std = standardize_transactions(simulated, "native")
    parse_audit = dict(simulated_std.attrs.get("timestamp_parse_audit", {}))
    if not parse_audit.get("passed", False):
        raise ValueError(
            "synthetic timestamp parse coverage is below 99.99%: "
            f"{parse_audit.get('coverage', 0):.4%}"
        )
    ulb = _ulb_report(simulated_std)
    banksim = _banksim_report(simulated_std)
    available = sorted(set(ulb["available_dimensions"] + banksim["available_dimensions"]))
    unavailable = sorted(
        set(ulb["unavailable_dimensions"] + banksim["unavailable_dimensions"]) - set(available)
    )
    # Top-level ULB keys are retained for dashboard and older artifact readers.
    return {
        "schema_version": 2,
        "comparison_type": "multi_reference_external_fidelity",
        "claim": "limited external benchmarks, not out-of-network production certification",
        "simulation_cohorts": {
            "production_like_legitimate_traffic": "is_fraud=false rows used for BankSim structural comparisons",
            "production_base_rate_context": "ULB fraud prevalence is reported separately from benchmark precision",
            "red_team_stress_benchmark": "fraud is intentionally oversampled for detector stress testing",
        },
        "simulated_rows": int(len(simulated)),
        "timestamp_parse_audit": parse_audit,
        "references": {"ulb": ulb, "banksim": banksim},
        "passed": bool(ulb["passed"] and banksim["passed"]),
        "available_dimensions": available,
        "unavailable_dimensions": unavailable,
        "reference": ulb["reference"],
        "comparison_cohort": ulb["comparison_cohort"],
        "distance_gates": ulb["distance_gates"],
        "distances": ulb["distances"],
    }
