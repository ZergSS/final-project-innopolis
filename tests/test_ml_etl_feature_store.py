"""Unit-тесты для ML-ядра, ETL-пайплайна и Feature Store."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from etl.clean import clean_dataframe, export_clean_csv, run_clean_pipeline
from etl.feature_pipeline import build_features_df
from etl.load_raw import COLUMN_RENAME_MAP
from feature_store.online import (
    AsyncOnlineFeatureStore,
    FeatureStoreConfig,
    OnlineFeatureStore,
)
from feature_store.scraper import fetch_and_enrich_specs, parse_specs_from_html
from ml.baseline import (
    FEATURE_COLS,
    load_prepared_frame,
    load_prepared_split,
    run_baselines,
)
from ml.download_data import canonical_sha256, validate_dataset
from ml.evaluate import (
    analyze_prediction_errors,
    compute_classification_metrics,
    evaluate_binary_classifier,
    metric_confidence_intervals,
)
from ml.experiments import (
    get_candidate_models,
    select_shortlist,
    select_tuning_winner,
    select_validation_threshold,
)
from ml.features import BenchmarkFeatureBuilder
from ml.inference import InferenceService
from ml.train import (
    _aggregate_cv_results,
    fold_meets_br_criteria,
    load_training_dataset,
    select_business_threshold,
    stratified_cv_splits,
)


def test_five_fold_cv_tests_each_positive_exactly_once() -> None:
    labels = np.array([0] * 95 + [1] * 5)

    splits = stratified_cv_splits(labels, seed=3)
    test_appearances = np.zeros(len(labels), dtype=np.int64)
    for _, test_indices in splits:
        test_appearances[test_indices] += 1

    assert len(splits) == 5
    assert np.all(test_appearances == 1)
    assert sum(labels[test_indices].sum() for _, test_indices in splits) == 5


def test_br_criteria_use_point_recall_and_fpr_together() -> None:
    assert fold_meets_br_criteria(recall=0.85, fpr=0.1499)
    assert not fold_meets_br_criteria(recall=0.8499, fpr=0.10)
    assert not fold_meets_br_criteria(recall=0.90, fpr=0.15)


def test_cv_acceptance_gate_applies_br_thresholds() -> None:
    def fold(recall: float, fpr: float) -> dict[str, Any]:
        return {
            "metrics": {"recall": recall, "fpr": fpr},
            "br_compliant": fold_meets_br_criteria(recall, fpr),
        }

    def result(recalls: list[float], fprs: list[float]) -> dict[str, Any]:
        return {
            "seed": 0,
            "training_config": {},
            "summary": {
                "pr_auc": {"mean": 0.6},
                "recall": {"mean": float(np.mean(recalls)), "min": float(np.min(recalls))},
                "fpr": {"mean": float(np.mean(fprs))},
            },
            "folds": [fold(r, f) for r, f in zip(recalls, fprs, strict=True)],
        }

    passing = result([0.90, 0.88, 0.86, 0.85, 0.84], [0.10, 0.12, 0.14, 0.11, 0.13])
    assert _aggregate_cv_results([passing], "snapshot")["acceptance_gate"]["passed"]

    # Среднее >= 0.85, но один фолд ниже 0.80: gate не пройден.
    low_fold = result([0.95, 0.94, 0.93, 0.92, 0.79], [0.10, 0.12, 0.14, 0.11, 0.13])
    assert not _aggregate_cv_results([low_fold], "snapshot")["acceptance_gate"]["passed"]

    # Среднее >= 0.85, все recall >= 0.80, но FPR одного фолда нарушает BR-2.
    high_fpr = result([0.92, 0.91, 0.90, 0.89, 0.88], [0.10, 0.12, 0.16, 0.11, 0.13])
    assert not _aggregate_cv_results([high_fpr], "snapshot")["acceptance_gate"]["passed"]

    # Низкий средний Recall при корректном FPR: gate не пройден.
    low_mean = result([0.84, 0.83, 0.82, 0.81, 0.80], [0.10, 0.12, 0.14, 0.11, 0.13])
    assert not _aggregate_cv_results([low_mean], "snapshot")["acceptance_gate"]["passed"]


def test_metric_confidence_intervals_use_requested_bootstrap_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.3, 0.7, 0.9])
    metrics = compute_classification_metrics(y_true, y_proba, threshold=0.5)
    observed_seeds: list[int] = []

    def fake_bootstrap(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
        seed: int = 42,
    ) -> dict[str, dict[str, float]]:
        observed_seeds.append(seed)
        return {}

    monkeypatch.setattr("ml.evaluate.bootstrap_auc_intervals", fake_bootstrap)
    metric_confidence_intervals(
        metrics,
        y_true=y_true,
        y_proba=y_proba,
        bootstrap_seed=13,
    )

    assert observed_seeds == [13]


def test_dataset_validation_rejects_modified_snapshot(
    synthetic_ai4i_csv: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.read_csv(synthetic_ai4i_csv)
    monkeypatch.setattr("ml.download_data.EXPECTED_ROWS", len(frame))
    monkeypatch.setattr(
        "ml.download_data.EXPECTED_FAILURE_RATE",
        float(frame["Machine failure"].mean()),
    )
    monkeypatch.setattr(
        "ml.download_data.EXPECTED_SHA256",
        canonical_sha256(frame),
    )

    validate_dataset(frame)

    modified = frame.copy()
    modified.loc[0, "Torque [Nm]"] += 0.1
    with pytest.raises(ValueError, match="SHA-256"):
        validate_dataset(modified)


def test_etl_clean_and_feature_pipeline_no_leakage(synthetic_ai4i_csv: Path) -> None:
    """Проверяет фильтрацию дубликатов/выбросов и отсутствие подтипов отказа в признаках."""
    raw_df = pd.read_csv(synthetic_ai4i_csv).rename(columns=COLUMN_RENAME_MAP)

    # Добавляем дубликат UDI и запись с нефизичной температурой
    dirty_df = pd.concat([raw_df, raw_df.iloc[:2]], ignore_index=True)
    dirty_df.loc[len(dirty_df)] = dirty_df.iloc[0]
    dirty_df.loc[len(dirty_df) - 1, "udi"] = 999999
    dirty_df.loc[len(dirty_df) - 1, "air_temperature_k"] = 999.0

    cleaned = clean_dataframe(dirty_df)
    assert len(cleaned) == len(raw_df)
    assert cleaned["udi"].nunique() == len(raw_df)

    base_features = build_features_df(cleaned, include_enriched=False)
    enriched_features = build_features_df(cleaned, include_enriched=True)

    forbidden_cols = {"twf", "hdf", "pwf", "osf", "rnf"}
    assert forbidden_cols.isdisjoint(base_features.columns)
    assert forbidden_cols.isdisjoint(enriched_features.columns)
    assert "mechanical_power_w" in enriched_features.columns
    assert "wear_rate_norm" in enriched_features.columns


def test_clean_pipeline_exports_fixed_processed_csv(
    synthetic_ai4i_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import etl.clean as clean_module

    raw_df = pd.read_csv(synthetic_ai4i_csv).rename(columns=COLUMN_RENAME_MAP)
    dirty_df = pd.concat(
        [raw_df, raw_df.iloc[[0]], raw_df.iloc[[1]]],
        ignore_index=True,
    )
    dirty_df.loc[len(dirty_df) - 1, "udi"] = 999999
    dirty_df.loc[len(dirty_df) - 1, "air_temperature_k"] = 999.0

    monkeypatch.setattr(clean_module, "create_engine", lambda *args, **kwargs: object())
    monkeypatch.setattr(clean_module.pd, "read_sql", lambda *args, **kwargs: dirty_df)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="Сначала запустите"):
        load_training_dataset()

    cleaned = run_clean_pipeline(db_url="postgresql://test")
    export_path = tmp_path / "data" / "processed" / "clean.csv"
    training_df = load_training_dataset()

    assert export_path.is_file()
    exported = pd.read_csv(export_path)
    assert len(exported) == len(raw_df)
    assert len(training_df) == len(cleaned)
    assert len(training_df) == len(exported)
    assert exported["udi"].is_unique
    assert exported["air_temperature_k"].between(280.0, 330.0).all()
    assert list(exported.columns) == list(cleaned.columns)


def test_export_clean_csv_and_production_compatible_baseline_split(
    synthetic_ai4i_csv: Path,
    tmp_path: Path,
) -> None:
    clean_path = tmp_path / "processed" / "clean.csv"
    cleaned = export_clean_csv(synthetic_ai4i_csv, clean_path)
    loaded = load_prepared_frame(clean_path)

    X_train, X_val, X_test, _, _, _, test_meta = load_prepared_split(clean_path)

    assert clean_path.is_file()
    assert len(loaded) == len(cleaned) == len(pd.read_csv(synthetic_ai4i_csv))
    assert len(X_train) == int(len(cleaned) * 0.64)
    assert len(X_val) == int(len(cleaned) * 0.16)
    assert len(X_test) == int(len(cleaned) * 0.20)
    assert X_train.columns.tolist() == FEATURE_COLS
    assert X_test["temp_delta_k"].tolist() == (
        test_meta["process_temperature_k"] - test_meta["air_temperature_k"]
    ).tolist()
    assert np.allclose(
        X_test["mechanical_power_w"],
        test_meta["torque_nm"]
        * test_meta["rotational_speed_rpm"]
        * 2.0
        * np.pi
        / 60.0,
    )

    from sklearn.model_selection import train_test_split

    labels = cleaned["machine_failure"].to_numpy()
    _, expected_test_indices = train_test_split(
        np.arange(len(cleaned)),
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    assert test_meta["udi"].tolist() == cleaned.iloc[expected_test_indices]["udi"].tolist()


def test_error_analysis_uses_unrounded_probabilities_for_tiny_threshold() -> None:
    """Разбор ошибок не теряет предсказания при пороге меньше 1e-4."""
    meta = pd.DataFrame({"type": ["L", "M", "H"]})
    y_true = np.array([1, 0, 0])
    y_proba = np.array([1e-6, 3e-5, 1e-7])

    report = analyze_prediction_errors(meta, y_true, y_proba, threshold=2.5e-5)

    assert report["false_negatives_count"] == 1
    assert report["false_positives_count"] == 1


def test_metrics_preserve_tiny_threshold_without_rounding() -> None:
    """Метрики хранят рабочий порог как есть, а не 0.0 после округления."""
    y_true = np.array([1, 0, 0])
    y_proba = np.array([1e-6, 3e-5, 1e-7])

    metrics = compute_classification_metrics(y_true, y_proba, threshold=2.5e-5)

    assert metrics.threshold == 2.5e-5
    assert (metrics.tp, metrics.fn, metrics.fp, metrics.tn) == (0, 1, 1, 1)


def test_business_threshold_and_error_analysis(
    synthetic_ai4i_csv: Path,
    trained_artifacts: dict[str, Any],
) -> None:
    """Проверяет подбор порога по BR-1/BR-2, графики оценки и разбор ошибок."""
    assert trained_artifacts["metadata"]["dataset_rows"] == len(
        pd.read_csv(synthetic_ai4i_csv)
    )

    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.85, 0.72, 0.78, 0.90, 0.65])

    thr, summary = select_business_threshold(y_true, y_proba, min_recall=0.75, max_fpr=0.15)
    assert summary["fpr"] < 0.15
    assert 0.05 <= thr <= 0.95

    _, _, _, _, _, y_test, test_meta = load_prepared_split(
        csv_path=synthetic_ai4i_csv
    )
    service = InferenceService(
        model_path=trained_artifacts["model_path"],
        transformer_path=trained_artifacts["transformer_path"],
        metadata_path=trained_artifacts["metadata_path"],
        device="cpu",
    )

    probas = np.array(
        [
            service.predict_single(
                machine_type=row["type"],
                air_temperature_k=row["air_temperature_k"],
                process_temperature_k=row["process_temperature_k"],
                rotational_speed_rpm=int(row["rotational_speed_rpm"]),
                torque_nm=row["torque_nm"],
                tool_wear_min=int(row["tool_wear_min"]),
            )["failure_probability"]
            for _, row in test_meta.iterrows()
        ]
    )

    plots_dir = trained_artifacts["model_path"].parent / "eval_plots"
    eval_res = evaluate_binary_classifier(
        y_true=y_test.to_numpy(),
        y_proba=probas,
        threshold=0.70,
        test_meta=test_meta,
        output_dir=plots_dir,
    )
    assert Path(eval_res["plots"]["roc_curve"]).exists()
    assert Path(eval_res["plots"]["confusion_matrix"]).exists()

    err_analysis = analyze_prediction_errors(test_meta, y_test.to_numpy(), probas, threshold=0.70)
    assert "fn_breakdown_by_failure_mode" in err_analysis
    assert "TWF" in err_analysis["fn_breakdown_by_failure_mode"]


def test_sklearn_backend_serves_metadata_threshold(
    synthetic_ai4i_csv: Path,
    tmp_path: Path,
) -> None:
    """Сервис обслуживает sklearn-артефакты v1 и применяет порог из metadata."""
    X_train, _, _, y_train, _, _, test_meta = load_prepared_split(
        csv_path=synthetic_ai4i_csv
    )
    builder = BenchmarkFeatureBuilder()
    model = HistGradientBoostingClassifier(random_state=42, max_iter=60)
    model.fit(X_train.to_numpy(dtype=np.float64), y_train)

    model_path = tmp_path / "model_v1.joblib"
    transformer_path = tmp_path / "transformer_v1.joblib"
    metadata_path = tmp_path / "metadata_v1.json"
    joblib.dump(model, model_path)
    joblib.dump(builder, transformer_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "v1",
                "backend": "sklearn",
                "threshold": 0.4,
                "warning_ratio": 0.5,
                "input_dim": len(FEATURE_COLS),
                "features": FEATURE_COLS,
            }
        ),
        encoding="utf-8",
    )

    service = InferenceService(
        model_path=model_path,
        transformer_path=transformer_path,
        metadata_path=metadata_path,
    )
    assert service.backend == "sklearn"
    assert service.threshold == pytest.approx(0.4)

    row = test_meta.iloc[0]
    prediction = service.predict_single(
        machine_type=row["type"],
        air_temperature_k=row["air_temperature_k"],
        process_temperature_k=row["process_temperature_k"],
        rotational_speed_rpm=int(row["rotational_speed_rpm"]),
        torque_nm=row["torque_nm"],
        tool_wear_min=int(row["tool_wear_min"]),
    )
    expected = float(
        model.predict_proba(builder.transform(test_meta.iloc[[0]]))[0, 1]
    )
    assert prediction["failure_probability"] == pytest.approx(expected, abs=1e-12)
    assert prediction["predicted_failure"] == int(expected >= 0.4)
    assert prediction["model_version"] == "v1"


def test_br3_single_request_latency_under_limit(
    synthetic_ai4i_csv: Path,
    tmp_path: Path,
) -> None:
    """Одиночный инференс вместе с препроцессингом укладывается в BR-3 (< 50 мс)."""
    X_train, _, _, y_train, _, _, test_meta = load_prepared_split(
        csv_path=synthetic_ai4i_csv
    )
    builder = BenchmarkFeatureBuilder()
    model = HistGradientBoostingClassifier(random_state=42, max_iter=60)
    model.fit(X_train.to_numpy(dtype=np.float64), y_train)

    model_path = tmp_path / "model_v1.joblib"
    transformer_path = tmp_path / "transformer_v1.joblib"
    metadata_path = tmp_path / "metadata_v1.json"
    joblib.dump(model, model_path)
    joblib.dump(builder, transformer_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "v1",
                "backend": "sklearn",
                "threshold": 0.4,
                "warning_ratio": 0.5,
                "input_dim": len(FEATURE_COLS),
                "features": FEATURE_COLS,
            }
        ),
        encoding="utf-8",
    )

    service = InferenceService(
        model_path=model_path,
        transformer_path=transformer_path,
        metadata_path=metadata_path,
    )
    row = test_meta.iloc[0]
    request = {
        "machine_type": row["type"],
        "air_temperature_k": row["air_temperature_k"],
        "process_temperature_k": row["process_temperature_k"],
        "rotational_speed_rpm": int(row["rotational_speed_rpm"]),
        "torque_nm": row["torque_nm"],
        "tool_wear_min": int(row["tool_wear_min"]),
    }

    for _ in range(5):
        service.predict_single(**request)

    latencies_ms = []
    for _ in range(50):
        started = time.perf_counter()
        service.predict_single(**request)
        latencies_ms.append((time.perf_counter() - started) * 1000)

    assert float(np.median(latencies_ms)) < 50.0


def test_baselines_and_experiments_pipeline(
    synthetic_ai4i_csv: Path,
    tmp_path: Path,
) -> None:
    """Checks the seven-family screening output and predeclared shortlist."""
    baseline_out = tmp_path / "baseline.json"
    results = run_baselines(
        csv_path=synthetic_ai4i_csv,
        output_path=baseline_out,
        n_splits=2,
    )
    assert len(results) == 7
    assert baseline_out.exists()
    assert {row["algorithm"] for row in results} == set(get_candidate_models())
    assert all("cv_pr_auc_mean" in row for row in results)
    assert all("fit_time_mean_seconds" in row for row in results)
    assert select_shortlist(pd.DataFrame(results))["shortlisted"].any()
    report = json.loads(baseline_out.read_text(encoding="utf-8"))
    assert report["protocol"]["train_rows"] == int(
        len(pd.read_csv(synthetic_ai4i_csv)) * 0.64
    )
    assert report["protocol"]["runtime_versions"]["scikit-learn"]
    assert set(report["protocol"]["model_parameters"]) == set(get_candidate_models())
    assert report["protocol"]["fit_parameters"]["TabNet"]["max_epochs"] == 50


def test_tuning_winner_uses_cv_score_and_stable_tie_break() -> None:
    winner = select_tuning_winner(
        [
            {"algorithm": "RandomForest", "cv_pr_auc_mean": 0.9},
            {"algorithm": "HistGradientBoosting", "cv_pr_auc_mean": 0.9},
            {"algorithm": "LightGBM", "cv_pr_auc_mean": 0.89},
        ]
    )

    assert winner["algorithm"] == "HistGradientBoosting"


def test_validation_threshold_maximizes_recall_then_raises_threshold() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.8])

    threshold, metrics = select_validation_threshold(
        y_true,
        y_proba,
        max_fpr=0.25,
    )

    assert threshold == 0.7
    assert metrics["recall"] == 1.0
    assert metrics["fpr"] == 0.0


def test_online_feature_store_and_web_scraper() -> None:
    """Проверяет OnlineFeatureStore (через in-memory mock Redis) и парсер справочника."""

    class _FakeRedis:
        def __init__(self) -> None:
            self.storage: dict[str, str] = {}

        def ping(self) -> bool:
            return True

        def setex(self, name: str, time: int, value: str) -> None:
            self.storage[name] = value

        def set(self, name: str, value: str) -> None:
            self.storage[name] = value

        def get(self, name: str) -> str | None:
            return self.storage.get(name)

        def mget(self, keys: list[str]) -> list[str | None]:
            return [self.storage.get(k) for k in keys]

        def pipeline(self, transaction: bool = False) -> _FakeRedis:
            return self

        def execute(self) -> list[bool]:
            return [True]

    fake_redis = _FakeRedis()
    store = OnlineFeatureStore(
        config=FeatureStoreConfig(key_prefix="test:ai4i"),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )
    assert store.health_check() is True

    store.put_entity_features("L47181", {"torque_nm": 42.8, "tool_wear_min": 108})
    loaded = store.get_entity_features("L47181")
    assert loaded is not None and loaded["torque_nm"] == pytest.approx(42.8)

    batch = store.get_batch_features(["L47181", "MISSING"])
    assert list(batch.keys()) == ["L47181"]

    specs = asyncio.run(fetch_and_enrich_specs(source_url=None, store=store))
    assert set(specs.keys()) == {"L", "M", "H"}
    assert store.get_machine_spec("H")["max_tool_wear_min"] == 240  # type: ignore[index]
    
    with pytest.raises(ValueError, match="не найдена таблица"):
            parse_specs_from_html("<table><tr><th>machine_type</th></tr></table>")


@pytest.mark.asyncio
async def test_async_online_feature_store_uses_async_redis_client() -> None:
    class _FakeAsyncRedis:
        def __init__(self) -> None:
            self.storage: dict[str, str] = {}
            self.closed = False

        async def ping(self) -> bool:
            return True

        async def setex(self, name: str, time: int, value: str) -> None:
            self.storage[name] = value

        async def get(self, name: str) -> str | None:
            return self.storage.get(name)

        async def aclose(self) -> None:
            self.closed = True

    client = _FakeAsyncRedis()
    store = AsyncOnlineFeatureStore(
        config=FeatureStoreConfig(key_prefix="test:ai4i"),
        redis_client=client,  # type: ignore[arg-type]
    )

    assert await store.health_check() is True
    await store.put_entity_features(" L47181 ", {"torque_nm": 42.8})
    assert await store.get_entity_features("L47181") == {"torque_nm": 42.8}
    assert await store.get_entity_features("MISSING") is None

    await store.aclose()
    assert client.closed is True