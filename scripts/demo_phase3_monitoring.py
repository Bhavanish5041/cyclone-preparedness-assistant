#!/usr/bin/env python3
"""1-Click Master Demonstration Script for CYCLONE INTEL Phase 3.

Walks through all 6 Phase 3 MLOps, Drift, Retraining, Dashboard, and SLM pillars:
  1. Live API health, /api/mlops/summary, structured JSON logging, & sample /api/models/predict traffic
  2. Synthetic drift simulation summary & Evidently HTML report launch
  3. Performance degradation experiment summary & accuracy curve chart
  4. Retraining trigger alert evaluation & Champion vs. Challenger comparison table
  5. React MLOps dashboard, Prometheus, & Grafana showcase
  6. Pre- vs. Post-remediation CycloneLM (Qwen 2.5 0.5B) benchmark comparison

Usage:
    .venv/Scripts/python.exe scripts/demo_phase3_monitoring.py
    .venv/Scripts/python.exe scripts/demo_phase3_monitoring.py --no-browser
    .venv/Scripts/python.exe scripts/demo_phase3_monitoring.py --run-drift-sim --no-browser
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid
import webbrowser
from typing import Any, Dict, List, Optional

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
EVIDENTLY_HTML_DEFAULT = (
    REPORTS_DIR
    / "phase3_drift_simulation"
    / "scenarios"
    / "sudden_covariate_drift"
    / "evidently"
    / "sudden_covariate_drift_feature_drift.html"
)
DRIFT_SUMMARY_PATH = REPORTS_DIR / "phase3_drift_simulation" / "drift_simulation_summary.json"
DEGRADATION_RESULTS_PATH = REPORTS_DIR / "phase3_degradation" / "degradation_experiment_results.json"
DEGRADATION_CHART_PATH = REPORTS_DIR / "phase3_degradation" / "degradation_comparison.png"
RETRAINING_TRIGGER_PATH = REPORTS_DIR / "phase3_retraining" / "retraining_trigger_report.json"
CHAMPION_CHALLENGER_PATH = REPORTS_DIR / "phase3_retraining" / "champion_challenger_comparison.json"
SLM_COMPARISON_JSON_PATH = REPORTS_DIR / "slm_evaluation" / "sprint4_live_benchmark_comparison.json"
SLM_LATEST_JSON_PATH = REPORTS_DIR / "slm_evaluation" / "latest_evaluation.json"


def _banner(step: int, title: str) -> None:
    print("\n" + "=" * 80)
    print(f"STEP {step}/6: {title}")
    print("=" * 80)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _open_in_browser(target: str, open_browser: bool) -> None:
    if open_browser:
        try:
            webbrowser.open(target)
        except Exception as exc:
            print(f"  [WARN] Could not open browser for {target}: {exc}")


def step1_live_api_and_logging(api_url: str) -> None:
    """Check live API health, structured request-ID tracing, and seed sample predictions."""
    _banner(1, "Live API Health, Structured Logging & Sample Inference")
    base = api_url.rstrip("/")
    req_id = f"demo-{uuid.uuid4().hex[:8]}"

    try:
        with httpx.Client(timeout=5.0) as client:
            health_resp = client.get(f"{base}/health", headers={"X-Request-ID": req_id})
            health_resp.raise_for_status()
            health = health_resp.json()
            echoed_id = health_resp.headers.get("X-Request-ID", req_id)

            print(f"  API URL          : {base}")
            print(f"  Status           : {health.get('status')} (units={health.get('total_units')})")
            print(f"  Active Model     : {health.get('model_artifact_name')}:{health.get('model_artifact_version')}")
            print(f"  X-Request-ID     : sent={req_id} | echoed={echoed_id}")

            # Send 3 sample village predictions so Prometheus/Grafana show live tier & latency traffic
            for area in ("Tallur", "Karaya", "Bijoor"):
                pred = client.post(
                    f"{base}/api/models/predict",
                    json={"area_id": area},
                    headers={"X-Request-ID": f"{req_id}-{area.lower()}"},
                )
                if pred.status_code == 200:
                    pdata = pred.json()
                    tier = pdata.get("predicted_tier") or pdata.get("prediction", {}).get("predicted_tier")
                    print(f"  Predict({area:6s}) : HTTP 200 | tier={tier}")
                else:
                    print(f"  Predict({area:6s}) : HTTP {pred.status_code}")

            summary_resp = client.get(f"{base}/api/mlops/summary")
            if summary_resp.status_code == 200:
                sdata = summary_resp.json()
                prom_http = (sdata.get("prometheus") or {}).get("http", {})
                print(f"  /api/mlops/summary: total_http_requests={prom_http.get('requests_total')} | 5xx={prom_http.get('server_errors_5xx')}")
    except Exception as exc:
        print(f"  [WARN] Live API at {base} not reachable ({exc}).")
        print("         Start it via `docker compose up -d` or `uvicorn api.main:app --port 8000` for live traffic.")


def step2_drift_simulation(run_sim: bool, open_browser: bool) -> None:
    """Summarize synthetic drift simulation and open Evidently HTML report."""
    _banner(2, "Synthetic Drift Simulation & Evidently HTML Report")
    if run_sim:
        sim_script = PROJECT_ROOT / "scripts" / "run_phase3_drift_simulation.py"
        if sim_script.exists():
            print("  Running scripts/run_phase3_drift_simulation.py...")
            subprocess.run([sys.executable, str(sim_script)], cwd=str(PROJECT_ROOT), check=True)

    summary = _load_json(DRIFT_SUMMARY_PATH)
    if not summary:
        print(f"  [WARN] Missing {DRIFT_SUMMARY_PATH}")
        return

    print(f"  {'Scenario':40s} | {'Drift Share':11s} | {'Alert':7s} | {'Max PSI':8s}")
    print("  " + "-" * 74)
    for sc in summary.get("scenarios", []):
        name = sc.get("scenario_id") or sc.get("scenario_name") or sc.get("scenario", "unknown")
        ds = sc.get("drift_summary") or sc
        share = ds.get("drift_share", 0.0)
        detected = ds.get("dataset_drift_detected", False)
        max_psi = ds.get("max_psi", 0.0)
        print(f"  {name:40s} | {share * 100:10.1f}% | {str(detected):7s} | {max_psi:8.4f}")

    if EVIDENTLY_HTML_DEFAULT.exists():
        print(f"\n  Evidently HTML Report: {EVIDENTLY_HTML_DEFAULT}")
        _open_in_browser(EVIDENTLY_HTML_DEFAULT.as_uri(), open_browser)


def step3_degradation_experiments(open_browser: bool) -> None:
    """Print degradation experiment accuracy curve summary."""
    _banner(3, "Performance Degradation Experiments & Accuracy Curves")
    results = _load_json(DEGRADATION_RESULTS_PATH)
    if not results:
        print(f"  [WARN] Missing {DEGRADATION_RESULTS_PATH}")
        return

    experiments = results.get("experiments") or results.get("scenarios") or []
    print(f"  {'Experiment':38s} | {'Accuracy':9s} | {'Macro F1':8s} | {'Valid/Total':11s}")
    print("  " + "-" * 74)
    for exp in experiments:
        name = exp.get("scenario_id") or exp.get("scenario_name") or exp.get("name") or "unknown"
        metrics = exp.get("performance_metrics") or exp.get("metrics") or exp
        counts = exp.get("sample_counts") or {}
        acc = metrics.get("accuracy")
        f1 = metrics.get("macro_f1")
        n_valid = counts.get("valid_samples_evaluated") or exp.get("evaluated_rows") or metrics.get("sample_size") or "-"
        n_total = counts.get("total_samples") or exp.get("total_rows") or n_valid
        acc_s = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "N/A"
        f1_s = f"{f1:.4f}" if isinstance(f1, (int, float)) else "N/A"
        print(f"  {name:38s} | {acc_s:9s} | {f1_s:8s} | {f'{n_valid}/{n_total}':11s}")

    if DEGRADATION_CHART_PATH.exists():
        print(f"\n  Degradation Curve Chart: {DEGRADATION_CHART_PATH}")
        _open_in_browser(DEGRADATION_CHART_PATH.as_uri(), open_browser)


def step4_retraining_and_challenger() -> None:
    """Display retraining trigger alerts and Champion vs. Challenger table."""
    _banner(4, "Retraining Trigger Policy & Champion vs. Challenger")
    trig = _load_json(RETRAINING_TRIGGER_PATH)
    if trig:
        print(
            f"  Trigger Signals Evaluated: {trig.get('signals_evaluated')} | "
            f"Retrain Recommended: {trig.get('retrain_recommended_count')}"
        )
        decisions = sorted(
            trig.get("decisions", []),
            key=lambda x: (not bool(x.get("should_retrain")), x.get("signal_id", "")),
        )
        for d in decisions[:6]:
            status = "RETRAIN" if d.get("should_retrain") else "HOLD   "
            sig_id = d.get("signal_id") or d.get("source_scenario", "signal")
            reasons = d.get("reasons") or []
            reason_txt = reasons[0] if reasons else d.get("recommended_action", "")
            print(f"    [{status}] {sig_id:42s} -> {reason_txt[:58]}")

    comp = _load_json(CHAMPION_CHALLENGER_PATH)
    if comp:
        ch = (comp.get("champion") or {}).get("test_evaluation", {}).get("metrics", {})
        ka = (comp.get("challenger") or {}).get("test_evaluation", {}).get("metrics", {})
        gates = comp.get("quality_gates", {})
        active_after = (comp.get("registry_integrity") or {}).get("active_version_after", "v1.0.0")
        print("\n  Champion vs. Challenger Comparison:")
        print(f"  {'Metric':20s} | {'Champion (v1.0.0)':18s} | {'Challenger (v1.1.0)':19s}")
        print("  " + "-" * 63)
        for key, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("log_loss", "Log Loss")):
            cv = ch.get(key)
            kv = ka.get(key)
            print(f"  {label:20s} | {str(round(cv, 4) if cv is not None else 'N/A'):18s} | {str(round(kv, 4) if kv is not None else 'N/A'):19s}")
        print(f"  Quality Gates: {gates.get('overall_status')} | Active Production Champion: {active_after}")


def step5_dashboard_showcase(frontend_url: str, grafana_url: str, prometheus_url: str, open_browser: bool) -> None:
    """Print and optionally open React MLOps, Grafana, and Prometheus UIs."""
    _banner(5, "Observability UI Showcase (React MLOps + Grafana + Prometheus)")
    print(f"  React MLOps Dashboard : {frontend_url}")
    print(f"  Grafana MLOps Board   : {grafana_url}/d/cyclone-mlops")
    print(f"  Prometheus Alerts     : {prometheus_url}/alerts")
    if open_browser:
        _open_in_browser(frontend_url, True)
        _open_in_browser(f"{grafana_url}/d/cyclone-mlops", True)


def step6_slm_benchmark_comparison() -> None:
    """Display pre- vs. post-remediation CycloneLM benchmark comparison."""
    _banner(6, "CycloneLM Pre- vs. Post-Remediation Benchmark Comparison")
    comp = _load_json(SLM_COMPARISON_JSON_PATH)
    if comp:
        base_m = comp.get("baseline_metrics", {})
        live_m = comp.get("live_metrics", {})
        base_pass = comp.get("audited_baseline_pass_rate", 0.6333)
        live_pass = live_m.get("overall_pass_rate", 0.0)
        print(f"  Live Run ID   : {comp.get('live_run_id')} (vs Baseline {comp.get('baseline_run_id')})")
        print(f"  Healthy Pass  : {base_pass * 100:.1f}% -> {live_pass * 100:.1f}%")
        print(f"  Tool Accuracy : {base_m.get('tool_selection_accuracy', 0) * 100:.1f}% -> {live_m.get('tool_selection_accuracy', 0) * 100:.1f}%")
        print(f"  Fallback Rate : {base_m.get('fallback_rate', 0) * 100:.1f}% -> {live_m.get('fallback_rate', 0) * 100:.1f}%")
        print(f"  P95 Latency   : {base_m.get('p95_latency_ms')} ms -> {live_m.get('p95_latency_ms')} ms")
        print(f"  Full Report   : {REPORTS_DIR / 'slm_evaluation' / 'sprint4_live_benchmark_comparison.md'}")
        return

    latest = _load_json(SLM_LATEST_JSON_PATH)
    if latest:
        m = latest.get("aggregate_metrics", {})
        print(f"  Latest Run ID : {latest.get('run_id')}")
        print(f"  Pass Rate     : {m.get('overall_pass_rate', 0) * 100:.1f}%")
        print(f"  Fallback Rate : {m.get('fallback_rate', 0) * 100:.1f}%")
    else:
        print("  [WARN] No SLM evaluation report found. Run `python scripts/run_slm_evaluation.py --live --compare-baseline`.")


def main() -> int:
    parser = argparse.ArgumentParser(description="1-Click Phase 3 Monitoring, Drift, Retraining & SLM Demo")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="FastAPI base URL.")
    parser.add_argument("--frontend-url", default="http://localhost:80", help="React MLOps UI URL.")
    parser.add_argument("--grafana-url", default="http://localhost:3000", help="Grafana UI URL.")
    parser.add_argument("--prometheus-url", default="http://localhost:9090", help="Prometheus UI URL.")
    parser.add_argument("--run-drift-sim", action="store_true", help="Re-run Sprint 2 drift simulation live.")
    parser.add_argument("--no-browser", action="store_true", help="Do not launch browser tabs.")
    args = parser.parse_args()

    open_browser = not args.no_browser
    step1_live_api_and_logging(args.api_url)
    step2_drift_simulation(args.run_drift_sim, open_browser)
    step3_degradation_experiments(open_browser)
    step4_retraining_and_challenger()
    step5_dashboard_showcase(args.frontend_url, args.grafana_url, args.prometheus_url, open_browser)
    step6_slm_benchmark_comparison()

    print("\n" + "=" * 80)
    print("PHASE 3 DEMONSTRATION WALKTHROUGH COMPLETE")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
