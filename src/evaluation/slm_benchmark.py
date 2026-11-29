"""Versioned SLM Benchmark Dataset Loader & Validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.assistant.decision_support import DecisionSupportService
from src.evaluation.slm_versioning import DEFAULT_BENCHMARK_PATH, compute_sha256_file

REQUIRED_CASE_FIELDS = {
    "id",
    "category",
    "query",
    "expected_tools",
    "expected_args",
    "expected_behavior",
    "check_ahp_preservation",
}


def load_slm_benchmark(
    benchmark_path: Optional[Path] = None,
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    """Load the curated SLM benchmark JSON with SHA256 digest and optional deterministic slicing."""
    path = benchmark_path or DEFAULT_BENCHMARK_PATH
    if not path.is_file():
        raise FileNotFoundError(f"SLM benchmark dataset not found at {path}")

    raw = path.read_text(encoding="utf-8")
    payload = json.loads(raw)
    cases = list(payload.get("cases", []))

    seen_ids = set()
    for idx, case in enumerate(cases):
        missing = REQUIRED_CASE_FIELDS - set(case.keys())
        if missing:
            raise ValueError(f"Benchmark case index {idx} missing fields: {sorted(missing)}")
        cid = str(case["id"])
        if cid in seen_ids:
            raise ValueError(f"Duplicate benchmark test ID '{cid}'")
        seen_ids.add(cid)

    total_available = len(cases)
    if max_cases is not None and max_cases > 0 and max_cases < total_available:
        # Stratified round-robin pick across categories so small runs retain broad category coverage
        by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for c in cases:
            by_cat.setdefault(str(c["category"]), []).append(c)
        selected: List[Dict[str, Any]] = []
        cat_keys = list(by_cat.keys())
        pos = 0
        while len(selected) < max_cases:
            progressed = False
            for k in cat_keys:
                bucket = by_cat[k]
                if pos < len(bucket):
                    selected.append(bucket[pos])
                    progressed = True
                    if len(selected) >= max_cases:
                        break
            if not progressed:
                break
            pos += 1
        cases = selected

    payload["cases"] = cases
    payload["total_cases_in_dataset"] = total_available
    payload["selected_case_count"] = len(cases)
    payload["benchmark_sha256"] = compute_sha256_file(path)
    return payload


def validate_benchmark_against_repository_data(
    benchmark_path: Optional[Path] = None,
    service: Optional[DecisionSupportService] = None,
) -> Dict[str, Any]:
    """Verify all referenced real villages, PC11 IDs, and ambiguous names against ranked_df."""
    bench = load_slm_benchmark(benchmark_path=benchmark_path)
    svc = service or DecisionSupportService()
    df = svc.ranked_df

    errors: List[str] = []
    validated_entities = 0
    for case in bench["cases"]:
        ent = case.get("validated_entity")
        if not ent:
            continue
        validated_entities += 1
        vname = ent.get("village_name")
        pc11 = ent.get("pc11_id")
        dist = ent.get("district_name")
        ambig_exp = ent.get("expected_ambiguous_count")

        if pc11:
            sub = df[df["pc11_id"].astype(str) == str(pc11)]
            if len(sub) != 1:
                errors.append(f"{case['id']}: pc11_id {pc11} matched {len(sub)} rows (expected 1)")
                continue
            row = sub.iloc[0]
            if vname and str(row["village_name"]).strip() != str(vname).strip():
                errors.append(f"{case['id']}: pc11_id {pc11} village_name mismatch ({row['village_name']} != {vname})")
            if dist and str(row["district_name"]).strip() != str(dist).strip():
                errors.append(f"{case['id']}: pc11_id {pc11} district mismatch ({row['district_name']} != {dist})")
        elif vname:
            sub = df[df["village_name"].astype(str).str.strip().str.lower() == str(vname).strip().lower()]
            if ambig_exp is not None:
                if len(sub) < int(ambig_exp):
                    errors.append(f"{case['id']}: ambiguous village '{vname}' matched {len(sub)} < {ambig_exp}")
            else:
                if len(sub) != 1:
                    errors.append(f"{case['id']}: unique village '{vname}' matched {len(sub)} rows")
                elif dist and str(sub.iloc[0]["district_name"]).strip() != str(dist).strip():
                    errors.append(f"{case['id']}: village '{vname}' district mismatch")

    return {
        "valid": len(errors) == 0,
        "benchmark_version": bench["benchmark_version"],
        "benchmark_sha256": bench["benchmark_sha256"],
        "total_cases": len(bench["cases"]),
        "validated_entities_checked": validated_entities,
        "categories": sorted({str(c["category"]) for c in bench["cases"]}),
        "errors": errors,
    }
