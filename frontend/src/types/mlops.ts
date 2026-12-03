export type ProvenanceKind = 'LIVE' | 'REGISTRY' | 'EXPERIMENT' | 'SYNTHETIC' | 'W&B' | 'UNAVAILABLE';

export interface ReportEnvelope<T = any> {
  available: boolean;
  status: string;
  report_path: string;
  reason?: string | null;
  data: T | null;
}

export interface MlopsOverviewData {
  generated_at_utc: string;
  champion: {
    provenance: ProvenanceKind;
    model_identifier: string;
    version: string | null;
    status: string;
    all_active_verified: boolean;
  };
  candidates: Array<{
    version: string;
    status: string;
    quality_gate_status?: string | null;
    artifact_validation_status: string;
  }>;
  quality_gates: {
    available: boolean;
    provenance: ProvenanceKind;
    candidate_version?: string;
    overall_status?: string;
    promotion_eligibility?: string;
    passed_count?: number;
    total_count?: number;
  };
  data_quality: {
    available: boolean;
    provenance: ProvenanceKind;
    generated_at_utc?: string;
    baseline_schema_valid?: boolean;
    baseline_coverage?: number;
    missingness_rejected_samples?: number;
    missingness_total_samples?: number;
    missingness_rejection_rate?: number;
    missingness_effective_coverage_accuracy?: number;
  };
  drift_status: {
    available: boolean;
    provenance: ProvenanceKind;
    generated_at_utc?: string;
    scenarios_count?: number;
    dataset_drift_alert_count?: number;
    drifted_scenarios?: string[];
  };
  retraining_trigger: {
    available: boolean;
    provenance: ProvenanceKind;
    timestamp_utc?: string;
    signals_evaluated?: number;
    retrain_recommended_count?: number;
    retrain_recommended_signals?: string[];
    auto_promote_permitted?: boolean;
    human_approval_required?: boolean;
  };
  last_experiment_runs: {
    sprint2_drift_utc: string | null;
    sprint3_degradation_utc: string | null;
    sprint4_retraining_utc: string | null;
  };
  live_infrastructure: {
    provenance: ProvenanceKind;
    api_health: Record<string, any>;
    prometheus: PrometheusSnapshot;
  };
  pipeline_status: {
    dataset_loaded: boolean;
    surrogate_model_loaded: boolean;
    registry_verified: boolean;
    challenger_staged: boolean;
    auto_promotion_enabled: boolean;
  };
}

export interface MlopsExperimentsData {
  generated_at_utc: string;
  sprint2_drift: ReportEnvelope<any>;
  sprint3_degradation: ReportEnvelope<any>;
  sprint4_retraining_trigger: ReportEnvelope<any>;
  sprint4_champion_challenger: ReportEnvelope<any>;
  sprint4_candidate_gates: ReportEnvelope<any>;
}

export interface RegistryArtifactCheck {
  model_identifier: string;
  version: string;
  artifact_path?: string;
  tag?: string;
  digest?: string;
  status: string;
  sha256?: string;
  size_bytes?: number;
  error?: string;
}

export interface RegistryVersionEntry {
  version: string;
  status: string;
  is_active_production: boolean;
  framework?: string | null;
  evaluation_date_utc?: string | null;
  quality_gate_status?: string | null;
  evaluation_metrics: Record<string, any>;
  provenance: Record<string, any>;
  methodology_note?: string | null;
  artifact_validation_status: string;
  artifact_checks: RegistryArtifactCheck[];
  history: Array<{
    timestamp: string;
    action: string;
    status: string;
    author?: string;
    note?: string;
  }>;
}

export interface MlopsRegistryData {
  available: boolean;
  provenance: ProvenanceKind;
  reason?: string | null;
  registry_version?: string | null;
  updated_at_utc?: string | null;
  all_active_verified: boolean;
  models: Array<{
    model_identifier: string;
    model_family: string;
    purpose: string;
    active_version: string;
    total_versions: number;
    versions: RegistryVersionEntry[];
  }>;
}

export interface PrometheusSnapshot {
  source: string;
  model_loaded: boolean;
  model_info: { artifact_name: string; artifact_version: string } | null;
  http: {
    requests_total: number;
    client_errors_4xx: number;
    server_errors_5xx: number;
    error_rate: number | null;
    avg_latency_ms: number | null;
    top_endpoints: Record<string, number>;
  };
  inference: {
    requests_total: number;
    success_count: number;
    error_count: number;
    error_rate: number | null;
    avg_latency_ms: number | null;
    predictions_by_tier: Record<string, number>;
    boundary_cases_by_tier: Record<string, number>;
    errors_by_type: Record<string, number>;
    ahp_agreement_counts: Record<string, number>;
  };
  has_live_http_traffic: boolean;
  has_live_inference_traffic: boolean;
}

export interface MlopsInfrastructureData {
  generated_at_utc: string;
  provenance: ProvenanceKind;
  api_health: Record<string, any>;
  prometheus: PrometheusSnapshot;
  external_prometheus_note: string;
}

export interface SlmHealthData {
  provenance: ProvenanceKind;
  checked_at_utc: string;
  status: 'AVAILABLE' | 'UNAVAILABLE' | 'MODEL_NOT_FOUND' | 'UNKNOWN' | string;
  provider: string;
  base_url: string;
  ollama_reachable: boolean;
  runtime_version?: string | null;
  configured_model: string;
  model_installed: boolean;
  model_digest?: string | null;
  model_digest_short?: string | null;
  quantization?: string | null;
  parameter_size?: string | null;
  model_family?: string | null;
  size_bytes?: number | null;
  size_mb?: number | null;
  last_successful_inference_utc?: string | null;
  last_failed_inference_utc?: string | null;
  last_failure_reason?: string | null;
  installed_model_names?: string[] | null;
  error?: string | null;
  cached?: boolean;
}

export interface SlmTelemetrySnapshot {
  source: string;
  model_available_gauge: boolean;
  runtime_reachable_gauge: boolean;
  assistant_requests: {
    total: number;
    outcomes: Record<string, number>;
    deterministic_fallback_count: number;
    fallback_rate: number;
  };
  slm_inference: {
    requests_total: number;
    success_count: number;
    failed_count: number;
    timeout_count: number;
    unavailable_count: number;
    avg_latency_ms: number | null;
    by_stage: Record<
      string,
      {
        success: number;
        failed: number;
        timeout: number;
        unavailable: number;
        avg_latency_ms?: number | null;
      }
    >;
    tokens_generated_total: number | null;
    last_tokens_per_second: number | null;
    tokens_measured: boolean;
  };
  parsing_and_routing: {
    intent_parse: Record<string, number>;
    json_parse: Record<string, number>;
    json_valid_rate: number | null;
    validated_intents_total: number;
    validated_intents_by_tool: Record<string, number>;
    tool_executions: Record<string, { success: number; error: number }>;
    fallback_reasons: Record<string, number>;
  };
  runtime_state: Record<string, any>;
  has_live_traffic: boolean;
}

export interface SlmMetricsData {
  generated_at_utc: string;
  provenance: ProvenanceKind;
  telemetry: SlmTelemetrySnapshot;
  drift: Record<string, any>;
}

export interface SlmEvaluationEnvelope {
  available: boolean;
  status: string;
  provenance: ProvenanceKind;
  reason?: string | null;
  data: Record<string, any> | null;
}

export interface SlmEvaluationHistoryData {
  available: boolean;
  provenance: ProvenanceKind;
  total_runs: number;
  runs: Array<Record<string, any>>;
  reason?: string | null;
}

export interface SlmEvaluationJobStatus {
  job_id: string | null;
  status: string;
  running: boolean;
  completed_cases: number;
  total_cases: number;
  progress_pct: number;
  current_case_id?: string | null;
  preset?: string | null;
  wandb_mode?: string | null;
  started_at_utc?: string | null;
  finished_at_utc?: string | null;
  result_run_id?: string | null;
  result_status?: string | null;
  error?: string | null;
}

export interface SlmEvaluationCompareData {
  provenance: ProvenanceKind;
  generated_at_utc: string;
  run_a: Record<string, any>;
  run_b: Record<string, any>;
  deltas_b_minus_a: Record<string, number | null>;
  version_changes: {
    prompt_changed: boolean;
    model_digest_changed: boolean;
    benchmark_changed: boolean;
  };
}

export interface SlmOverviewData {
  generated_at_utc: string;
  health: SlmHealthData;
  telemetry: SlmTelemetrySnapshot;
  latest_evaluation: SlmEvaluationEnvelope;
  history_summary: {
    available: boolean;
    total_runs: number;
    latest_runs: Array<Record<string, any>>;
  };
  drift: Record<string, any>;
  wandb: {
    provenance: ProvenanceKind;
    available: boolean;
    status: string;
    project: string;
    entity?: string | null;
    run_id?: string | null;
    run_name?: string | null;
    run_url?: string | null;
    effective_mode?: string | null;
    reason?: string | null;
  };
  governance: Record<string, any>;
  runner_status: SlmEvaluationJobStatus;
}

export type SyntheticScenarioId =
  | 'baseline_no_drift'
  | 'sudden_covariate_drift'
  | 'gradual_covariate_drift'
  | 'missingness_data_quality_degradation'
  | 'synthetic_cyclone_impact_shift';

export interface SyntheticDriftExperimentRequest {
  scenario_name: SyntheticScenarioId;
  sample_size: number;
  random_seed: number;
}

export interface SyntheticExperimentFeatureResult {
  feature: string;
  feature_type: string;
  test_method: string;
  status: string;
  psi: number;
  statistic: number;
  p_value: number | null;
  adjusted_p_value: number | null;
  correction_method?: string | null;
  drift_detected: boolean;
  reference_sample_count: number;
  current_sample_count: number;
  notes: string;
}

export interface SyntheticDriftExperimentReport {
  experiment_id: string;
  scenario_name: string;
  random_seed: number;
  sample_size: number;
  baseline_identifier: string;
  baseline_version: string;
  baseline_artifact_checksum: string;
  timestamp_utc: string;
  provenance: string;
  is_synthetic: boolean;
  disclaimer: string;
  evaluation_status: string;
  dataset_drift_detected: boolean;
  drift_share: number;
  drift_threshold: number;
  min_samples_required: number;
  min_evaluated_ratio: number;
  correction_method?: string | null;
  requested_features_count: number;
  evaluated_feature_count: number;
  numerical_features_evaluated: number;
  categorical_features_evaluated: number;
  insufficient_feature_count: number;
  drifted_feature_count: number;
  drifted_features: string[];
  feature_results: SyntheticExperimentFeatureResult[];
  skipped_features: string[];
  schema_validation: Record<string, any>;
  schema_valid: boolean;
  data_quality_status: string;
  data_quality_degradation_detected: boolean;
  scenario_metadata: Record<string, any>;
  limitations: string[];
}

export interface SyntheticDriftExperimentSummaryItem {
  experiment_id: string;
  scenario_name: string;
  random_seed: number;
  sample_size: number;
  timestamp_utc: string;
  provenance: string;
  is_synthetic: boolean;
  evaluation_status: string;
  dataset_drift_detected: boolean;
  schema_valid: boolean;
  data_quality_status: string;
  data_quality_degradation_detected: boolean;
  drift_share: number;
  drifted_feature_count: number;
  evaluated_feature_count: number;
  baseline_identifier: string;
}

export interface SyntheticDriftExperimentListResponse {
  provenance: string;
  is_synthetic: boolean;
  disclaimer: string;
  supported_scenarios: string[];
  total_stored: number;
  experiments: SyntheticDriftExperimentSummaryItem[];
}
