import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { MlopsView } from '../components/mlops/MlopsView';

const mockOverview = {
  generated_at_utc: '2026-11-27T20:20:00Z',
  champion: {
    provenance: 'REGISTRY',
    model_identifier: 'village-preparedness-classifier',
    version: 'v1.0.0',
    status: 'production',
    all_active_verified: true,
  },
  candidates: [
    {
      version: 'v1.1.0-candidate',
      status: 'candidate',
      quality_gate_status: 'PASS',
      artifact_validation_status: 'ALL_VALID',
    },
  ],
  quality_gates: {
    available: true,
    provenance: 'EXPERIMENT',
    candidate_version: 'v1.1.0-candidate',
    overall_status: 'PASS',
    promotion_eligibility: 'PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL',
    passed_count: 11,
    total_count: 11,
  },
  data_quality: {
    available: true,
    provenance: 'EXPERIMENT',
    missingness_rejected_samples: 107,
    missingness_total_samples: 282,
    missingness_rejection_rate: 0.3794,
    missingness_effective_coverage_accuracy: 0.5922,
  },
  drift_status: {
    available: true,
    provenance: 'SYNTHETIC',
    scenarios_count: 5,
    dataset_drift_alert_count: 3,
    drifted_scenarios: ['sudden_covariate_drift'],
  },
  retraining_trigger: {
    available: true,
    provenance: 'EXPERIMENT',
    signals_evaluated: 11,
    retrain_recommended_count: 1,
    retrain_recommended_signals: ['sprint3::covariate_shift_coastal_weighted'],
    auto_promote_permitted: false,
    human_approval_required: true,
  },
  last_experiment_runs: {
    sprint2_drift_utc: '2026-11-27T19:51:26Z',
    sprint3_degradation_utc: '2026-11-27T19:56:26Z',
    sprint4_retraining_utc: '2026-11-27T20:11:44Z',
  },
  live_infrastructure: {
    provenance: 'LIVE',
    api_health: { status: 'healthy', model_loaded: true },
    prometheus: {
      source: 'in_process_prometheus_registry',
      model_loaded: true,
      model_info: { artifact_name: 'village-preparedness-classifier', artifact_version: 'v1.0.0' },
      http: { requests_total: 12, client_errors_4xx: 0, server_errors_5xx: 0, error_rate: 0, avg_latency_ms: 4.2, top_endpoints: {} },
      inference: { requests_total: 3, success_count: 3, error_count: 0, error_rate: 0, avg_latency_ms: 2.1, predictions_by_tier: {}, boundary_cases_by_tier: {}, errors_by_type: {}, ahp_agreement_counts: {} },
      has_live_http_traffic: true,
      has_live_inference_traffic: true,
    },
  },
  pipeline_status: {
    dataset_loaded: true,
    surrogate_model_loaded: true,
    registry_verified: true,
    challenger_staged: true,
    auto_promotion_enabled: false,
  },
};

const mockExperiments = {
  generated_at_utc: '2026-11-27T20:20:00Z',
  sprint2_drift: {
    available: true,
    status: 'AVAILABLE',
    report_path: 'reports/phase3_drift_simulation/drift_simulation_summary.json',
    data: {
      experiment_metadata: { seed: 42, generated_at_utc: '2026-11-27T19:51:26Z' },
      scenarios: [
        {
          scenario_id: 'baseline_no_drift',
          title: 'Baseline Production Traffic (SYNTHETIC)',
          scenario_documentation: { description: 'Bootstrap baseline' },
          drift_summary: { drifted_features_count: 0, total_features_evaluated: 26, drift_share: 0, dataset_drift_detected: false, max_psi: 0.036, drifted_features: [] },
          feature_level_drift: [],
        },
        {
          scenario_id: 'sudden_covariate_drift',
          title: 'Sudden Covariate Drift (SYNTHETIC)',
          scenario_documentation: { description: 'Abrupt coastal shift' },
          drift_summary: { drifted_features_count: 12, total_features_evaluated: 26, drift_share: 0.4615, dataset_drift_detected: true, max_psi: 13.04, drifted_features: ['coastal_risk_score'] },
          feature_level_drift: [{ feature: 'coastal_risk_score', ks_statistic: 0.8123, p_value: 1e-50, wasserstein_distance: 0.33, psi: 13.04, drift_detected: true }],
        },
      ],
    },
  },
  sprint3_degradation: {
    available: true,
    status: 'AVAILABLE',
    report_path: 'reports/phase3_degradation/degradation_experiment_results.json',
    data: {
      experiment_metadata: { generated_at_utc: '2026-11-27T19:56:26Z' },
      scenarios: [
        {
          scenario_id: 'baseline_holdout_test',
          title: 'Baseline Holdout',
          category: 'baseline',
          is_synthetic_perturbation: false,
          label_semantics: 'Exact AHP tiers',
          perturbation_details: 'None',
          sample_counts: { total_samples: 282, valid_samples_evaluated: 282, rejected_invalid_samples: 0, rejection_rate: 0, effective_coverage_accuracy: 0.9433 },
          schema_validation: { batch_schema_valid: true, null_counts: {} },
          performance_metrics: { accuracy: 0.9433, macro_f1: 0.906, weighted_f1: 0.9422, log_loss_value: 0.1498, ahp_agreement_rate: 0.9433, boundary_case_ratio: 0.0248, brier_scores: { Low: 0.021 }, confusion_matrix: { labels: ['High', 'Low', 'Medium'], matrix: [[85, 0, 5], [0, 17, 6], [3, 2, 164]] } },
          low_tier_recall: 0.7391,
          delta_vs_baseline: null,
        },
        {
          scenario_id: 'missingness_data_quality_degradation',
          title: 'Missingness Degradation',
          category: 'data_quality_degradation',
          is_synthetic_perturbation: true,
          label_semantics: 'No silent imputation',
          perturbation_details: '8% NaNs',
          sample_counts: { total_samples: 282, valid_samples_evaluated: 175, rejected_invalid_samples: 107, rejection_rate: 0.3794, effective_coverage_accuracy: 0.5922 },
          schema_validation: { batch_schema_valid: false, null_counts: { elevation_mean: 18 } },
          performance_metrics: { accuracy: 0.9543, macro_f1: 0.9402, weighted_f1: 0.9541, log_loss_value: 0.1206, ahp_agreement_rate: 0.9543, boundary_case_ratio: 0.0286, brier_scores: { Low: 0.013 }, confusion_matrix: { labels: ['High', 'Low', 'Medium'], matrix: [[55, 0, 3], [0, 14, 2], [2, 1, 98]] } },
          low_tier_recall: 0.875,
          delta_vs_baseline: { accuracy_delta: 0.011, effective_coverage_accuracy_delta: -0.3511, macro_f1_delta: 0.0342, low_tier_recall_delta: 0.1359 },
        },
      ],
    },
  },
  sprint4_retraining_trigger: {
    available: true,
    status: 'AVAILABLE',
    report_path: 'reports/phase3_retraining/retraining_trigger_report.json',
    data: {
      signals_evaluated: 1,
      retrain_recommended_count: 1,
      decisions: [
        {
          signal_id: 'sprint3::covariate_shift_coastal_weighted',
          signal_provenance: 'Sprint 3',
          is_synthetic_evidence: true,
          should_retrain: true,
          recommended_action: 'RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW',
          trigger_types: ['data_drift', 'performance_degradation'],
          reasons: ['Low-tier recall 0.6154 < 0.70'],
          auto_promote_permitted: false,
          human_approval_required: true,
        },
      ],
    },
  },
  sprint4_champion_challenger: {
    available: true,
    status: 'AVAILABLE',
    report_path: 'reports/phase3_retraining/champion_challenger_comparison.json',
    data: {
      experiment_metadata: { timestamp_utc: '2026-11-27T20:11:44Z' },
      champion: {
        version: 'v1.0.0',
        test_evaluation: {
          metrics: { accuracy: 0.9433, macro_f1: 0.906, weighted_f1: 0.9422, low_tier_recall: 0.7391, log_loss: 0.1498, brier_scores: { High: 0.024, Low: 0.021, Medium: 0.045 }, ahp_agreement_rate: 0.9433, ahp_disagreement_count: 16, boundary_case_ratio: 0.0248, confusion_matrix: { labels: ['High', 'Low', 'Medium'], matrix: [[85, 0, 5], [0, 17, 6], [3, 2, 164]] } },
          data_quality_coverage: { valid_samples_evaluated: 282, total_samples: 282 },
        },
      },
      challenger: {
        version: 'v1.1.0-candidate',
        test_evaluation: {
          metrics: { accuracy: 0.9043, macro_f1: 0.8608, weighted_f1: 0.9093, low_tier_recall: 0.9565, log_loss: 0.1964, brier_scores: { High: 0.025, Low: 0.039, Medium: 0.064 }, ahp_agreement_rate: 0.9043, ahp_disagreement_count: 27, boundary_case_ratio: 0.0284, confusion_matrix: { labels: ['High', 'Low', 'Medium'], matrix: [[86, 0, 4], [0, 22, 1], [6, 16, 147]] } },
          data_quality_coverage: { valid_samples_evaluated: 282, total_samples: 282 },
        },
      },
      comparison: {
        test_deltas_challenger_minus_champion: { accuracy_delta: -0.039, macro_f1_delta: -0.0453, weighted_f1_delta: -0.0329, low_tier_recall_delta: 0.2174, log_loss_delta: 0.0466, ahp_disagreement_count_delta: 11, boundary_case_ratio_delta: 0.0035 },
      },
      quality_gates: {
        overall_status: 'PASS',
        promotion_eligibility: 'PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL',
        checks: [{ name: 'lr_low_tier_recall_gate', measured: 0.956522, threshold: '>=0.7', passed: true }],
      },
    },
  },
  sprint4_candidate_gates: {
    available: true,
    status: 'AVAILABLE',
    report_path: 'reports/phase3_retraining/candidate_quality_gate_report.json',
    data: {
      overall_status: 'PASS',
      promotion_eligibility: 'PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL',
      checks: [{ name: 'lr_low_tier_recall_gate', measured: 0.956522, threshold: '>=0.7', passed: true }],
    },
  },
};

const mockRegistry = {
  available: true,
  provenance: 'REGISTRY',
  all_active_verified: true,
  models: [
    {
      model_identifier: 'village-preparedness-classifier',
      model_family: 'scikit-learn',
      purpose: 'AHP preparedness surrogate',
      active_version: 'v1.0.0',
      total_versions: 2,
      versions: [
        { version: 'v1.0.0', status: 'production', is_active_production: true, evaluation_date_utc: '2026-11-07T13:09:44Z', artifact_validation_status: 'ALL_VALID', artifact_checks: [{ artifact_path: 'models/logistic_regression_tier.joblib', status: 'VALID', sha256: 'c7a4a48beeb326b3' }], evaluation_metrics: {}, provenance: {}, history: [] },
        { version: 'v1.1.0-candidate', status: 'candidate', is_active_production: false, quality_gate_status: 'PASS', evaluation_date_utc: '2026-11-27T20:11:44Z', artifact_validation_status: 'ALL_VALID', artifact_checks: [{ artifact_path: 'models/candidates/v1.1.0-candidate/logistic_regression_tier.joblib', status: 'VALID', sha256: 'abcdef1234567890' }], evaluation_metrics: {}, provenance: {}, history: [] },
      ],
    },
  ],
};

const mockInfra = {
  generated_at_utc: '2026-11-27T20:20:00Z',
  provenance: 'LIVE',
  api_health: { status: 'healthy', model_loaded: true, model_artifact_version: 'v1.0.0' },
  prometheus: {
    source: 'in_process_prometheus_registry',
    model_loaded: true,
    model_info: { artifact_name: 'village-preparedness-classifier', artifact_version: 'v1.0.0' },
    http: { requests_total: 12, client_errors_4xx: 0, server_errors_5xx: 0, error_rate: 0, avg_latency_ms: 4.2, top_endpoints: {} },
    inference: { requests_total: 0, success_count: 0, error_count: 0, error_rate: null, avg_latency_ms: null, predictions_by_tier: {}, boundary_cases_by_tier: {}, errors_by_type: {}, ahp_agreement_counts: {} },
    has_live_http_traffic: true,
    has_live_inference_traffic: false,
  },
  external_prometheus_note: 'In-process registry snapshot',
};

describe('Phase 3 Sprint 5 MLOps Dashboard', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('renders Overview, Data Quality & Drift, Performance, Retraining/Challenger, and Registry/Infra/Governance tabs', async () => {
    global.fetch = vi.fn((input: RequestInfo | URL) => {
      const u = String(input);
      const body = u.includes('/mlops/overview')
        ? mockOverview
        : u.includes('/mlops/experiments')
          ? mockExperiments
          : u.includes('/mlops/registry')
            ? mockRegistry
            : mockInfra;
      return Promise.resolve({
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: () => Promise.resolve(body),
      } as unknown as Response);
    });

    render(<MlopsView />);

    // 1. Overview tab
    expect(await screen.findByText('MLOps Monitoring & Governance')).toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: 'SLM (Qwen 2.5 0.5B)' })).not.toBeInTheDocument();
    expect(screen.getAllByText('v1.0.0').length).toBeGreaterThan(0);
    expect(screen.getAllByText('v1.1.0-candidate').length).toBeGreaterThan(0);

    // 2. Data Quality & Drift tab
    fireEvent.click(screen.getByRole('tab', { name: 'Data Quality & Drift' }));
    expect(await screen.findByText(/Coverage Safeguard/)).toBeInTheDocument();
    expect(screen.getByText(/SYNTHETIC EXPERIMENT DATA ONLY/)).toBeInTheDocument();

    // 3. Performance & History tab
    fireEvent.click(screen.getByRole('tab', { name: 'Performance & History' }));
    expect(await screen.findByText(/Model Performance & Degradation Experiments/)).toBeInTheDocument();
    expect(screen.getByText(/Phase 3 Experiment Artifacts Inventory/)).toBeInTheDocument();

    // 4. Retraining & Challenger tab
    fireEvent.click(screen.getByRole('tab', { name: 'Retraining & Challenger' }));
    expect(await screen.findByText('RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW')).toBeInTheDocument();
    expect(screen.getByText(/Champion vs Challenger Paired Comparison/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Promote/i })).not.toBeInTheDocument();

    // 5. Registry, Infra & Governance tab
    fireEvent.click(screen.getByRole('tab', { name: 'Registry, Infra & Governance' }));
    expect((await screen.findAllByText(/SHA256: ALL_VALID/)).length).toBe(2);
    expect(screen.getByText(/No live model inference requests have been recorded/)).toBeInTheDocument();
    expect(screen.getByText('AHP Operational Authority')).toBeInTheDocument();
  });

  it('shows honest unavailable state when backend endpoints fail without fake fallback', async () => {
    global.fetch = vi.fn(() => Promise.reject(new Error('API unreachable')));

    render(<MlopsView />);

    expect(await screen.findByText('MLOps Overview Unavailable')).toBeInTheDocument();
    expect(screen.getByText('API unreachable')).toBeInTheDocument();
    expect(screen.getByText('UNAVAILABLE')).toBeInTheDocument();
  });
});
