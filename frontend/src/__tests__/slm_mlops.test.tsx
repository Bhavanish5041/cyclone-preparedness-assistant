import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { MlopsView } from '../components/mlops/MlopsView';

const mockOverview = {
  generated_at_utc: '2026-11-28T00:00:00Z',
  champion: { provenance: 'REGISTRY', model_identifier: 'village-preparedness-classifier', version: 'v1.0.0', status: 'production', all_active_verified: true },
  candidates: [],
  quality_gates: { available: false, provenance: 'UNAVAILABLE' },
  data_quality: { available: false, provenance: 'UNAVAILABLE' },
  drift_status: { available: false, provenance: 'UNAVAILABLE' },
  retraining_trigger: { available: false, provenance: 'UNAVAILABLE' },
  last_experiment_runs: { sprint2_drift_utc: null, sprint3_degradation_utc: null, sprint4_retraining_utc: null },
  live_infrastructure: {
    provenance: 'LIVE',
    api_health: { status: 'healthy', model_loaded: true },
    prometheus: {
      source: 'in_process_prometheus_registry',
      model_loaded: true,
      model_info: null,
      http: { requests_total: 2, client_errors_4xx: 0, server_errors_5xx: 0, error_rate: 0, avg_latency_ms: 2.0, top_endpoints: {} },
      inference: { requests_total: 0, success_count: 0, error_count: 0, error_rate: null, avg_latency_ms: null, predictions_by_tier: {}, boundary_cases_by_tier: {}, errors_by_type: {}, ahp_agreement_counts: {} },
      has_live_http_traffic: true,
      has_live_inference_traffic: false,
    },
  },
  pipeline_status: { dataset_loaded: true, surrogate_model_loaded: true, registry_verified: true, challenger_staged: false, auto_promotion_enabled: false },
};

const mockExperiments = {
  generated_at_utc: '2026-11-28T00:00:00Z',
  sprint2_drift: { available: false, status: 'UNAVAILABLE', report_path: '', data: null },
  sprint3_degradation: { available: false, status: 'UNAVAILABLE', report_path: '', data: null },
  sprint4_retraining_trigger: { available: false, status: 'UNAVAILABLE', report_path: '', data: null },
  sprint4_champion_challenger: { available: false, status: 'UNAVAILABLE', report_path: '', data: null },
  sprint4_candidate_gates: { available: false, status: 'UNAVAILABLE', report_path: '', data: null },
};

const mockSlmOverviewPopulated = {
  generated_at_utc: '2026-11-28T00:00:00Z',
  health: {
    provenance: 'LIVE',
    checked_at_utc: '2026-11-28T00:00:00Z',
    status: 'AVAILABLE',
    provider: 'ollama',
    base_url: 'http://127.0.0.1:11434',
    ollama_reachable: true,
    runtime_version: '0.40.2',
    configured_model: 'qwen2.5:0.5b-instruct',
    model_installed: true,
    model_digest: 'a8b0c5157701',
    model_digest_short: 'a8b0c5157701',
    quantization: 'Q4_K_M',
    parameter_size: '494.03M',
    model_family: 'qwen2',
    size_mb: 397.8,
  },
  telemetry: {
    source: 'in_process_prometheus_slm_registry',
    model_available_gauge: true,
    runtime_reachable_gauge: true,
    assistant_requests: { total: 4, outcomes: { completed: 4 }, deterministic_fallback_count: 0, fallback_rate: 0.0 },
    slm_inference: {
      requests_total: 8,
      success_count: 8,
      failed_count: 0,
      timeout_count: 0,
      unavailable_count: 0,
      avg_latency_ms: 312.5,
      by_stage: {
        intent_extraction: { success: 4, failed: 0, timeout: 0, unavailable: 0, avg_latency_ms: 210.0 },
        evidence_synthesis: { success: 4, failed: 0, timeout: 0, unavailable: 0, avg_latency_ms: 415.0 },
      },
      tokens_generated_total: null,
      last_tokens_per_second: null,
      tokens_measured: false,
    },
    parsing_and_routing: {
      intent_parse: { qwen_valid: 4 },
      json_parse: { valid: 4 },
      json_valid_rate: 1.0,
      validated_intents_total: 4,
      validated_intents_by_tool: { explain_preparedness_assessment: 4 },
      tool_executions: { explain_preparedness_assessment: { success: 4, error: 0 } },
      fallback_reasons: {},
    },
    runtime_state: {},
    has_live_traffic: true,
  },
  latest_evaluation: {
    available: true,
    status: 'COMPLETED',
    provenance: 'EXPERIMENT',
    reason: null,
    data: {
      run_id: 'slm_eval_run_b',
      timestamp_utc: '2026-11-28T00:05:00Z',
      status: 'COMPLETED',
      completed: true,
      benchmark_version: 'v1.0.0',
      aggregate_metrics: {
        total_cases: 15,
        completed_cases: 15,
        overall_pass_rate: 0.9333,
        intent_accuracy: 0.8667,
        tool_selection_accuracy: 0.9333,
        argument_extraction_accuracy: 0.9333,
        json_validity_rate: 0.9333,
        ahp_preservation_rate: 1.0,
        refusal_recall: 1.0,
        heuristic_unsupported_numeric_claim_rate: 0.0,
        mean_latency_ms: 420.5,
        p95_latency_ms: null,
        p95_latency_note: 'Requires N>=20 samples',
      },
      category_breakdown: { community_lookup: { total: 2, passed: 2, pass_rate: 1.0, mean_latency_ms: 380.0 } },
      evaluation_tiers: {
        automated_deterministic: { status: 'AVAILABLE' },
        automated_heuristic: { status: 'HEURISTIC_AUTOMATED' },
        human_reviewed: { status: 'PENDING_HUMAN_REVIEW' },
      },
      limitations: ['Heuristic numeric checks are non-authoritative.'],
    },
  },
  history_summary: {
    available: true,
    total_runs: 2,
    latest_runs: [
      { run_id: 'slm_eval_run_b', timestamp_utc: '2026-11-28T00:05:00Z', status: 'COMPLETED', completed: true, prompt_bundle_short: 'bbb222', aggregate_metrics: { overall_pass_rate: 0.9333, tool_selection_accuracy: 0.9333 }, wandb_sync: { status: 'synced', run_id: 'wb_2', run_url: 'https://wandb.ai/entity/cyclone-intel-slm-evaluation/runs/wb_2' } },
      { run_id: 'slm_eval_run_a', timestamp_utc: '2026-11-28T00:00:00Z', status: 'COMPLETED', completed: true, prompt_bundle_short: 'aaa111', aggregate_metrics: { overall_pass_rate: 0.8667, tool_selection_accuracy: 0.8667 }, wandb_sync: { status: 'offline_saved' } },
    ],
  },
  drift: {
    observed_turns: 4,
    minimum_sample_threshold: 20,
    recommendation: 'NO_ACTION',
    privacy_guarantee: 'Zero raw query text retained.',
    signal_separation: {
      input_distribution_drift: { status: 'INSUFFICIENT_LIVE_SAMPLES', drift_detected: false, category_js_divergence: null },
      operational_degradation: { status: 'NOMINAL', fallback_rate: 0.0, json_parse_failure_rate: 0.0 },
    },
    distributions: { query_categories: { preparedness_assessment: 4 }, tool_routing: { explain_preparedness_assessment: 4 } },
  },
  wandb: {
    provenance: 'W&B',
    available: true,
    status: 'SYNCED',
    project: 'cyclone-intel-slm-evaluation',
    run_id: 'wb_2',
    run_url: 'https://wandb.ai/entity/cyclone-intel-slm-evaluation/runs/wb_2',
  },
  governance: {
    model_summary: { intended_use: 'Closed-world intent parsing and briefing synthesis.' },
    version_bundle: { prompt_version: '1.0.0', prompt_bundle_short: 'bbb222', quantization: 'Q4_K_M' },
    scientific_invariants: ['Deterministic AHP composite scores maintain absolute operational precedence.'],
  },
  runner_status: { job_id: null, status: 'IDLE', running: false, completed_cases: 0, total_cases: 0, progress_pct: 0 },
};

describe('Phase 3 Extension: SLM (Qwen 2.5 0.5B) Dashboard Tab', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders SLM health, telemetry, benchmark results, W&B link, and executes comparison & run trigger', async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes('/mlops/slm/evaluations/run') && init?.method === 'POST') {
        return {
          ok: true,
          headers: { get: () => 'application/json' },
          json: async () => ({ job_id: 'job_999', status: 'RUNNING', running: true, completed_cases: 1, total_cases: 15, progress_pct: 6.7, wandb_mode: 'offline' }),
        };
      }
      if (url.includes('/mlops/slm/evaluations/compare')) {
        return {
          ok: true,
          headers: { get: () => 'application/json' },
          json: async () => ({
            provenance: 'EXPERIMENT',
            generated_at_utc: '2026-11-28T00:06:00Z',
            run_a: { run_id: 'slm_eval_run_a' },
            run_b: { run_id: 'slm_eval_run_b' },
            deltas_b_minus_a: { tool_selection_accuracy: 0.0666, ahp_preservation_rate: 0.0 },
            version_changes: { prompt_changed: true, model_digest_changed: false, benchmark_changed: false },
          }),
        };
      }
      if (url.includes('/mlops/slm/overview')) {
        return { ok: true, headers: { get: () => 'application/json' }, json: async () => mockSlmOverviewPopulated };
      }
      if (url.includes('/mlops/overview')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => mockOverview };
      if (url.includes('/mlops/experiments')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => mockExperiments };
      if (url.includes('/mlops/registry')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({ available: false, all_active_verified: false, models: [] }) };
      if (url.includes('/mlops/infrastructure')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({ generated_at_utc: '', provenance: 'LIVE', api_health: {}, prometheus: mockOverview.live_infrastructure.prometheus, external_prometheus_note: '' }) };
      return { ok: false, status: 404, headers: { get: () => 'application/json' }, json: async () => ({ detail: 'not found' }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<MlopsView />);
    const slmTabBtn = await screen.findByRole('tab', { name: 'SLM (Qwen 2.5 0.5B)' });
    fireEvent.click(slmTabBtn);

    expect(await screen.findByText('qwen2.5:0.5b-instruct')).toBeInTheDocument();
    expect(screen.getAllByText('AVAILABLE').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Not measured')).toBeInTheDocument();
    expect(screen.getByText('PENDING_HUMAN_REVIEW')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Open W&B Run/i })).toHaveAttribute(
      'href',
      'https://wandb.ai/entity/cyclone-intel-slm-evaluation/runs/wb_2'
    );

    fireEvent.click(screen.getByRole('button', { name: 'Compare' }));
    expect(await screen.findByText('Prompt Changed: YES')).toBeInTheDocument();
    expect(screen.getByText('+0.0666')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Run SLM benchmark evaluation' }));
    expect(await screen.findByText(/Evaluation job job_999 running/i)).toBeInTheDocument();
  });

  it('shows honest UNAVAILABLE empty state when no SLM benchmark exists and Ollama is unavailable', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.includes('/mlops/slm/overview')) {
        return {
          ok: true,
          headers: { get: () => 'application/json' },
          json: async () => ({
            ...mockSlmOverviewPopulated,
            health: { ...mockSlmOverviewPopulated.health, status: 'UNAVAILABLE', ollama_reachable: false, runtime_version: null, model_digest: null, model_digest_short: null, quantization: null, size_mb: null, error: 'Ollama unreachable' },
            latest_evaluation: { available: false, status: 'UNAVAILABLE', provenance: 'EXPERIMENT', reason: 'No SLM benchmark evaluation report exists yet.', data: null },
            history_summary: { available: false, total_runs: 0, latest_runs: [] },
            wandb: { provenance: 'W&B', available: false, status: 'UNAVAILABLE', project: 'cyclone-intel-slm-evaluation', reason: 'No run logged yet.' },
          }),
        };
      }
      if (url.includes('/mlops/overview')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => mockOverview };
      if (url.includes('/mlops/experiments')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => mockExperiments };
      if (url.includes('/mlops/registry')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({ available: false, all_active_verified: false, models: [] }) };
      if (url.includes('/mlops/infrastructure')) return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({ generated_at_utc: '', provenance: 'LIVE', api_health: {}, prometheus: mockOverview.live_infrastructure.prometheus, external_prometheus_note: '' }) };
      return { ok: false, status: 404, headers: { get: () => 'application/json' }, json: async () => ({ detail: 'not found' }) };
    }));

    render(<MlopsView />);
    fireEvent.click(await screen.findByRole('tab', { name: 'SLM (Qwen 2.5 0.5B)' }));

    await waitFor(() => {
      expect(screen.getByText('No SLM Benchmark Evaluation Run Yet')).toBeInTheDocument();
      expect(screen.getByText('No SLM Evaluation History Recorded')).toBeInTheDocument();
      expect(screen.getByText('Ollama unreachable')).toBeInTheDocument();
    });
  });
});
