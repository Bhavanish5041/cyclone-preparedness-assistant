import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MlopsView } from '../components/mlops/MlopsView';
import { SyntheticDriftExperimentsTab } from '../components/mlops/SyntheticDriftExperimentsTab';
import {
  MlopsApiError,
  extractMlopsErrorDetail,
  runSyntheticDriftExperiment,
} from '../services/mlopsApi';
import { SyntheticDriftExperimentReport } from '../types/mlops';

function makeReport(overrides: Partial<SyntheticDriftExperimentReport> = {}): SyntheticDriftExperimentReport {
  return {
    experiment_id: 'exp_synth_aabbccddeeff0011',
    scenario_name: 'sudden_covariate_drift',
    random_seed: 42,
    sample_size: 500,
    baseline_identifier: 'village-preparedness-classifier:v1.0.0',
    baseline_version: '1.0.0',
    baseline_artifact_checksum: 'd620479963edd1598ca55fbfc27eb78aa95d581b1c23296cc59128daf3187614',
    timestamp_utc: '2026-12-03T12:00:00+00:00',
    provenance: 'SYNTHETIC_INDUCED',
    is_synthetic: true,
    disclaimer: 'SYNTHETIC EXPERIMENT DATA ONLY — Not live production traffic.',
    evaluation_status: 'EVALUATED',
    dataset_drift_detected: true,
    drift_share: 0.4615,
    drift_threshold: 0.33,
    min_samples_required: 20,
    min_evaluated_ratio: 0.5,
    correction_method: 'benjamini_hochberg',
    requested_features_count: 26,
    evaluated_feature_count: 26,
    numerical_features_evaluated: 23,
    categorical_features_evaluated: 3,
    insufficient_feature_count: 0,
    drifted_feature_count: 12,
    drifted_features: ['dist_coast_km', 'cvi_physical'],
    feature_results: [
      {
        feature: 'dist_coast_km',
        feature_type: 'numerical',
        test_method: 'baseline_histogram_psi',
        status: 'EVALUATED',
        psi: 0.6123,
        statistic: 0.6123,
        p_value: null,
        adjusted_p_value: null,
        correction_method: null,
        drift_detected: true,
        reference_sample_count: 1315,
        current_sample_count: 500,
        notes: 'Evaluated against persisted Stage 1 PSI histogram',
      },
      {
        feature: 'bus_connectivity',
        feature_type: 'categorical',
        test_method: 'chi_square_contingency',
        status: 'EVALUATED',
        psi: 0.31,
        statistic: 42.1,
        p_value: 0.00012,
        adjusted_p_value: 0.00036,
        correction_method: 'benjamini_hochberg',
        drift_detected: true,
        reference_sample_count: 1315,
        current_sample_count: 500,
        notes: 'Binary normalization applied',
      },
    ],
    skipped_features: [],
    schema_validation: { is_valid: true, null_counts: {} },
    schema_valid: true,
    data_quality_status: 'PASS',
    data_quality_degradation_detected: false,
    scenario_metadata: {
      title: 'Sudden Covariate Drift',
      description: 'Abrupt shift in coastal exposure features.',
    },
    limitations: ['Synthetic simulation pool only; not live production traffic.'],
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    headers: { get: () => 'application/json' },
    json: async () => body,
  } as unknown as Response;
}

describe('Stage D Synthetic Drift Experiment Frontend Integration', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('enforces explicit synthetic/not-live framing, admin session requirement, and validates sample size & seed', async () => {
    global.fetch = vi.fn(async () =>
      jsonResponse({
        provenance: 'SYNTHETIC_INDUCED',
        is_synthetic: true,
        disclaimer: 'SYNTHETIC ONLY',
        supported_scenarios: [
          'baseline_no_drift',
          'sudden_covariate_drift',
          'gradual_covariate_drift',
          'missingness_data_quality_degradation',
          'synthetic_cyclone_impact_shift',
        ],
        total_stored: 0,
        experiments: [],
      })
    );

    render(<SyntheticDriftExperimentsTab />);

    expect(
      await screen.findByText('SYNTHETIC EXPERIMENTS — NOT LIVE INFERENCE MONITORING')
    ).toBeInTheDocument();
    expect(screen.getByText(/SESSION LOCKED — TOKEN REQUIRED/)).toBeInTheDocument();

    const scenarioSelect = screen.getByLabelText('Synthetic drift scenario') as HTMLSelectElement;
    expect(Array.from(scenarioSelect.options).map((o) => o.value)).toEqual([
      'baseline_no_drift',
      'sudden_covariate_drift',
      'gradual_covariate_drift',
      'missingness_data_quality_degradation',
      'synthetic_cyclone_impact_shift',
    ]);

    const tokenInput = screen.getByLabelText('Admin or operator token') as HTMLInputElement;
    expect(tokenInput.type).toBe('password');

    const runBtn = screen.getByRole('button', { name: 'Run synthetic drift experiment' });
    expect(runBtn).toBeDisabled();

    // Enter token -> session unlocked
    fireEvent.change(tokenInput, { target: { value: 'super-secret-admin-token' } });
    expect(screen.getByText('SESSION READY (IN-MEMORY)')).toBeInTheDocument();
    expect(runBtn).not.toBeDisabled();

    // Out-of-bounds sample sizes fail validation
    const sizeInput = screen.getByLabelText('Sample size');
    fireEvent.change(sizeInput, { target: { value: '0' } });
    expect(screen.getByRole('alert')).toHaveTextContent('Sample size must be a whole integer between 1 and 5000');
    expect(runBtn).toBeDisabled();

    fireEvent.change(sizeInput, { target: { value: '5001' } });
    expect(screen.getByRole('alert')).toHaveTextContent('Sample size must be a whole integer between 1 and 5000');
    expect(runBtn).toBeDisabled();

    // Low sample size (10) is allowed with explicit safeguard notice
    fireEvent.change(sizeInput, { target: { value: '10' } });
    expect(screen.getByText(/INSUFFICIENT_SAMPLES/)).toBeInTheDocument();
    expect(runBtn).not.toBeDisabled();

    // Negative seed fails validation
    const seedInput = screen.getByLabelText('Random seed');
    fireEvent.change(seedInput, { target: { value: '-1' } });
    expect(screen.getByRole('alert')).toHaveTextContent('Random seed must be a whole integer');
    expect(runBtn).toBeDisabled();

    // Token itself must never appear in UI text or logs
    expect(document.body.textContent || '').not.toContain('super-secret-admin-token');
  });

  it('sends authenticated POST with X-Admin-Token, prevents duplicate clicks, and renders full result & history', async () => {
    const initialReport = makeReport();
    const olderReport = makeReport({
      experiment_id: 'exp_synth_1122334455667788',
      scenario_name: 'baseline_no_drift',
      dataset_drift_detected: false,
      drift_share: 0.0,
      drifted_feature_count: 0,
      drifted_features: [],
    });

    let resolvePost!: (resp: Response) => void;
    let postCount = 0;

    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/mlops/drift/experiments/') && (!init || init.method !== 'POST')) {
        return Promise.resolve(jsonResponse(olderReport));
      }
      if (url.includes('/mlops/drift/experiments') && init?.method === 'POST') {
        postCount += 1;
        return new Promise<Response>((resolve) => {
          resolvePost = resolve;
        });
      }
      return Promise.resolve(
        jsonResponse({
          provenance: 'SYNTHETIC_INDUCED',
          is_synthetic: true,
          disclaimer: 'SYNTHETIC ONLY',
          supported_scenarios: [
            'baseline_no_drift',
            'sudden_covariate_drift',
            'gradual_covariate_drift',
            'missingness_data_quality_degradation',
            'synthetic_cyclone_impact_shift',
          ],
          total_stored: postCount > 0 ? 2 : 1,
          experiments: [
            ...(postCount > 0
              ? [
                  {
                    experiment_id: initialReport.experiment_id,
                    scenario_name: initialReport.scenario_name,
                    random_seed: 77,
                    sample_size: 300,
                    timestamp_utc: initialReport.timestamp_utc,
                    provenance: 'SYNTHETIC_INDUCED',
                    is_synthetic: true,
                    evaluation_status: 'EVALUATED',
                    dataset_drift_detected: true,
                    schema_valid: true,
                    data_quality_status: 'PASS',
                    data_quality_degradation_detected: false,
                    drift_share: 0.4615,
                    drifted_feature_count: 12,
                    evaluated_feature_count: 26,
                    baseline_identifier: initialReport.baseline_identifier,
                  },
                ]
              : []),
            {
              experiment_id: olderReport.experiment_id,
              scenario_name: olderReport.scenario_name,
              random_seed: 42,
              sample_size: 500,
              timestamp_utc: olderReport.timestamp_utc,
              provenance: 'SYNTHETIC_INDUCED',
              is_synthetic: true,
              evaluation_status: 'EVALUATED',
              dataset_drift_detected: false,
              schema_valid: true,
              data_quality_status: 'PASS',
              data_quality_degradation_detected: false,
              drift_share: 0.0,
              drifted_feature_count: 0,
              evaluated_feature_count: 26,
              baseline_identifier: olderReport.baseline_identifier,
            },
          ],
        })
      );
    });
    global.fetch = fetchMock as any;

    render(<SyntheticDriftExperimentsTab />);
    expect(await screen.findByText('exp_synth_1122334455667788')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Admin or operator token'), {
      target: { value: 'ops-secret-42' },
    });
    fireEvent.change(screen.getByLabelText('Sample size'), { target: { value: '300' } });
    fireEvent.change(screen.getByLabelText('Random seed'), { target: { value: '77' } });

    const runBtn = screen.getByRole('button', { name: 'Run synthetic drift experiment' });
    // Trigger rapid duplicate clicks while POST is pending -> only 1 POST allowed
    fireEvent.click(runBtn);
    fireEvent.click(runBtn);
    expect(postCount).toBe(1);
    expect(runBtn).toBeDisabled();

    // Resolve pending POST
    resolvePost(jsonResponse(initialReport, 201));

    expect(await screen.findByText(/ID: exp_synth_aabbccddeeff0011/)).toBeInTheDocument();
    expect(screen.getByText('DRIFT DETECTED')).toBeInTheDocument();
    expect(screen.getAllByText(/46\.2%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/village-preparedness-classifier:v1.0.0/).length).toBeGreaterThan(0);
    expect(screen.getByText('— (PSI only)')).toBeInTheDocument();
    expect(screen.getByText(/3\.60e-4 \(benjamini_hochberg\)/)).toBeInTheDocument();

    // Verify request headers & URL safety
    const postCall = fetchMock.mock.calls.find((c) => c[1]?.method === 'POST')!;
    expect(String(postCall[0])).toBe('/api/mlops/drift/experiments');
    expect((postCall[1]?.headers as Record<string, string>)['X-Admin-Token']).toBe('ops-secret-42');
    expect(postCall[1]?.body).toBe(
      JSON.stringify({ scenario_name: 'sudden_covariate_drift', sample_size: 300, random_seed: 77 })
    );

    // Click View Details on older run in history
    const viewOlderBtn = screen.getByRole('button', { name: 'Inspect experiment exp_synth_1122334455667788' });
    fireEvent.click(viewOlderBtn);
    expect(await screen.findByText(/ID: exp_synth_1122334455667788/)).toBeInTheDocument();
    expect(screen.getByText('NO DATASET DRIFT')).toBeInTheDocument();
  });

  it('clearly separates missingness data-quality degradation and insufficient sample states', async () => {
    const missingnessReport = makeReport({
      experiment_id: 'exp_synth_9988776655443322',
      scenario_name: 'missingness_data_quality_degradation',
      evaluation_status: 'EVALUATED',
      dataset_drift_detected: false,
      drift_share: 0.0385,
      drifted_feature_count: 1,
      drifted_features: ['cvi_physical'],
      schema_valid: false,
      data_quality_status: 'DEGRADED',
      data_quality_degradation_detected: true,
      schema_validation: { is_valid: false, null_counts: { elevation_mean: 89, monitoring_coverage: 115 } },
    });
    const smallReport = makeReport({
      experiment_id: 'exp_synth_1010101010101010',
      scenario_name: 'sudden_covariate_drift',
      sample_size: 10,
      evaluation_status: 'INSUFFICIENT_SAMPLES',
      dataset_drift_detected: false,
      drift_share: 0.0,
      drifted_feature_count: 0,
      evaluated_feature_count: 0,
      insufficient_feature_count: 26,
      drifted_features: [],
      feature_results: [],
    });

    let callIdx = 0;
    global.fetch = vi.fn(async (_input, init) => {
      if (init?.method === 'POST') {
        callIdx += 1;
        return jsonResponse(callIdx === 1 ? missingnessReport : smallReport, 201);
      }
      return jsonResponse({
        provenance: 'SYNTHETIC_INDUCED',
        is_synthetic: true,
        disclaimer: 'SYNTHETIC ONLY',
        supported_scenarios: [
          'baseline_no_drift',
          'sudden_covariate_drift',
          'gradual_covariate_drift',
          'missingness_data_quality_degradation',
          'synthetic_cyclone_impact_shift',
        ],
        total_stored: 0,
        experiments: [],
      });
    }) as any;

    render(<SyntheticDriftExperimentsTab />);
    fireEvent.change(await screen.findByLabelText('Admin or operator token'), {
      target: { value: 'ops-secret' },
    });

    // Missingness scenario
    fireEvent.change(screen.getByLabelText('Synthetic drift scenario'), {
      target: { value: 'missingness_data_quality_degradation' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Run synthetic drift experiment' }));

    expect(await screen.findByText('Schema INVALID')).toBeInTheDocument();
    expect(screen.getByText('DQ: DEGRADED')).toBeInTheDocument();
    expect(screen.getByText('NO DATASET DRIFT')).toBeInTheDocument();
    expect(screen.getByText(/Data-Quality Degradation Without Dataset Drift/)).toBeInTheDocument();
    expect(screen.getByText(/elevation_mean=89/)).toBeInTheDocument();

    // Insufficient sample scenario (N=10)
    fireEvent.change(screen.getByLabelText('Sample size'), { target: { value: '10' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run synthetic drift experiment' }));

    expect(await screen.findByText('INSUFFICIENT SAMPLES')).toBeInTheDocument();
    expect(screen.getByText(/Minimum Sample Safeguard Active/)).toBeInTheDocument();
  });

  it('handles 401, 403, 422, 500, and 503 API errors cleanly without exposing tokens', async () => {
    const errorCases = [
      { status: 401, detail: 'Invalid authentication token.', expectedHeader: 'HTTP 401 Unauthorized' },
      { status: 403, detail: 'Insufficient role privilege.', expectedHeader: 'HTTP 403 Forbidden' },
      { status: 422, detail: 'Unsupported scenario.', expectedHeader: 'HTTP 422 Validation Error' },
      { status: 500, detail: 'Failed to persist report.', expectedHeader: 'HTTP 500 Server / Storage Error' },
      { status: 503, detail: 'Baseline unavailable.', expectedHeader: 'HTTP 503 Service Unavailable' },
    ];
    let errIdx = 0;

    global.fetch = vi.fn(async (_input, init) => {
      if (init?.method === 'POST') {
        const cur = errorCases[errIdx++];
        return jsonResponse({ detail: `${cur.detail} (echo top-secret-token)` }, cur.status);
      }
      return jsonResponse({
        provenance: 'SYNTHETIC_INDUCED',
        is_synthetic: true,
        disclaimer: 'SYNTHETIC ONLY',
        supported_scenarios: ['baseline_no_drift', 'sudden_covariate_drift', 'gradual_covariate_drift', 'missingness_data_quality_degradation', 'synthetic_cyclone_impact_shift'],
        total_stored: 0,
        experiments: [],
      });
    }) as any;

    render(<SyntheticDriftExperimentsTab />);
    fireEvent.change(await screen.findByLabelText('Admin or operator token'), {
      target: { value: 'top-secret-token' },
    });

    for (const errCase of errorCases) {
      fireEvent.click(screen.getByRole('button', { name: 'Run synthetic drift experiment' }));
      expect(await screen.findByText(new RegExp(errCase.expectedHeader))).toBeInTheDocument();
      expect(screen.getByRole('alert')).not.toHaveTextContent('top-secret-token');
      expect(screen.getByRole('alert')).toHaveTextContent('[REDACTED]');
    }
  });

  it('integrates cleanly as a dedicated tab inside MlopsView', async () => {
    global.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const u = String(input);
      if (u.includes('/mlops/drift/experiments')) {
        return jsonResponse({
          provenance: 'SYNTHETIC_INDUCED',
          is_synthetic: true,
          disclaimer: 'SYNTHETIC ONLY',
          supported_scenarios: ['baseline_no_drift', 'sudden_covariate_drift', 'gradual_covariate_drift', 'missingness_data_quality_degradation', 'synthetic_cyclone_impact_shift'],
          total_stored: 0,
          experiments: [],
        });
      }
      if (u.includes('/mlops/overview')) {
        return jsonResponse({
          generated_at_utc: '2026-12-03T00:00:00Z',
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
            prometheus: { source: 'in_process_prometheus_registry', model_loaded: true, model_info: null, http: { requests_total: 0, client_errors_4xx: 0, server_errors_5xx: 0, error_rate: null, avg_latency_ms: null, top_endpoints: {} }, inference: { requests_total: 0, success_count: 0, error_count: 0, error_rate: null, avg_latency_ms: null, predictions_by_tier: {}, boundary_cases_by_tier: {}, errors_by_type: {}, ahp_agreement_counts: {} }, has_live_http_traffic: false, has_live_inference_traffic: false },
          },
          pipeline_status: { dataset_loaded: true, surrogate_model_loaded: true, registry_verified: true, challenger_staged: false, auto_promotion_enabled: false },
        });
      }
      return jsonResponse({ available: false, models: [], prometheus: {} });
    }) as any;

    render(<MlopsView />);
    const synthTab = await screen.findByRole('tab', { name: 'Synthetic Drift Experiments' });
    fireEvent.click(synthTab);
    expect(
      await screen.findByText('SYNTHETIC EXPERIMENTS — NOT LIVE INFERENCE MONITORING')
    ).toBeInTheDocument();
  });

  it('parses string details, FastAPI 422 validation arrays, malformed bodies, and redacts tokens/paths', async () => {
    // 1. String error detail
    expect(extractMlopsErrorDetail({ detail: 'Baseline missing.' }, 503)).toBe('Baseline missing.');

    // 2. Single FastAPI validation error array entry (never [object Object])
    const single422 = extractMlopsErrorDetail(
      {
        detail: [
          {
            type: 'greater_than_equal',
            loc: ['body', 'sample_size'],
            msg: 'Input should be greater than or equal to 1',
            input: 0,
          },
        ],
      },
      422
    );
    expect(single422).toBe('sample_size: Input should be greater than or equal to 1');
    expect(single422).not.toContain('[object Object]');

    // 3. Multiple validation errors joined cleanly
    const multi422 = extractMlopsErrorDetail(
      {
        detail: [
          { loc: ['body', 'sample_size'], msg: 'must be <= 5000' },
          { loc: ['body', 'random_seed'], msg: 'must be >= 0' },
        ],
      },
      422
    );
    expect(multi422).toBe('sample_size: must be <= 5000; random_seed: must be >= 0');

    // 4. Missing or malformed detail / non-JSON response fallback
    expect(extractMlopsErrorDetail({ detail: [{ unexpected: 123 }] }, 422)).toBe('HTTP 422: Validation error');
    expect(extractMlopsErrorDetail({ unexpected: 'x' }, 500)).toBe('HTTP 500');
    expect(extractMlopsErrorDetail(null, 502)).toBe('HTTP 502');

    // 5. Token, Bearer, stack trace, and host path redaction end-to-end through runSyntheticDriftExperiment
    global.fetch = vi.fn(async () => ({
      ok: false,
      status: 422,
      statusText: 'Unprocessable Content',
      headers: { get: () => 'application/json' },
      json: async () => ({
        detail: [
          {
            loc: ['body', 'sample_size'],
            msg: 'Invalid token secret-abc-123 near /home/bhavanish/repo/secret.json\nTraceback (most recent call last):\nFile "/app/main.py", line 1',
          },
        ],
      }),
    })) as any;

    let caught: unknown;
    try {
      await runSyntheticDriftExperiment(
        { scenario_name: 'baseline_no_drift', sample_size: 100, random_seed: 42 },
        'secret-abc-123'
      );
    } catch (e) {
      caught = e;
    }
    expect(caught).toBeInstanceOf(MlopsApiError);
    const err = caught as MlopsApiError;
    expect(err.status).toBe(422);
    expect(err.detail).toContain('sample_size:');
    expect(err.detail).toContain('[REDACTED]');
    expect(err.detail).toContain('[PATH_REDACTED]');
    expect(err.detail).not.toContain('secret-abc-123');
    expect(err.detail).not.toContain('/home/bhavanish');
    expect(err.detail).not.toContain('Traceback');
  });
});
