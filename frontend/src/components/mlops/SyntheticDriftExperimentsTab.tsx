import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  FlaskConical,
  KeyRound,
  Loader2,
  Lock,
  Play,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import {
  MlopsApiError,
  fetchSyntheticDriftExperimentDetail,
  fetchSyntheticDriftExperiments,
  runSyntheticDriftExperiment,
} from '../../services/mlopsApi';
import {
  SyntheticDriftExperimentListResponse,
  SyntheticDriftExperimentReport,
  SyntheticScenarioId,
} from '../../types/mlops';
import { ProvenanceBadge, StatusPill, fmtNum, fmtPct, fmtUtc } from './MlopsShared';

interface ScenarioOptionMeta {
  id: SyntheticScenarioId;
  label: string;
  summary: string;
}

const SCENARIO_OPTIONS: ScenarioOptionMeta[] = [
  {
    id: 'baseline_no_drift',
    label: 'Baseline — No Drift (i.i.d. Reference Resample)',
    summary: 'Uniform bootstrap resampling from Stage 1 training pool; verifies nominal non-drift behavior.',
  },
  {
    id: 'sudden_covariate_drift',
    label: 'Sudden Covariate Drift — Coastal & Demographic Shift',
    summary: 'Abrupt shift across coastal exposure, elevation, vulnerability indices, and travel distances.',
  },
  {
    id: 'gradual_covariate_drift',
    label: 'Gradual Covariate Drift — Multi-Quarter Accessibility Decay',
    summary: 'Progressive shift degrading road/water connectivity, facility counts, and bus access.',
  },
  {
    id: 'missingness_data_quality_degradation',
    label: 'Missingness & Data-Quality Degradation',
    summary: 'Injects 12%–20% NaN missingness across 6 indicators to test schema gating separately from drift.',
  },
  {
    id: 'synthetic_cyclone_impact_shift',
    label: 'Synthetic Cyclone-Impact Stress Shift',
    summary: 'Hypothetical severe infrastructure disruption across binary and continuous features.',
  },
];

const SUPPORTED_SCENARIO_SET = new Set<string>(SCENARIO_OPTIONS.map((s) => s.id));
const MIN_SAMPLE_SIZE = 1;
const MAX_SAMPLE_SIZE = 5000;
const MAX_RANDOM_SEED = 2147483647;

function formatApiFailure(err: unknown, adminToken: string): { statusLabel: string; message: string } {
  const raw = err instanceof Error ? err.message : 'Unexpected request failure.';
  const trimmedToken = adminToken.trim();
  const safeRaw = trimmedToken && raw.includes(trimmedToken) ? raw.split(trimmedToken).join('[REDACTED]') : raw;

  if (err instanceof MlopsApiError) {
    if (err.status === 401) {
      return {
        statusLabel: 'HTTP 401 Unauthorized',
        message: `${safeRaw} Verify your admin or operator token before triggering experiments.`,
      };
    }
    if (err.status === 403) {
      return {
        statusLabel: 'HTTP 403 Forbidden',
        message: `${safeRaw} Triggering requires an admin or operator role with RBAC configured on the API.`,
      };
    }
    if (err.status === 422) {
      return {
        statusLabel: 'HTTP 422 Validation Error',
        message: safeRaw,
      };
    }
    if (err.status === 503) {
      return {
        statusLabel: 'HTTP 503 Service Unavailable',
        message: `${safeRaw} Persisted Stage 1 baseline or reference dataset is unavailable or failed verification.`,
      };
    }
    if (err.status >= 500) {
      return {
        statusLabel: `HTTP ${err.status} Server / Storage Error`,
        message: safeRaw,
      };
    }
    return { statusLabel: `HTTP ${err.status}`, message: safeRaw };
  }

  return { statusLabel: 'Request Failed', message: safeRaw };
}

function formatPValue(val: number | null | undefined): string {
  if (val === null || val === undefined) return '— (PSI only)';
  if (val === 0) return '< 1e-6';
  return val < 0.001 ? val.toExponential(2) : val.toFixed(4);
}

export const SyntheticDriftExperimentsTab: React.FC = () => {
  const [adminToken, setAdminToken] = useState<string>('');
  const [scenario, setScenario] = useState<SyntheticScenarioId>('sudden_covariate_drift');
  const [sampleSizeInput, setSampleSizeInput] = useState<string>('500');
  const [seedInput, setSeedInput] = useState<string>('42');

  const [running, setRunning] = useState<boolean>(false);
  const runInFlightRef = useRef<boolean>(false);

  const [historyLoading, setHistoryLoading] = useState<boolean>(true);
  const [detailLoadingId, setDetailLoadingId] = useState<string | null>(null);
  const detailInFlightRef = useRef<boolean>(false);

  const [historyData, setHistoryData] = useState<SyntheticDriftExperimentListResponse | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const [activeReport, setActiveReport] = useState<SyntheticDriftExperimentReport | null>(null);
  const [runError, setRunError] = useState<{ statusLabel: string; message: string } | null>(null);
  const [detailError, setDetailError] = useState<{ statusLabel: string; message: string } | null>(null);
  const [onlyDriftedFeatures, setOnlyDriftedFeatures] = useState<boolean>(false);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const resp = await fetchSyntheticDriftExperiments(20);
      setHistoryData(resp);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load synthetic drift experiment history.';
      setHistoryError(msg);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const parsedSampleSize = Number(sampleSizeInput);
  const parsedSeed = Number(seedInput);

  const validationError = useMemo(() => {
    if (!SUPPORTED_SCENARIO_SET.has(scenario)) {
      return `Unsupported scenario '${scenario}'. Select one of the five supported scenarios.`;
    }
    if (
      sampleSizeInput.trim() === '' ||
      !Number.isInteger(parsedSampleSize) ||
      parsedSampleSize < MIN_SAMPLE_SIZE ||
      parsedSampleSize > MAX_SAMPLE_SIZE
    ) {
      return `Sample size must be a whole integer between ${MIN_SAMPLE_SIZE} and ${MAX_SAMPLE_SIZE}.`;
    }
    if (
      seedInput.trim() === '' ||
      !Number.isInteger(parsedSeed) ||
      parsedSeed < 0 ||
      parsedSeed > MAX_RANDOM_SEED
    ) {
      return `Random seed must be a whole integer between 0 and ${MAX_RANDOM_SEED}.`;
    }
    return null;
  }, [scenario, sampleSizeInput, parsedSampleSize, seedInput, parsedSeed]);

  const hasSessionToken = adminToken.trim().length > 0;
  const availableScenarioOptions = useMemo(() => {
    const apiSupported = historyData?.supported_scenarios;
    if (!apiSupported || apiSupported.length === 0) return SCENARIO_OPTIONS;
    const allowed = new Set(apiSupported);
    const filtered = SCENARIO_OPTIONS.filter((opt) => allowed.has(opt.id));
    return filtered.length > 0 ? filtered : SCENARIO_OPTIONS;
  }, [historyData]);

  const selectedScenarioMeta = useMemo(
    () => SCENARIO_OPTIONS.find((opt) => opt.id === scenario) || SCENARIO_OPTIONS[0],
    [scenario]
  );

  const handleRunExperiment = async (e: React.FormEvent) => {
    e.preventDefault();
    if (runInFlightRef.current || validationError || !hasSessionToken) {
      return;
    }

    runInFlightRef.current = true;
    setRunning(true);
    setRunError(null);
    setDetailError(null);

    try {
      const report = await runSyntheticDriftExperiment(
        {
          scenario_name: scenario,
          sample_size: parsedSampleSize,
          random_seed: parsedSeed,
        },
        adminToken
      );
      setActiveReport(report);
      await loadHistory();
    } catch (err) {
      setRunError(formatApiFailure(err, adminToken));
    } finally {
      runInFlightRef.current = false;
      setRunning(false);
    }
  };

  const handleSelectHistoryRun = async (experimentId: string) => {
    if (detailInFlightRef.current) return;
    detailInFlightRef.current = true;
    setDetailLoadingId(experimentId);
    setDetailError(null);

    try {
      const detail = await fetchSyntheticDriftExperimentDetail(experimentId);
      setActiveReport(detail);
    } catch (err) {
      setDetailError(formatApiFailure(err, adminToken));
    } finally {
      detailInFlightRef.current = false;
      setDetailLoadingId(null);
    }
  };

  const visibleFeatures = useMemo(() => {
    if (!activeReport) return [];
    const list = activeReport.feature_results || [];
    return onlyDriftedFeatures ? list.filter((f) => f.drift_detected) : list;
  }, [activeReport, onlyDriftedFeatures]);

  const nullCountsList = useMemo(() => {
    const nc = activeReport?.schema_validation?.null_counts;
    if (!nc || typeof nc !== 'object') return [];
    return Object.entries(nc as Record<string, number>).filter(([, v]) => Number(v) > 0);
  }, [activeReport]);

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Prominent Synthetic / Non-Live Governance Banner */}
      <section
        aria-label="Synthetic experiments disclaimer"
        className="cx-card cx-glass"
        style={{
          borderColor: 'rgba(245,169,74,.52)',
          background: 'rgba(245,169,74,.11)',
          display: 'grid',
          gap: 8,
        }}
      >
        <div className="cx-between" style={{ flexWrap: 'wrap', gap: 10 }}>
          <div className="cx-row" style={{ gap: 10, flexWrap: 'wrap' }}>
            <FlaskConical size={18} color="#FFD294" aria-hidden="true" />
            <h3 style={{ margin: 0, fontSize: 15, fontWeight: 800, letterSpacing: '.02em', color: '#FFD294' }}>
              SYNTHETIC EXPERIMENTS — NOT LIVE INFERENCE MONITORING
            </h3>
          </div>
          <div className="cx-row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <ProvenanceBadge kind="SYNTHETIC" text="SYNTHETIC_INDUCED" />
            <StatusPill tone="neutral" label="Stage 1 Reference Pool Only" />
          </div>
        </div>
        <p style={{ margin: 0, fontSize: 12.5, color: 'rgba(255,255,255,.86)', lineHeight: 1.55 }}>
          Controlled experiments intentionally generate <b>synthetic perturbed data</b> from the Stage 1 reference
          training pool and evaluate distributional shifts against the persisted baseline artifact. Results never
          represent live <code>/api/models/predict</code> production traffic, never collect live user payloads, and do
          not modify active models or registry state.
        </p>
      </section>

      {/* Experiment Configuration & RBAC Session Form */}
      <section aria-label="Run synthetic drift experiment" className="cx-card cx-glass" style={{ display: 'grid', gap: 14 }}>
        <div className="cx-between" style={{ flexWrap: 'wrap', gap: 10 }}>
          <div>
            <div className="cx-label">Controlled Synthetic Experiment Runner (Stage B API)</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Authorize with an admin or operator session token to execute <code>POST /api/mlops/drift/experiments</code>.
            </div>
          </div>
          <StatusPill
            tone={hasSessionToken ? 'ok' : 'warn'}
            label={hasSessionToken ? 'SESSION READY (IN-MEMORY)' : 'SESSION LOCKED — TOKEN REQUIRED'}
          />
        </div>

        {/* Auth Session Control Bar */}
        <div
          style={{
            padding: 12,
            borderRadius: 14,
            background: 'rgba(255,255,255,.05)',
            border: '1px solid var(--line-soft)',
            display: 'grid',
            gap: 8,
          }}
        >
          <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8 }}>
            <label
              htmlFor="synth-admin-token"
              className="cx-row"
              style={{ gap: 6, fontSize: 12, fontWeight: 700, color: 'rgba(255,255,255,.88)' }}
            >
              {hasSessionToken ? <KeyRound size={14} color="#9BE7D8" /> : <Lock size={14} color="#FFD294" />}
              <span>Admin / Operator Session Token</span>
            </label>
            {hasSessionToken && (
              <button
                type="button"
                className="cx-btn"
                style={{ padding: '5px 10px', fontSize: 11.5 }}
                onClick={() => setAdminToken('')}
                disabled={running}
              >
                Clear Token
              </button>
            )}
          </div>
          <input
            id="synth-admin-token"
            type="password"
            autoComplete="off"
            spellCheck={false}
            aria-label="Admin or operator token"
            className="cx-input"
            placeholder="Enter admin or operator RBAC token (stored in memory only, sent via X-Admin-Token)"
            value={adminToken}
            onChange={(e) => setAdminToken(e.target.value)}
            disabled={running}
            style={{ width: '100%' }}
          />
          <div style={{ fontSize: 11.5, color: 'rgba(255,255,255,.64)' }}>
            Token stays masked in component memory only—never written to disk, storage, URLs, or UI logs.
          </div>
        </div>

        {/* Scenario, Sample Size & Seed Controls */}
        <form onSubmit={handleRunExperiment} noValidate style={{ display: 'grid', gap: 12 }}>
          <div
            className="cx-grid"
            style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12, alignItems: 'end' }}
          >
            <div style={{ display: 'grid', gap: 6 }}>
              <label htmlFor="synth-scenario-select" className="cx-label">
                Drift Scenario
              </label>
              <select
                id="synth-scenario-select"
                aria-label="Synthetic drift scenario"
                className="cx-input"
                value={scenario}
                onChange={(e) => setScenario(e.target.value as SyntheticScenarioId)}
                disabled={running}
                style={{ width: '100%' }}
              >
                {availableScenarioOptions.map((opt) => (
                  <option key={opt.id} value={opt.id} style={{ background: '#172b2c', color: '#fff' }}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div style={{ display: 'grid', gap: 6 }}>
              <label htmlFor="synth-sample-size" className="cx-label">
                Sample Size (1–5000)
              </label>
              <input
                id="synth-sample-size"
                type="number"
                min={MIN_SAMPLE_SIZE}
                max={MAX_SAMPLE_SIZE}
                step={1}
                aria-label="Sample size"
                className="cx-input cx-mono"
                value={sampleSizeInput}
                onChange={(e) => setSampleSizeInput(e.target.value)}
                disabled={running}
                style={{ width: '100%' }}
              />
            </div>

            <div style={{ display: 'grid', gap: 6 }}>
              <label htmlFor="synth-random-seed" className="cx-label">
                Random Seed (0–2147483647)
              </label>
              <input
                id="synth-random-seed"
                type="number"
                min={0}
                max={MAX_RANDOM_SEED}
                step={1}
                aria-label="Random seed"
                className="cx-input cx-mono"
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value)}
                disabled={running}
                style={{ width: '100%' }}
              />
            </div>

            <div>
              <button
                type="submit"
                className="cx-btn primary"
                disabled={running || Boolean(validationError) || !hasSessionToken}
                aria-label="Run synthetic drift experiment"
                style={{ width: '100%', justifyContent: 'center', height: 40 }}
              >
                {running ? <Loader2 size={15} className="cx-spin" /> : <Play size={15} />}
                <span>{running ? 'Running Experiment…' : 'Run Synthetic Experiment'}</span>
              </button>
            </div>
          </div>

          <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
            <b>Selected Scenario ({selectedScenarioMeta.id}):</b> {selectedScenarioMeta.summary}
          </div>

          {!validationError && parsedSampleSize < 20 && (
            <div
              role="note"
              style={{
                padding: '8px 12px',
                borderRadius: 10,
                background: 'rgba(245,169,74,.14)',
                border: '1px solid rgba(245,169,74,.4)',
                fontSize: 12,
                color: '#FFD294',
              }}
            >
              Sample size below 20 triggers Stage A minimum-sample protection (<code>INSUFFICIENT_SAMPLES</code>).
            </div>
          )}

          {validationError && (
            <div
              role="alert"
              style={{
                padding: '9px 12px',
                borderRadius: 10,
                background: 'rgba(255,107,94,.16)',
                border: '1px solid rgba(255,107,94,.45)',
                fontSize: 12.5,
                color: '#FFACA4',
              }}
            >
              {validationError}
            </div>
          )}
        </form>

        {/* Execution Status / Error Callout */}
        {running && (
          <div
            role="status"
            aria-live="polite"
            className="cx-row"
            style={{
              padding: '10px 12px',
              borderRadius: 12,
              background: 'rgba(110,195,245,.12)',
              border: '1px solid rgba(110,195,245,.38)',
              gap: 8,
              fontSize: 12.5,
            }}
          >
            <Loader2 size={15} className="cx-spin" />
            <span>
              Executing controlled synthetic experiment (<code>{scenario}</code>, N={sampleSizeInput}, seed={seedInput})…
            </span>
          </div>
        )}

        {runError && (
          <div
            role="alert"
            aria-live="assertive"
            style={{
              padding: 12,
              borderRadius: 12,
              background: 'rgba(255,107,94,.14)',
              border: '1px solid rgba(255,107,94,.45)',
              display: 'grid',
              gap: 4,
            }}
          >
            <div className="cx-row" style={{ gap: 8, fontWeight: 700, color: '#FFACA4', fontSize: 13 }}>
              <ShieldAlert size={16} />
              <span>Experiment Execution Failed ({runError.statusLabel})</span>
            </div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.88)' }}>{runError.message}</div>
          </div>
        )}
      </section>

      {/* Active / Selected Experiment Result Detail */}
      {detailError && (
        <div
          role="alert"
          style={{
            padding: 12,
            borderRadius: 12,
            background: 'rgba(255,107,94,.14)',
            border: '1px solid rgba(255,107,94,.45)',
            fontSize: 12.5,
          }}
        >
          <b>Failed to Load Experiment Report ({detailError.statusLabel}):</b> {detailError.message}
        </div>
      )}

      {activeReport && (
        <section aria-label="Synthetic drift experiment results" className="cx-card cx-glass" style={{ display: 'grid', gap: 14 }}>
          <div className="cx-between" style={{ flexWrap: 'wrap', gap: 10 }}>
            <div>
              <div className="cx-label">Controlled Synthetic Experiment Result</div>
              <h3 style={{ margin: '4px 0 0', fontSize: 16 }}>
                <span className="cx-mono">{activeReport.scenario_name}</span>
              </h3>
              <div className="cx-mono" style={{ fontSize: 11.5, color: 'rgba(255,255,255,.68)', marginTop: 4 }}>
                ID: {activeReport.experiment_id} · Run: {fmtUtc(activeReport.timestamp_utc)}
              </div>
            </div>
            <div className="cx-row" style={{ gap: 6, flexWrap: 'wrap' }}>
              <ProvenanceBadge kind="SYNTHETIC" text={`${activeReport.provenance} · is_synthetic=${String(activeReport.is_synthetic)}`} />
              <StatusPill tone="neutral" label={`N=${activeReport.sample_size} · seed=${activeReport.random_seed}`} />
            </div>
          </div>

          {/* 4-Card Distinction: Statistical Drift vs Data Quality vs Coverage vs Execution Context */}
          <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
            {/* Card 1: Statistical Drift */}
            <div style={{ padding: 14, borderRadius: 14, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)', display: 'grid', gap: 6 }}>
              <div className="cx-between">
                <span className="cx-label">Statistical Drift</span>
                <StatusPill
                  tone={
                    activeReport.evaluation_status === 'INSUFFICIENT_SAMPLES'
                      ? 'neutral'
                      : activeReport.dataset_drift_detected
                        ? 'warn'
                        : 'ok'
                  }
                  label={
                    activeReport.evaluation_status === 'INSUFFICIENT_SAMPLES'
                      ? 'INSUFFICIENT SAMPLES'
                      : activeReport.dataset_drift_detected
                        ? 'DRIFT DETECTED'
                        : 'NO DATASET DRIFT'
                  }
                />
              </div>
              <div className="cx-mono" style={{ fontSize: 20, fontWeight: 700 }}>
                {fmtPct(activeReport.drift_share, 1)}{' '}
                <span style={{ fontSize: 12, fontWeight: 500, color: 'rgba(255,255,255,.7)' }}>
                  ({activeReport.drifted_feature_count}/{activeReport.evaluated_feature_count} features)
                </span>
              </div>
              <div style={{ fontSize: 11.5, color: 'rgba(255,255,255,.72)' }}>
                Evaluation: <code>{activeReport.evaluation_status}</code> · Threshold:{' '}
                <code>{fmtPct(activeReport.drift_threshold, 0)}</code> · Correction:{' '}
                <code>{activeReport.correction_method || 'none'}</code>
              </div>
            </div>

            {/* Card 2: Data Quality & Schema Validation */}
            <div
              style={{
                padding: 14,
                borderRadius: 14,
                background: activeReport.data_quality_degradation_detected
                  ? 'rgba(255,107,94,.11)'
                  : 'rgba(255,255,255,.05)',
                border: activeReport.data_quality_degradation_detected
                  ? '1px solid rgba(255,107,94,.42)'
                  : '1px solid var(--line-soft)',
                display: 'grid',
                gap: 6,
              }}
            >
              <div className="cx-between">
                <span className="cx-label">Schema &amp; Data Quality</span>
                <StatusPill
                  tone={activeReport.schema_valid ? 'ok' : 'bad'}
                  label={`DQ: ${activeReport.data_quality_status}`}
                />
              </div>
              <div className="cx-mono" style={{ fontSize: 20, fontWeight: 700 }}>
                {activeReport.schema_valid ? 'Schema VALID' : 'Schema INVALID'}
              </div>
              <div style={{ fontSize: 11.5, color: 'rgba(255,255,255,.74)' }}>
                <code>schema_valid={String(activeReport.schema_valid)}</code> ·{' '}
                <code>data_quality_degradation_detected={String(activeReport.data_quality_degradation_detected)}</code>
              </div>
            </div>

            {/* Card 3: Sample & Feature Coverage */}
            <div style={{ padding: 14, borderRadius: 14, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)', display: 'grid', gap: 6 }}>
              <div className="cx-between">
                <span className="cx-label">Feature &amp; Sample Coverage</span>
                <StatusPill
                  tone={activeReport.insufficient_feature_count > 0 ? 'warn' : 'ok'}
                  label={`${activeReport.evaluated_feature_count}/${activeReport.requested_features_count} Evaluated`}
                />
              </div>
              <div className="cx-mono" style={{ fontSize: 16, fontWeight: 700 }}>
                {activeReport.numerical_features_evaluated} num · {activeReport.categorical_features_evaluated} cat
              </div>
              <div style={{ fontSize: 11.5, color: 'rgba(255,255,255,.72)' }}>
                Insufficient features: <code>{activeReport.insufficient_feature_count}</code> · Min samples:{' '}
                <code>{activeReport.min_samples_required}</code> · Min coverage:{' '}
                <code>{fmtPct(activeReport.min_evaluated_ratio, 0)}</code>
              </div>
            </div>

            {/* Card 4: Baseline Provenance */}
            <div style={{ padding: 14, borderRadius: 14, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)', display: 'grid', gap: 6 }}>
              <div className="cx-between">
                <span className="cx-label">Baseline Provenance</span>
                <ProvenanceBadge kind="REGISTRY" text={`Stage 1 · v${activeReport.baseline_version}`} />
              </div>
              <div className="cx-mono" style={{ fontSize: 12.5, fontWeight: 700, wordBreak: 'break-all' }}>
                {activeReport.baseline_identifier}
              </div>
              <div
                className="cx-mono"
                title={activeReport.baseline_artifact_checksum}
                style={{ fontSize: 11, color: 'rgba(255,255,255,.72)' }}
              >
                SHA256: {activeReport.baseline_artifact_checksum.slice(0, 16)}…
              </div>
            </div>
          </div>

          {/* Explicit Distinction Callouts */}
          {activeReport.evaluation_status === 'INSUFFICIENT_SAMPLES' && (
            <div
              role="note"
              style={{
                padding: 12,
                borderRadius: 12,
                background: 'rgba(110,195,245,.12)',
                border: '1px solid rgba(110,195,245,.38)',
                fontSize: 12.5,
                lineHeight: 1.5,
              }}
            >
              <b>Minimum Sample Safeguard Active (<code>INSUFFICIENT_SAMPLES</code>):</b> Valid sample count ({activeReport.sample_size}) or evaluated feature coverage fell below Stage A thresholds (<code>min_samples_required={activeReport.min_samples_required}</code>). Statistical drift detection was withheld rather than falsely claiming nominal stability.
            </div>
          )}

          {activeReport.data_quality_degradation_detected && !activeReport.dataset_drift_detected && (
            <div
              role="note"
              style={{
                padding: 12,
                borderRadius: 12,
                background: 'rgba(255,107,94,.12)',
                border: '1px solid rgba(255,107,94,.42)',
                fontSize: 12.5,
                lineHeight: 1.5,
              }}
            >
              <AlertTriangle size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} color="#FFACA4" />
              <b>Data-Quality Degradation Without Dataset Drift:</b> Schema validation failed (<code>schema_valid=false</code>, <code>data_quality_status=DEGRADED</code>), even though non-null remaining observations did not exceed the 33% statistical drift share threshold. <b>Do not interpret this batch as healthy.</b>
              {nullCountsList.length > 0 && (
                <div className="cx-mono" style={{ marginTop: 6, fontSize: 11.5, color: '#FFD294' }}>
                  Null counts: {nullCountsList.map(([feat, cnt]) => `${feat}=${cnt}`).join(', ')}
                </div>
              )}
            </div>
          )}

          {activeReport.dataset_drift_detected && (
            <div
              role="note"
              style={{
                padding: 12,
                borderRadius: 12,
                background: 'rgba(245,169,74,.12)',
                border: '1px solid rgba(245,169,74,.4)',
                fontSize: 12.5,
              }}
            >
              <b>Statistical Drift Detected (Synthetic):</b> {activeReport.drifted_feature_count} features crossed alert thresholds:{' '}
              <span className="cx-mono">{activeReport.drifted_features.join(', ')}</span>
            </div>
          )}

          {!activeReport.dataset_drift_detected &&
            !activeReport.data_quality_degradation_detected &&
            activeReport.evaluation_status === 'EVALUATED' && (
              <div
                className="cx-row"
                style={{
                  padding: 10,
                  borderRadius: 12,
                  background: 'rgba(95,211,154,.1)',
                  border: '1px solid rgba(95,211,154,.35)',
                  gap: 8,
                  fontSize: 12.5,
                }}
              >
                <CheckCircle2 size={15} color="#9BE7D8" />
                <span>
                  Synthetic batch matches the persisted Stage 1 baseline within configured statistical and schema gates (synthetic verification only).
                </span>
              </div>
            )}

          {/* Per-Feature Drift Table */}
          <div style={{ display: 'grid', gap: 10 }}>
            <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="cx-label">
                Per-Feature Statistical Results ({visibleFeatures.length} shown of {activeReport.feature_results.length})
              </div>
              <div className="cx-row" style={{ gap: 6 }}>
                <button
                  type="button"
                  className={`cx-btn${!onlyDriftedFeatures ? ' primary' : ''}`}
                  style={{ padding: '5px 10px', fontSize: 11.5 }}
                  onClick={() => setOnlyDriftedFeatures(false)}
                >
                  All Features ({activeReport.feature_results.length})
                </button>
                <button
                  type="button"
                  className={`cx-btn${onlyDriftedFeatures ? ' primary' : ''}`}
                  style={{ padding: '5px 10px', fontSize: 11.5 }}
                  onClick={() => setOnlyDriftedFeatures(true)}
                >
                  Drifted Only ({activeReport.drifted_feature_count})
                </button>
              </div>
            </div>

            <div style={{ overflowX: 'auto', maxHeight: 360 }}>
              <table className="cx-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Type</th>
                    <th>Method</th>
                    <th>Status</th>
                    <th>Ref / Cur N</th>
                    <th>PSI</th>
                    <th>Statistic</th>
                    <th>p-value</th>
                    <th>Adjusted p (FDR)</th>
                    <th>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleFeatures.length === 0 ? (
                    <tr style={{ cursor: 'default' }}>
                      <td colSpan={10} style={{ textAlign: 'center', color: 'rgba(255,255,255,.65)' }}>
                        No drifted features matched the current filter.
                      </td>
                    </tr>
                  ) : (
                    visibleFeatures.map((f) => (
                      <tr key={f.feature} style={{ cursor: 'default' }}>
                        <td className="cx-mono">{f.feature}</td>
                        <td className="cx-mono">{f.feature_type}</td>
                        <td className="cx-mono" style={{ fontSize: 11.5 }}>{f.test_method}</td>
                        <td className="cx-mono" style={{ fontSize: 11.5 }}>{f.status}</td>
                        <td className="cx-mono">{f.reference_sample_count} / {f.current_sample_count}</td>
                        <td className="cx-mono">{fmtNum(f.psi, 4)}</td>
                        <td className="cx-mono">{fmtNum(f.statistic, 4)}</td>
                        <td className="cx-mono">{formatPValue(f.p_value)}</td>
                        <td className="cx-mono">
                          {f.adjusted_p_value !== null && f.adjusted_p_value !== undefined
                            ? `${formatPValue(f.adjusted_p_value)} (${f.correction_method || 'fdr'})`
                            : '—'}
                        </td>
                        <td>
                          <StatusPill
                            tone={
                              f.status === 'INSUFFICIENT_SAMPLES'
                                ? 'neutral'
                                : f.drift_detected
                                  ? 'warn'
                                  : 'ok'
                            }
                            label={
                              f.status === 'INSUFFICIENT_SAMPLES'
                                ? 'INSUFFICIENT'
                                : f.drift_detected
                                  ? 'DRIFT'
                                  : 'STABLE'
                            }
                          />
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Provenance Disclaimer & Limitations */}
          <div
            style={{
              padding: 12,
              borderRadius: 12,
              background: 'rgba(255,255,255,.04)',
              border: '1px solid var(--line-soft)',
              fontSize: 12,
              color: 'rgba(255,255,255,.76)',
              display: 'grid',
              gap: 6,
            }}
          >
            <div>
              <b>Disclaimer:</b> {activeReport.disclaimer}
            </div>
            {activeReport.limitations?.length > 0 && (
              <ul style={{ margin: 0, paddingLeft: 18, display: 'grid', gap: 3 }}>
                {activeReport.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            )}
          </div>
        </section>
      )}

      {/* Previous Controlled Experiment Runs History */}
      <section aria-label="Previous synthetic drift experiment runs" className="cx-card cx-glass" style={{ display: 'grid', gap: 12 }}>
        <div className="cx-between" style={{ flexWrap: 'wrap', gap: 10 }}>
          <div>
            <div className="cx-label">Previous Synthetic Drift Experiment Runs</div>
            <div style={{ fontSize: 12, color: 'rgba(255,255,255,.68)', marginTop: 2 }}>
              Bounded stored Stage B runs (<code>{historyData?.provenance || 'SYNTHETIC_INDUCED'}</code>). Click any run to inspect its full report.
            </div>
          </div>
          <button
            type="button"
            className="cx-btn"
            onClick={loadHistory}
            disabled={historyLoading}
            aria-label="Refresh synthetic experiment history"
          >
            <RefreshCw size={14} className={historyLoading ? 'cx-spin' : ''} />
            <span>Refresh History</span>
          </button>
        </div>

        {historyError && (
          <div
            role="alert"
            style={{
              padding: 10,
              borderRadius: 10,
              background: 'rgba(255,107,94,.14)',
              border: '1px solid rgba(255,107,94,.4)',
              fontSize: 12.5,
              color: '#FFACA4',
            }}
          >
            Failed to load stored experiment history: {historyError}
          </div>
        )}

        {historyLoading && !historyData ? (
          <div className="cx-row" style={{ gap: 8, fontSize: 12.5, color: 'rgba(255,255,255,.75)' }}>
            <Loader2 size={15} className="cx-spin" />
            <span>Loading stored synthetic drift experiments…</span>
          </div>
        ) : (historyData?.experiments.length || 0) === 0 ? (
          <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.68)' }}>
            No synthetic drift experiments stored yet. Run one above to generate an experiment report.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="cx-table">
              <thead>
                <tr>
                  <th>Experiment ID</th>
                  <th>Scenario</th>
                  <th>N / Seed</th>
                  <th>Eval Status</th>
                  <th>Drift</th>
                  <th>Data Quality</th>
                  <th>Share</th>
                  <th>Timestamp</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {historyData!.experiments.map((item) => {
                  const isActive = activeReport?.experiment_id === item.experiment_id;
                  const isLoadingDetail = detailLoadingId === item.experiment_id;
                  return (
                    <tr
                      key={item.experiment_id}
                      style={{
                        background: isActive ? 'rgba(155,231,216,.12)' : undefined,
                        cursor: 'default',
                      }}
                    >
                      <td className="cx-mono" style={{ fontSize: 11.5 }}>{item.experiment_id}</td>
                      <td className="cx-mono" style={{ fontSize: 12 }}>{item.scenario_name}</td>
                      <td className="cx-mono">{item.sample_size} / {item.random_seed}</td>
                      <td className="cx-mono" style={{ fontSize: 11.5 }}>{item.evaluation_status}</td>
                      <td>
                        <StatusPill
                          tone={
                            item.evaluation_status === 'INSUFFICIENT_SAMPLES'
                              ? 'neutral'
                              : item.dataset_drift_detected
                                ? 'warn'
                                : 'ok'
                          }
                          label={
                            item.evaluation_status === 'INSUFFICIENT_SAMPLES'
                              ? 'INSUFFICIENT'
                              : item.dataset_drift_detected
                                ? `DRIFT (${item.drifted_feature_count})`
                                : 'NO DRIFT'
                          }
                        />
                      </td>
                      <td>
                        <StatusPill
                          tone={item.schema_valid ? 'ok' : 'bad'}
                          label={item.data_quality_status}
                        />
                      </td>
                      <td className="cx-mono">{fmtPct(item.drift_share, 1)}</td>
                      <td className="cx-mono" style={{ fontSize: 11.5 }}>{fmtUtc(item.timestamp_utc)}</td>
                      <td>
                        <button
                          type="button"
                          className="cx-btn"
                          style={{ padding: '5px 10px', fontSize: 11.5 }}
                          onClick={() => handleSelectHistoryRun(item.experiment_id)}
                          disabled={Boolean(detailLoadingId)}
                          aria-label={`Inspect experiment ${item.experiment_id}`}
                        >
                          {isLoadingDetail ? <Loader2 size={13} className="cx-spin" /> : <Eye size={13} />}
                          <span>View Details</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
