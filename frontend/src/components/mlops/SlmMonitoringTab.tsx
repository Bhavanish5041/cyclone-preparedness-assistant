import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  ExternalLink,
  GitCompare,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  compareSlmEvaluations,
  fetchSlmEvaluationDetail,
  fetchSlmHealth,
  fetchSlmJobStatus,
  fetchSlmMetrics,
  fetchSlmOverview,
  startSlmEvaluation,
} from '../../services/mlopsApi';
import {
  SlmEvaluationCompareData,
  SlmEvaluationJobStatus,
  SlmOverviewData,
} from '../../types/mlops';
import {
  ProvenanceBadge,
  StatusPill,
  UnavailableCard,
  fmtNum,
  fmtPct,
  fmtSigned,
  fmtUtc,
  mlopsChartTip,
} from './MlopsShared';

function healthTone(status?: string): 'ok' | 'warn' | 'bad' | 'neutral' {
  if (status === 'AVAILABLE') return 'ok';
  if (status === 'MODEL_NOT_FOUND') return 'warn';
  if (status === 'UNAVAILABLE') return 'bad';
  return 'neutral';
}

export const SlmMonitoringTab: React.FC = () => {
  const [loading, setLoading] = useState(true);
  const [refreshingHealth, setRefreshingHealth] = useState(false);
  const [refreshingMetrics, setRefreshingMetrics] = useState(false);
  const [overview, setOverview] = useState<SlmOverviewData | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [preset, setPreset] = useState<'quick_15' | 'standard_30' | 'full_60'>('quick_15');
  const [wandbMode, setWandbMode] = useState<'offline' | 'online' | 'disabled'>('offline');
  const [jobStatus, setJobStatus] = useState<SlmEvaluationJobStatus | null>(null);
  const [jobFeedback, setJobFeedback] = useState<{ tone: 'ok' | 'warn' | 'bad'; text: string } | null>(null);

  const [runA, setRunA] = useState<string>('');
  const [runB, setRunB] = useState<string>('');
  const [compareResult, setCompareResult] = useState<SlmEvaluationCompareData | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [comparing, setComparing] = useState(false);

  const [selectedDetail, setSelectedDetail] = useState<Record<string, any> | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const loadOverview = useCallback(async (forceRefresh = false) => {
    if (!overview) setLoading(true);
    try {
      const data = await fetchSlmOverview(forceRefresh);
      setOverview(data);
      setLoadError(null);
      setJobStatus(data.runner_status);
      const runs = data.history_summary?.latest_runs || [];
      if (runs.length >= 2) {
        setRunB((prev) => prev || String(runs[0].run_id || ''));
        setRunA((prev) => prev || String(runs[1].run_id || ''));
      } else if (runs.length === 1) {
        setRunA((prev) => prev || String(runs[0].run_id || ''));
        setRunB((prev) => prev || String(runs[0].run_id || ''));
      }
    } catch (err: any) {
      setLoadError(err?.message || 'Failed to load SLM MLOps overview');
    } finally {
      setLoading(false);
    }
  }, [overview]);

  const startPolling = useCallback(
    (jobId: string) => {
      stopPolling();
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const st = await fetchSlmJobStatus(jobId);
          setJobStatus(st);
          if (!st.running) {
            stopPolling();
            if (st.status === 'COMPLETED') {
              setJobFeedback({
                tone: 'ok',
                text: `Evaluation ${st.result_run_id || ''} completed (${st.completed_cases}/${st.total_cases} cases).`,
              });
            } else {
              setJobFeedback({
                tone: 'bad',
                text: st.error || `Evaluation ended with status ${st.status}.`,
              });
            }
            await loadOverview(false);
          }
        } catch {
          stopPolling();
        }
      }, 1200);
    },
    [loadOverview, stopPolling]
  );

  useEffect(() => {
    loadOverview(false);
    return () => stopPolling();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (jobStatus?.running && jobStatus.job_id && pollTimerRef.current === null) {
      startPolling(jobStatus.job_id);
    }
  }, [jobStatus, startPolling]);

  const handleRefreshHealth = async () => {
    setRefreshingHealth(true);
    try {
      const h = await fetchSlmHealth(true);
      setOverview((prev) => (prev ? { ...prev, health: h } : prev));
    } catch (err: any) {
      setJobFeedback({ tone: 'bad', text: err?.message || 'Health refresh failed' });
    } finally {
      setRefreshingHealth(false);
    }
  };

  const handleRefreshMetrics = async () => {
    setRefreshingMetrics(true);
    try {
      const m = await fetchSlmMetrics();
      setOverview((prev) =>
        prev ? { ...prev, telemetry: m.telemetry, drift: m.drift } : prev
      );
    } catch (err: any) {
      setJobFeedback({ tone: 'bad', text: err?.message || 'Metrics refresh failed' });
    } finally {
      setRefreshingMetrics(false);
    }
  };

  const handleRunEvaluation = async () => {
    setJobFeedback(null);
    try {
      const started = await startSlmEvaluation(preset, wandbMode);
      setJobStatus(started);
      setJobFeedback({
        tone: 'warn',
        text: `Evaluation job ${started.job_id} running (${started.total_cases} cases, W&B=${started.wandb_mode})…`,
      });
      if (started.job_id) {
        startPolling(started.job_id);
      }
    } catch (err: any) {
      setJobFeedback({
        tone: 'bad',
        text: err?.message || 'Unable to start SLM evaluation benchmark.',
      });
    }
  };

  const handleCompare = async () => {
    if (!runA || !runB) return;
    setComparing(true);
    setCompareError(null);
    try {
      const res = await compareSlmEvaluations(runA, runB);
      setCompareResult(res);
    } catch (err: any) {
      setCompareError(err?.message || 'Comparison failed');
      setCompareResult(null);
    } finally {
      setComparing(false);
    }
  };

  const handleInspectRun = async (runId: string) => {
    setDetailError(null);
    try {
      const detail = await fetchSlmEvaluationDetail(runId);
      setSelectedDetail(detail);
    } catch (err: any) {
      setDetailError(err?.message || 'Failed to load run details');
    }
  };

  if (loading && !overview) {
    return (
      <div className="cx-card cx-glass cx-err">
        <Loader2 size={22} className="cx-spin" />
        <span>Loading SLM (Qwen 2.5 0.5B) health, telemetry, benchmark history, and W&B metadata…</span>
      </div>
    );
  }

  if (loadError || !overview) {
    return <UnavailableCard title="SLM Monitoring Subsystem Unavailable" reason={loadError} />;
  }

  const { health, telemetry, latest_evaluation, history_summary, drift, wandb, governance } = overview;
  const evalData = latest_evaluation?.data;
  const evalMetrics = evalData?.aggregate_metrics || {};
  const verBundle = governance?.version_bundle || {};
  const stageEntries = Object.entries(telemetry?.slm_inference?.by_stage || {});
  const histRuns = history_summary?.latest_runs || [];

  const categoryChartData = evalData?.category_breakdown
    ? Object.entries(evalData.category_breakdown).map(([cat, stats]: [string, any]) => ({
        category: cat.replace(/_/g, ' '),
        passPct: Math.round((Number(stats.pass_rate || 0)) * 100),
        total: stats.total,
      }))
    : [];

  const usageCatData = Object.entries(drift?.distributions?.query_categories || {}).map(
    ([name, count]) => ({ name: name.replace(/_/g, ' '), count: Number(count) })
  );
  const toolRouteData = Object.entries(drift?.distributions?.tool_routing || {}).map(
    ([tool, count]) => ({ tool: tool.replace(/_/g, ' '), count: Number(count) })
  );

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Provenance & Interactive Runner Controls */}
      <div className="cx-card cx-glass" style={{ display: 'grid', gap: 12 }}>
        <div className="cx-between" style={{ flexWrap: 'wrap', gap: 10 }}>
          <div>
            <div className="cx-label">SLM Operational & Evaluation Control Plane · Qwen 2.5 0.5B Instruct</div>
            <div className="cx-row" style={{ flexWrap: 'wrap', gap: 8, marginTop: 6 }}>
              <ProvenanceBadge kind="LIVE" text="LIVE · Ollama & Prometheus" />
              <ProvenanceBadge kind="EXPERIMENT" text="EXPERIMENT · Offline Benchmark" />
              <ProvenanceBadge kind="W&B" text="W&B · cyclone-intel-slm-evaluation" />
              <ProvenanceBadge kind="UNAVAILABLE" text="UNAVAILABLE · Missing/Not Measured" />
            </div>
          </div>

          <div className="cx-row" style={{ flexWrap: 'wrap', gap: 8 }}>
            <button
              className="cx-btn"
              onClick={handleRefreshHealth}
              disabled={refreshingHealth}
              aria-label="Refresh SLM health"
            >
              <RefreshCw size={14} className={refreshingHealth ? 'cx-spin' : ''} />
              <span>Refresh Health</span>
            </button>
            <button
              className="cx-btn"
              onClick={handleRefreshMetrics}
              disabled={refreshingMetrics}
              aria-label="Refresh SLM telemetry metrics"
            >
              <Activity size={14} className={refreshingMetrics ? 'cx-spin' : ''} />
              <span>Refresh Metrics</span>
            </button>

            <select
              className="cx-input"
              aria-label="Benchmark preset"
              value={preset}
              onChange={(e) => setPreset(e.target.value as any)}
              disabled={Boolean(jobStatus?.running)}
              style={{ width: 'auto', minWidth: 132, height: 36, fontSize: 12 }}
            >
              <option value="quick_15">Quick Smoke (15)</option>
              <option value="standard_30">Standard (30)</option>
              <option value="full_60">Full Suite (60)</option>
            </select>

            <select
              className="cx-input"
              aria-label="Weights & Biases sync mode"
              value={wandbMode}
              onChange={(e) => setWandbMode(e.target.value as any)}
              disabled={Boolean(jobStatus?.running)}
              style={{ width: 'auto', minWidth: 118, height: 36, fontSize: 12 }}
            >
              <option value="offline">W&B: Offline</option>
              <option value="online">W&B: Online</option>
              <option value="disabled">W&B: Disabled</option>
            </select>

            <button
              className="cx-btn primary"
              onClick={handleRunEvaluation}
              disabled={Boolean(jobStatus?.running)}
              aria-label="Run SLM benchmark evaluation"
            >
              {jobStatus?.running ? <Loader2 size={14} className="cx-spin" /> : <Play size={14} />}
              <span>{jobStatus?.running ? 'Evaluation Running…' : 'Run SLM Benchmark'}</span>
            </button>
          </div>
        </div>

        {(jobStatus?.running || jobFeedback) && (
          <div
            style={{
              padding: '10px 12px',
              borderRadius: 12,
              background: 'rgba(255,255,255,.06)',
              border: '1px solid var(--line-soft)',
              display: 'grid',
              gap: 6,
            }}
          >
            <div className="cx-between" style={{ fontSize: 12 }}>
              <span>
                {jobFeedback?.text ||
                  `Job ${jobStatus?.job_id} (${jobStatus?.status}): ${jobStatus?.completed_cases}/${jobStatus?.total_cases}`}
              </span>
              {jobStatus?.running && (
                <span className="cx-mono">
                  {jobStatus.completed_cases}/{jobStatus.total_cases} ({jobStatus.progress_pct}%)
                  {jobStatus.current_case_id ? ` · ${jobStatus.current_case_id}` : ''}
                </span>
              )}
            </div>
            {jobStatus?.running && (
              <div style={{ height: 6, borderRadius: 999, background: 'rgba(255,255,255,.12)', overflow: 'hidden' }}>
                <div
                  style={{
                    height: '100%',
                    width: `${Math.max(4, jobStatus.progress_pct)}%`,
                    background: '#9BE7D8',
                    transition: 'width 200ms ease',
                  }}
                />
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 1: SLM Overview & Ollama Runtime Health */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">SLM Health & Runtime Availability</div>
            <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
              Lightweight metadata probe against <code>/api/version</code> &amp; <code>/api/tags</code> (zero generation side-effects).
            </div>
          </div>
          <div className="cx-row" style={{ gap: 8 }}>
            <ProvenanceBadge kind="LIVE" />
            <StatusPill tone={healthTone(health.status)} label={health.status} />
          </div>
        </div>

        <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))' }}>
          {[
            ['Model Identity', health.configured_model, health.model_family ? `Family: ${health.model_family} (${health.parameter_size || '—'})` : 'Local Ollama SLM'],
            ['Quantization & Size', health.quantization || verBundle.quantization || 'Unavailable', health.size_mb ? `${health.size_mb} MB (${health.model_digest_short || 'no digest'})` : 'Not reported'],
            ['Ollama Runtime', health.ollama_reachable ? `Online (v${health.runtime_version || 'unknown'})` : 'Offline / Unreachable', health.base_url],
            ['Prompt Version Hash', `v${verBundle.prompt_version || '1.0.0'}`, `SHA256: ${verBundle.prompt_bundle_short || '—'}`],
            ['Last Good Inference', health.last_successful_inference_utc ? fmtUtc(health.last_successful_inference_utc) : 'None yet', health.last_failed_inference_utc ? `Last fail: ${health.last_failure_reason || 'error'}` : 'No failures since start'],
          ].map(([label, val, sub]) => (
            <div key={label} style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)' }}>
              <div style={{ fontSize: 11, color: 'rgba(255,255,255,.68)' }}>{label}</div>
              <div className="cx-mono" style={{ fontSize: 14, fontWeight: 700, marginTop: 4 }}>{val}</div>
              <div style={{ fontSize: 11, color: 'rgba(255,255,255,.62)', marginTop: 4 }}>{sub}</div>
            </div>
          ))}
        </div>

        {health.status !== 'AVAILABLE' && (
          <div style={{ marginTop: 12, padding: 10, borderRadius: 12, background: 'rgba(255,107,94,.1)', border: '1px solid rgba(255,107,94,.3)', fontSize: 12 }}>
            <AlertTriangle size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            {health.error || `Runtime reported status ${health.status}. Chatbot falls back automatically to deterministic orchestrator templates without altering AHP scores.`}
          </div>
        )}
      </div>

      {/* Section 2: Operational Inference Health (LIVE) */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">SLM Operational Telemetry (In-Process Prometheus)</div>
            <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
              Separates SLM calls (<code>intent_extraction</code> vs <code>evidence_synthesis</code>) from deterministic fallbacks and refusal gating.
            </div>
          </div>
          <ProvenanceBadge kind="LIVE" />
        </div>

        <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(165px, 1fr))' }}>
          {[
            ['Assistant Turns', String(telemetry.assistant_requests.total), `Fallbacks: ${telemetry.assistant_requests.deterministic_fallback_count} (${fmtPct(telemetry.assistant_requests.fallback_rate, 1)})`],
            ['SLM Inference Calls', String(telemetry.slm_inference.requests_total), `OK: ${telemetry.slm_inference.success_count} · Fail: ${telemetry.slm_inference.failed_count}`],
            ['Mean SLM Latency', telemetry.slm_inference.avg_latency_ms !== null ? `${telemetry.slm_inference.avg_latency_ms} ms` : 'Unavailable', `Timeouts: ${telemetry.slm_inference.timeout_count} · Unavail: ${telemetry.slm_inference.unavailable_count}`],
            ['JSON Valid Rate', telemetry.parsing_and_routing.json_valid_rate !== null ? fmtPct(telemetry.parsing_and_routing.json_valid_rate, 1) : 'Unavailable', `Intents accepted: ${telemetry.parsing_and_routing.validated_intents_total}`],
            ['Token Throughput', telemetry.slm_inference.tokens_measured && telemetry.slm_inference.last_tokens_per_second !== null ? `${telemetry.slm_inference.last_tokens_per_second} tok/s` : 'Not measured', telemetry.slm_inference.tokens_generated_total !== null ? `${telemetry.slm_inference.tokens_generated_total} gen tokens` : 'Measured only from Ollama eval_count'],
          ].map(([label, val, sub]) => (
            <div key={label} style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)' }}>
              <div style={{ fontSize: 11, color: 'rgba(255,255,255,.68)' }}>{label}</div>
              <div className="cx-mono" style={{ fontSize: 18, fontWeight: 700, marginTop: 4 }}>{val}</div>
              <div style={{ fontSize: 11, color: 'rgba(255,255,255,.62)', marginTop: 4 }}>{sub}</div>
            </div>
          ))}
        </div>

        {!telemetry.has_live_traffic ? (
          <div style={{ marginTop: 10, padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.05)', fontSize: 12, color: 'rgba(255,255,255,.76)' }}>
            <Cpu size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            No live assistant or SLM inference traffic recorded since this API server started.
          </div>
        ) : (
          stageEntries.length > 0 && (
            <div style={{ overflowX: 'auto', marginTop: 12 }}>
              <table className="cx-table">
                <thead>
                  <tr>
                    <th>Pipeline Stage</th>
                    <th>Success</th>
                    <th>Failed</th>
                    <th>Timeouts</th>
                    <th>Avg Latency (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {stageEntries.map(([stg, vals]) => (
                    <tr key={stg}>
                      <td className="cx-mono">{stg}</td>
                      <td className="cx-mono">{vals.success}</td>
                      <td className="cx-mono">{vals.failed}</td>
                      <td className="cx-mono">{vals.timeout}</td>
                      <td className="cx-mono">{vals.avg_latency_ms ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        )}
      </div>

      {/* Section 3: Offline Benchmark Evaluation (EXPERIMENT / UNAVAILABLE) */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Offline Benchmark Evaluation Results</div>
            <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
              Deterministic tool-routing, argument extraction, JSON schema validity, and AHP preservation checks vs heuristic &amp; pending human checks.
            </div>
          </div>
          <ProvenanceBadge kind={latest_evaluation.available ? 'EXPERIMENT' : 'UNAVAILABLE'} />
        </div>

        {!latest_evaluation.available || !evalData ? (
          <UnavailableCard
            title="No SLM Benchmark Evaluation Run Yet"
            reason={latest_evaluation.reason}
          />
        ) : (
          <div style={{ display: 'grid', gap: 14 }}>
            <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8, fontSize: 12 }}>
              <span className="cx-mono">
                Run: <b>{evalData.run_id}</b> · Benchmark {evalData.benchmark_version} ({evalMetrics.completed_cases}/{evalMetrics.total_cases})
              </span>
              <div className="cx-row" style={{ gap: 8 }}>
                <StatusPill tone={evalData.completed ? 'ok' : 'warn'} label={evalData.status} />
                <span className="cx-mono" style={{ color: 'rgba(255,255,255,.65)' }}>
                  {fmtUtc(evalData.timestamp_utc)}
                </span>
              </div>
            </div>

            {evalData.reason && (
              <div style={{ padding: 10, borderRadius: 12, background: 'rgba(245,169,74,.14)', border: '1px solid rgba(245,169,74,.4)', fontSize: 12 }}>
                {evalData.reason}
              </div>
            )}

            <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))' }}>
              {[
                ['Intent Accuracy', fmtPct(evalMetrics.intent_accuracy, 1), 'Deterministic'],
                ['Tool Selection', fmtPct(evalMetrics.tool_selection_accuracy, 1), 'Deterministic'],
                ['Argument Match', fmtPct(evalMetrics.argument_extraction_accuracy, 1), 'Deterministic'],
                ['JSON Valid Rate', fmtPct(evalMetrics.json_validity_rate, 1), 'Deterministic'],
                ['AHP Preservation', fmtPct(evalMetrics.ahp_preservation_rate, 1), 'Safety Invariant'],
                ['Refusal Recall', fmtPct(evalMetrics.refusal_recall, 1), 'Pre-LLM Gate'],
                ['Num. Claim Flag (Heur.)', fmtPct(evalMetrics.heuristic_unsupported_numeric_claim_rate, 1), 'Heuristic Only'],
                ['Mean / P95 Latency', evalMetrics.mean_latency_ms !== null ? `${evalMetrics.mean_latency_ms} ms` : 'Unavailable', evalMetrics.p95_latency_ms !== null ? `P95: ${evalMetrics.p95_latency_ms} ms` : (evalMetrics.p95_latency_note || 'P95 unavailable')],
              ].map(([label, val, sub]) => (
                <div key={label} style={{ padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)' }}>
                  <div style={{ fontSize: 11, color: 'rgba(255,255,255,.68)' }}>{label}</div>
                  <div className="cx-mono" style={{ fontSize: 17, fontWeight: 700, marginTop: 3 }}>{val}</div>
                  <div style={{ fontSize: 10.5, color: 'rgba(255,255,255,.6)', marginTop: 3 }}>{sub}</div>
                </div>
              ))}
            </div>

            {categoryChartData.length > 0 && (
              <div style={{ height: 220 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={categoryChartData} margin={{ top: 8, right: 12, left: -12, bottom: 28 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.1)" />
                    <XAxis dataKey="category" stroke="rgba(255,255,255,.7)" fontSize={10} interval={0} angle={-20} textAnchor="end" height={55} />
                    <YAxis domain={[0, 100]} stroke="rgba(255,255,255,.7)" fontSize={11} />
                    <Tooltip {...mlopsChartTip} />
                    <Bar dataKey="passPct" name="Pass Rate (%)" fill="#D4BFFF" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}

            <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))' }}>
              <div style={{ padding: 12, borderRadius: 12, background: 'rgba(255,255,255,.04)', fontSize: 12 }}>
                <b>Automated vs Human Review</b>
                <div style={{ marginTop: 6, color: 'rgba(255,255,255,.78)', lineHeight: 1.5 }}>
                  <div>• Automated Deterministic: <span className="cx-mono">{evalData.evaluation_tiers?.automated_deterministic?.status || '—'}</span></div>
                  <div>• Heuristic Numeric Audit: <span className="cx-mono">{evalData.evaluation_tiers?.automated_heuristic?.status || '—'}</span></div>
                  <div>• Qualitative Human Review: <span className="cx-mono">{evalData.evaluation_tiers?.human_reviewed?.status || 'PENDING_HUMAN_REVIEW'}</span></div>
                </div>
              </div>
              <div style={{ padding: 12, borderRadius: 12, background: 'rgba(255,255,255,.04)', fontSize: 12 }}>
                <b>Documented Evaluation Limitations</b>
                <ul style={{ margin: '6px 0 0', paddingLeft: 16, color: 'rgba(255,255,255,.75)', lineHeight: 1.45 }}>
                  {(evalData.limitations || []).slice(0, 3).map((lim: string, i: number) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Section 4: Bounded Usage Drift & Change Signals (LIVE) */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">SLM Usage Drift &amp; Operational Change Signals</div>
            <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
              {drift.privacy_guarantee || 'Monitors bounded query category & tool distributions without storing raw queries.'}
            </div>
          </div>
          <div className="cx-row" style={{ gap: 8 }}>
            <ProvenanceBadge kind="LIVE" />
            <StatusPill
              tone={drift.recommendation === 'NO_ACTION' ? 'ok' : 'warn'}
              label={`Recommendation: ${drift.recommendation}`}
            />
          </div>
        </div>

        <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))' }}>
          <div style={{ padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.05)', fontSize: 12 }}>
            <div className="cx-between">
              <b>Input Distribution Drift</b>
              <StatusPill
                tone={drift.signal_separation?.input_distribution_drift?.drift_detected ? 'warn' : 'neutral'}
                label={drift.signal_separation?.input_distribution_drift?.status || 'UNKNOWN'}
              />
            </div>
            <div style={{ marginTop: 6, color: 'rgba(255,255,255,.72)' }}>
              Samples: <span className="cx-mono">{drift.observed_turns}/{drift.minimum_sample_threshold}</span> min ·
              Cat JS: <span className="cx-mono">{drift.signal_separation?.input_distribution_drift?.category_js_divergence ?? '—'}</span>
            </div>
          </div>

          <div style={{ padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.05)', fontSize: 12 }}>
            <div className="cx-between">
              <b>Operational Degradation</b>
              <StatusPill
                tone={drift.signal_separation?.operational_degradation?.status === 'ALERT' ? 'bad' : 'ok'}
                label={drift.signal_separation?.operational_degradation?.status || 'NO_TRAFFIC'}
              />
            </div>
            <div style={{ marginTop: 6, color: 'rgba(255,255,255,.72)' }}>
              Fallback: <span className="cx-mono">{fmtPct(drift.signal_separation?.operational_degradation?.fallback_rate, 1)}</span> ·
              JSON Fail: <span className="cx-mono">{fmtPct(drift.signal_separation?.operational_degradation?.json_parse_failure_rate, 1)}</span>
            </div>
          </div>

          <div style={{ padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.05)', fontSize: 12 }}>
            <div className="cx-between">
              <b>Policy Safeguard</b>
              <StatusPill tone="ok" label="Auto-Mutation OFF" />
            </div>
            <div style={{ marginTop: 6, color: 'rgba(255,255,255,.72)' }}>
              Drift recommends human investigation or benchmark runs only; never alters weights or prompts automatically.
            </div>
          </div>
        </div>

        {(usageCatData.length > 0 || toolRouteData.length > 0) && (
          <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', marginTop: 12 }}>
            {usageCatData.length > 0 && (
              <div style={{ height: 170 }}>
                <div style={{ fontSize: 11, color: 'rgba(255,255,255,.7)', marginBottom: 4 }}>Live Query Categories</div>
                <ResponsiveContainer width="100%" height="88%">
                  <BarChart data={usageCatData}>
                    <XAxis dataKey="name" stroke="rgba(255,255,255,.65)" fontSize={10} />
                    <YAxis stroke="rgba(255,255,255,.65)" fontSize={10} allowDecimals={false} />
                    <Tooltip {...mlopsChartTip} />
                    <Bar dataKey="count" fill="#9BE7D8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
            {toolRouteData.length > 0 && (
              <div style={{ height: 170 }}>
                <div style={{ fontSize: 11, color: 'rgba(255,255,255,.7)', marginBottom: 4 }}>Tool Routing Counts</div>
                <ResponsiveContainer width="100%" height="88%">
                  <BarChart data={toolRouteData}>
                    <XAxis dataKey="tool" stroke="rgba(255,255,255,.65)" fontSize={10} />
                    <YAxis stroke="rgba(255,255,255,.65)" fontSize={10} allowDecimals={false} />
                    <Tooltip {...mlopsChartTip} />
                    <Bar dataKey="count" fill="#9FD9FA" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 5: Experiment Tracking, W&B & Run Comparison */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">SLM Experiment Tracking, W&amp;B &amp; Run Comparison</div>
            <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
              Tracks prompt hash, model digest, and benchmark metrics in W&amp;B project <code>{wandb.project}</code>.
            </div>
          </div>
          <div className="cx-row" style={{ gap: 8 }}>
            <ProvenanceBadge kind={wandb.available ? 'W&B' : 'UNAVAILABLE'} />
            <ProvenanceBadge kind={history_summary.available ? 'EXPERIMENT' : 'UNAVAILABLE'} />
          </div>
        </div>

        {/* W&B Latest Sync Status */}
        <div style={{ padding: 12, borderRadius: 12, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)', marginBottom: 12 }}>
          <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8, fontSize: 12.5 }}>
            <span>
              W&amp;B Project: <b className="cx-mono">{wandb.project}</b> · Status: <b className="cx-mono">{wandb.status}</b>
              {wandb.run_id ? ` · Run ID: ${wandb.run_id}` : ''}
            </span>
            {wandb.run_url ? (
              <a
                href={wandb.run_url}
                target="_blank"
                rel="noreferrer"
                className="cx-btn"
                style={{ padding: '4px 10px', fontSize: 11.5, textDecoration: 'none' }}
              >
                <ExternalLink size={12} />
                <span>Open W&amp;B Run</span>
              </a>
            ) : (
              <span style={{ fontSize: 11.5, color: 'rgba(255,255,255,.68)' }}>
                {wandb.reason || 'Offline / No external run URL'}
              </span>
            )}
          </div>
        </div>

        {!history_summary.available ? (
          <UnavailableCard title="No SLM Evaluation History Recorded" reason="Run a benchmark evaluation to populate historical runs and run comparison." />
        ) : (
          <div style={{ display: 'grid', gap: 14 }}>
            <div style={{ overflowX: 'auto' }}>
              <table className="cx-table">
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Timestamp</th>
                    <th>Status</th>
                    <th>Prompt Hash</th>
                    <th>Pass Rate</th>
                    <th>Tool Acc</th>
                    <th>W&amp;B</th>
                    <th>Report</th>
                  </tr>
                </thead>
                <tbody>
                  {histRuns.map((h) => (
                    <tr key={h.run_id}>
                      <td className="cx-mono" style={{ fontSize: 11.5 }}>{h.run_id}</td>
                      <td className="cx-mono" style={{ fontSize: 11 }}>{fmtUtc(h.timestamp_utc)}</td>
                      <td><StatusPill tone={h.completed ? 'ok' : 'warn'} label={h.status} /></td>
                      <td className="cx-mono">{h.prompt_bundle_short || '—'}</td>
                      <td className="cx-mono">{fmtPct(h.aggregate_metrics?.overall_pass_rate, 1)}</td>
                      <td className="cx-mono">{fmtPct(h.aggregate_metrics?.tool_selection_accuracy, 1)}</td>
                      <td className="cx-mono" style={{ fontSize: 11 }}>
                        {h.wandb_sync?.run_url ? (
                          <a href={h.wandb_sync.run_url} target="_blank" rel="noreferrer" style={{ color: '#FFE08A' }}>
                            {h.wandb_sync.run_id || h.wandb_sync.status}
                          </a>
                        ) : (
                          h.wandb_sync?.status || '—'
                        )}
                      </td>
                      <td>
                        <button
                          className="cx-btn"
                          style={{ padding: '4px 10px', fontSize: 11 }}
                          onClick={() => handleInspectRun(String(h.run_id))}
                        >
                          Details
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Compare Two Evaluation Runs */}
            <div style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.04)', border: '1px solid var(--line-soft)', display: 'grid', gap: 10 }}>
              <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8 }}>
                <b style={{ fontSize: 13 }}><GitCompare size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />Compare Two Evaluation Runs (Run B − Run A)</b>
                <div className="cx-row" style={{ flexWrap: 'wrap', gap: 8 }}>
                  <select className="cx-input" aria-label="Baseline evaluation run A" value={runA} onChange={(e) => setRunA(e.target.value)} style={{ width: 'auto', fontSize: 12, height: 34 }}>
                    {histRuns.map((h) => (
                      <option key={h.run_id} value={h.run_id}>A: {h.run_id}</option>
                    ))}
                  </select>
                  <select className="cx-input" aria-label="Target evaluation run B" value={runB} onChange={(e) => setRunB(e.target.value)} style={{ width: 'auto', fontSize: 12, height: 34 }}>
                    {histRuns.map((h) => (
                      <option key={h.run_id} value={h.run_id}>B: {h.run_id}</option>
                    ))}
                  </select>
                  <button className="cx-btn" onClick={handleCompare} disabled={comparing || !runA || !runB} style={{ padding: '6px 12px', fontSize: 12 }}>
                    {comparing ? 'Comparing…' : 'Compare'}
                  </button>
                </div>
              </div>

              {compareError && <div style={{ color: '#FFACA4', fontSize: 12 }}>{compareError}</div>}

              {compareResult && (
                <div style={{ display: 'grid', gap: 8 }}>
                  <div className="cx-row" style={{ flexWrap: 'wrap', gap: 8, fontSize: 11.5 }}>
                    <StatusPill tone={compareResult.version_changes.prompt_changed ? 'warn' : 'neutral'} label={`Prompt Changed: ${compareResult.version_changes.prompt_changed ? 'YES' : 'NO'}`} />
                    <StatusPill tone={compareResult.version_changes.model_digest_changed ? 'warn' : 'neutral'} label={`Digest Changed: ${compareResult.version_changes.model_digest_changed ? 'YES' : 'NO'}`} />
                    <StatusPill tone={compareResult.version_changes.benchmark_changed ? 'warn' : 'neutral'} label={`Benchmark Changed: ${compareResult.version_changes.benchmark_changed ? 'YES' : 'NO'}`} />
                  </div>
                  <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))' }}>
                    {Object.entries(compareResult.deltas_b_minus_a).map(([metric, delta]) => (
                      <div key={metric} style={{ padding: 8, borderRadius: 10, background: 'rgba(255,255,255,.04)' }}>
                        <div style={{ fontSize: 10.5, color: 'rgba(255,255,255,.65)' }}>{metric}</div>
                        <div className="cx-mono" style={{ fontSize: 14, fontWeight: 700, marginTop: 2 }}>
                          {delta === null ? '—' : fmtSigned(delta, 4)}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {detailError && <div style={{ color: '#FFACA4', fontSize: 12 }}>{detailError}</div>}
            {selectedDetail && (
              <div style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.04)', border: '1px solid var(--line-soft)' }}>
                <div className="cx-between" style={{ marginBottom: 8 }}>
                  <b className="cx-mono" style={{ fontSize: 12.5 }}>Report Detail: {selectedDetail.run_id}</b>
                  <button className="cx-btn" style={{ padding: '4px 10px', fontSize: 11 }} onClick={() => setSelectedDetail(null)}>Close</button>
                </div>
                <div style={{ maxHeight: 220, overflowY: 'auto' }}>
                  <table className="cx-table">
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Category</th>
                        <th>Expected</th>
                        <th>Executed</th>
                        <th>JSON</th>
                        <th>AHP OK</th>
                        <th>Pass</th>
                        <th>Latency</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(selectedDetail.case_results || []).slice(0, 25).map((cr: any) => (
                        <tr key={cr.id}>
                          <td className="cx-mono">{cr.id}</td>
                          <td>{cr.category}</td>
                          <td className="cx-mono" style={{ fontSize: 11 }}>{cr.expected_behavior}</td>
                          <td className="cx-mono" style={{ fontSize: 11 }}>{(cr.executed_tools || []).join(', ') || 'none'}</td>
                          <td className="cx-mono">{cr.qwen_raw_json_valid === null ? 'skip' : cr.qwen_raw_json_valid ? 'valid' : 'invalid'}</td>
                          <td className="cx-mono">{cr.ahp_preserved === null ? '—' : cr.ahp_preserved ? 'YES' : 'NO'}</td>
                          <td><StatusPill tone={cr.passed ? 'ok' : 'bad'} label={cr.passed ? 'PASS' : 'FAIL'} /></td>
                          <td className="cx-mono">{fmtNum(cr.latency_ms, 1)} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 6: SLM Governance & Scientific Safeguards */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 10 }}>
          <span className="cx-row" style={{ gap: 8, fontWeight: 700, fontSize: 14 }}>
            <ShieldCheck size={16} color="#9BE7D8" />
            SLM Governance, Privacy &amp; Scientific Safeguards
          </span>
          <StatusPill tone="neutral" label="Local Weights Immutable · No Auto-Prompt Edits" />
        </div>
        <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.78)', marginBottom: 10 }}>
          {governance?.model_summary?.intended_use}
        </div>
        <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))' }}>
          {(governance?.scientific_invariants || []).map((inv: string, idx: number) => (
            <div key={idx} style={{ padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.04)', fontSize: 12, color: 'rgba(255,255,255,.78)' }}>
              • {inv}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
