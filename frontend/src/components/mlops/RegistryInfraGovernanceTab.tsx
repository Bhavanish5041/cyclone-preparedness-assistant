import React from 'react';
import { Lock, Server, ShieldAlert } from 'lucide-react';
import { MlopsInfrastructureData, MlopsRegistryData } from '../../types/mlops';
import { SLM_DEMO_ENABLED } from '../../utils/constants';
import { ProvenanceBadge, StatusPill, UnavailableCard, fmtPct, fmtUtc } from './MlopsShared';

interface Props {
  registry: MlopsRegistryData | null;
  registryError: string | null;
  infra: MlopsInfrastructureData | null;
  infraError: string | null;
}

const GOVERNANCE_ITEMS = [
  ['AHP Operational Authority', 'Deterministic AHP composite scores (0–100) and 4 priority bands always govern emergency resource allocation.'],
  ['Non-Downgrading Invariant', 'Surrogate ML predictions must NEVER downgrade an authoritative AHP Low-tier village.'],
  ['Surrogate Scope Boundary', 'Logistic Regression predicts AHP-derived preparedness tiers, NOT physical cyclone hazard, wind, or casualty risk.'],
  ['Descriptive Clustering', 'K-Means (k=4) archetypes describe structural patterns in DK & Udupi (622 units); 1,257 Uttara Kannada units use AHP fallback.'],
  ['Uncalibrated Probabilities', 'Softmax scores are not automatically calibrated; calibration is audited explicitly via Brier score and log loss.'],
  ['No Live Telemetry Fabrication', 'Platform refuses real-time meteorological or shelter-occupancy claims without verified live sensor sources.'],
  ['Synthetic Simulation Limits', 'Sprint 2 drift batches and Sprint 3 fixed-label perturbations measure detector/model sensitivity, not real cyclone outcomes.'],
  ['Strict Data Quality & Coverage', 'Missing/invalid inputs are rejected without silent imputation; valid-subset accuracy must always pair with coverage.'],
  ['Version Integrity & Rollback', 'Explicit version pinning + SHA256 verification prevent tampering and enable deterministic rollback via CLI.'],
  ['Promotion & Human Review', 'Retraining requires valid-label evidence; candidate promotion requires passing all quality gates and explicit human approval.'],
];

export const RegistryInfraGovernanceTab: React.FC<Props> = ({
  registry,
  registryError,
  infra,
  infraError,
}) => {
  const prom = infra?.prometheus;
  const health = infra?.api_health;

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Section 7: Read-Only Model Registry */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Model Registry & Artifact Integrity (Read-Only)</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Backed by <code>models/model_registry.json</code>. Lifecycle mutations (promote/rollback) are intentionally disabled in the UI.
            </div>
          </div>
          <div className="cx-row" style={{ gap: 6 }}>
            <ProvenanceBadge kind="REGISTRY" />
            <StatusPill tone="neutral" label="Read-Only · No UI Promotion" />
          </div>
        </div>

        {registryError || !registry || !registry.available ? (
          <UnavailableCard title="Model Registry Unavailable" reason={registryError || registry?.reason} />
        ) : (
          <div style={{ display: 'grid', gap: 12 }}>
            {registry.models.map((m) => (
              <div
                key={m.model_identifier}
                style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)' }}
              >
                <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
                  <div>
                    <b className="cx-mono" style={{ fontSize: 14 }}>{m.model_identifier}</b>
                    <span style={{ fontSize: 12, color: 'rgba(255,255,255,.65)', marginLeft: 10 }}>{m.model_family}</span>
                  </div>
                  <div className="cx-row" style={{ gap: 8 }}>
                    <StatusPill tone="ok" label={`Active: ${m.active_version}`} />
                    <StatusPill tone="neutral" label={`${m.total_versions} version(s)`} />
                  </div>
                </div>
                <div style={{ fontSize: 12, color: 'rgba(255,255,255,.74)', marginBottom: 10 }}>{m.purpose}</div>

                <div style={{ display: 'grid', gap: 8 }}>
                  {m.versions.map((v) => {
                    const isExcludedSlm = !SLM_DEMO_ENABLED && m.model_identifier === 'qwen-orchestration-llm';
                    const shaTone = v.artifact_validation_status === 'ALL_VALID' ? 'ok' : isExcludedSlm ? 'neutral' : 'bad';
                    const shaLabel = isExcludedSlm && v.artifact_validation_status !== 'ALL_VALID'
                      ? 'SLM EXCLUDED (OFFLINE)'
                      : `SHA256: ${v.artifact_validation_status}`;
                    return (
                    <div
                      key={v.version}
                      style={{
                        padding: 10,
                        borderRadius: 12,
                        background: v.is_active_production ? 'rgba(155,231,216,.08)' : 'rgba(255,255,255,.04)',
                        border: v.is_active_production ? '1px solid rgba(155,231,216,.32)' : '1px solid var(--line-soft)',
                      }}
                    >
                      <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8 }}>
                        <span className="cx-row" style={{ gap: 8 }}>
                          <b className="cx-mono">{v.version}</b>
                          <StatusPill tone={v.status === 'production' ? 'ok' : v.status === 'candidate' ? 'warn' : 'neutral'} label={v.status.toUpperCase()} />
                          {v.quality_gate_status && <StatusPill tone={v.quality_gate_status === 'PASS' ? 'ok' : 'bad'} label={`Gates: ${v.quality_gate_status}`} />}
                        </span>
                        <span className="cx-row" style={{ gap: 8 }}>
                          <StatusPill
                            tone={shaTone}
                            label={shaLabel}
                          />
                          <span className="cx-mono" style={{ fontSize: 11, color: 'rgba(255,255,255,.62)' }}>
                            {fmtUtc(v.evaluation_date_utc)}
                          </span>
                        </span>
                      </div>
                      <div style={{ display: 'grid', gap: 4, marginTop: 8 }}>
                        {v.artifact_checks.map((af, idx) => (
                          <div key={idx} className="cx-between" style={{ fontSize: 11, color: 'rgba(255,255,255,.7)' }}>
                            <span className="cx-mono">{af.artifact_path || af.tag}</span>
                            <span className="cx-mono">
                              {af.status} {af.sha256 ? `· ${af.sha256.slice(0, 16)}…` : ''}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Section 9: Infrastructure & Prometheus Monitoring */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Infrastructure & Live Prometheus Monitoring</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              {infra?.external_prometheus_note || 'Live in-process FastAPI Prometheus counters and histograms.'}
            </div>
          </div>
          <ProvenanceBadge kind={infra ? 'LIVE' : 'UNAVAILABLE'} />
        </div>

        {infraError || !infra || !prom ? (
          <UnavailableCard title="Infrastructure Telemetry Unavailable" reason={infraError} />
        ) : (
          <div style={{ display: 'grid', gap: 14 }}>
            <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))' }}>
              {[
                ['API Status', health?.status || 'unknown', `Model: ${health?.model_artifact_version || 'N/A'}`],
                ['HTTP Requests', String(prom.http.requests_total), `4xx: ${prom.http.client_errors_4xx} · 5xx: ${prom.http.server_errors_5xx}`],
                ['HTTP Error Rate', prom.http.error_rate !== null ? fmtPct(prom.http.error_rate, 2) : 'Unavailable', prom.http.avg_latency_ms !== null ? `Avg latency: ${prom.http.avg_latency_ms} ms` : 'No HTTP latency samples'],
                ['Inference Calls', String(prom.inference.requests_total), `Success: ${prom.inference.success_count} · Errors: ${prom.inference.error_count}`],
                ['Inference Latency', prom.inference.avg_latency_ms !== null ? `${prom.inference.avg_latency_ms} ms` : 'No inference yet', prom.inference.error_rate !== null ? `Error rate: ${fmtPct(prom.inference.error_rate, 2)}` : 'Call /api/models/predict to populate'],
              ].map(([label, val, sub]) => (
                <div key={label} style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)' }}>
                  <div style={{ fontSize: 11.5, color: 'rgba(255,255,255,.68)' }}>{label}</div>
                  <div className="cx-mono" style={{ fontSize: 19, fontWeight: 700, marginTop: 4 }}>{val}</div>
                  <div style={{ fontSize: 11, color: 'rgba(255,255,255,.65)', marginTop: 4 }}>{sub}</div>
                </div>
              ))}
            </div>

            {!prom.has_live_inference_traffic && (
              <div style={{ padding: 10, borderRadius: 12, background: 'rgba(255,255,255,.05)', fontSize: 12, color: 'rgba(255,255,255,.78)' }}>
                <Server size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                No live model inference requests have been recorded since this API process started. Inference latency and tier counters are shown honestly as empty rather than fabricated.
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 10: Governance & Scientific Safeguards */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Scientific Governance & Operational Safeguards</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Mandatory safety constraints governing CYCLONE INTEL models, experiments, and lifecycle controls.
            </div>
          </div>
          <span className="cx-row" style={{ gap: 6 }}>
            <Lock size={14} color="#9BE7D8" />
            <ShieldAlert size={14} color="#FFD294" />
          </span>
        </div>

        <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))' }}>
          {GOVERNANCE_ITEMS.map(([title, desc]) => (
            <div key={title} style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.05)', border: '1px solid var(--line-soft)' }}>
              <b style={{ fontSize: 13, color: '#9BE7D8' }}>{title}</b>
              <p style={{ margin: '5px 0 0', fontSize: 12, color: 'rgba(255,255,255,.78)', lineHeight: 1.5 }}>{desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
