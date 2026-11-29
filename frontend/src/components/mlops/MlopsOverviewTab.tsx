import React from 'react';
import { Activity, CheckCircle2, Cpu, Database, GitBranch, ShieldCheck } from 'lucide-react';
import { MlopsOverviewData } from '../../types/mlops';
import { ProvenanceBadge, StatusPill, fmtPct, fmtUtc } from './MlopsShared';

interface Props {
  overview: MlopsOverviewData;
  onJumpTab: (tab: 'dq_drift' | 'perf_exp' | 'retrain_challenger' | 'registry_infra') => void;
}

export const MlopsOverviewTab: React.FC<Props> = ({ overview, onJumpTab }) => {
  const { champion, candidates, quality_gates, data_quality, drift_status, retraining_trigger, live_infrastructure, pipeline_status } =
    overview;
  const prom = live_infrastructure.prometheus;
  const cand = candidates[0];

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Provenance legend */}
      <div
        className="cx-card cx-glass"
        style={{ padding: '12px 16px', display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center', justifyContent: 'space-between' }}
      >
        <div className="cx-row" style={{ flexWrap: 'wrap', gap: 8, fontSize: 12 }}>
          <span style={{ color: 'rgba(255,255,255,.75)', fontWeight: 600 }}>Data Provenance:</span>
          <ProvenanceBadge kind="LIVE" text="LIVE · Runtime /metrics & /health" />
          <ProvenanceBadge kind="REGISTRY" text="REGISTRY · model_registry.json" />
          <ProvenanceBadge kind="EXPERIMENT" text="EXPERIMENT · Stored Sprint 2–4 JSON" />
          <ProvenanceBadge kind="SYNTHETIC" text="SYNTHETIC · Simulated Drift/Stress" />
        </div>
        <span className="cx-mono" style={{ fontSize: 11, color: 'rgba(255,255,255,.6)' }}>
          Snapshot: {fmtUtc(overview.generated_at_utc)}
        </span>
      </div>

      {/* Top Executive KPI Cards */}
      <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(215px, 1fr))' }}>
        <div className="cx-card cx-glass cx-kpi">
          <div className="cx-between">
            <span className="cx-row" style={{ gap: 6 }}><ShieldCheck size={15} /> Champion Model</span>
            <ProvenanceBadge kind="REGISTRY" />
          </div>
          <b className="cx-mono" style={{ fontSize: 24 }}>{champion.version || 'Unavailable'}</b>
          <div className="cx-between" style={{ marginTop: 8 }}>
            <StatusPill tone={champion.all_active_verified ? 'ok' : 'bad'} label={champion.all_active_verified ? 'SHA256 Verified' : 'Unverified'} />
            <span style={{ fontSize: 11 }}>{champion.status}</span>
          </div>
        </div>

        <div className="cx-card cx-glass cx-kpi">
          <div className="cx-between">
            <span className="cx-row" style={{ gap: 6 }}><GitBranch size={15} /> Candidate Staged</span>
            <ProvenanceBadge kind="REGISTRY" />
          </div>
          <b className="cx-mono" style={{ fontSize: 22 }}>{cand ? cand.version : 'None'}</b>
          <div className="cx-between" style={{ marginTop: 8 }}>
            <StatusPill
              tone={quality_gates.overall_status === 'PASS' ? 'ok' : quality_gates.available ? 'bad' : 'neutral'}
              label={quality_gates.available ? `Gates ${quality_gates.overall_status} (${quality_gates.passed_count}/${quality_gates.total_count})` : 'Gates Unavailable'}
            />
            <span style={{ fontSize: 11 }}>{cand ? 'Pending Approval' : '—'}</span>
          </div>
        </div>

        <div className="cx-card cx-glass cx-kpi">
          <div className="cx-between">
            <span className="cx-row" style={{ gap: 6 }}><Database size={15} /> Data Quality (Miss. Exp.)</span>
            <ProvenanceBadge kind={data_quality.available ? 'EXPERIMENT' : 'UNAVAILABLE'} />
          </div>
          <b style={{ fontSize: 24 }}>
            {data_quality.available ? fmtPct(data_quality.missingness_effective_coverage_accuracy, 1) : '—'}
          </b>
          <div style={{ marginTop: 6, fontSize: 11.5, color: 'rgba(255,255,255,.72)' }}>
            {data_quality.available
              ? `Eff. coverage (${data_quality.missingness_rejected_samples}/${data_quality.missingness_total_samples} rejected in Sprint 3)`
              : 'Sprint 3 report unavailable'}
          </div>
        </div>

        <div className="cx-card cx-glass cx-kpi">
          <div className="cx-between">
            <span className="cx-row" style={{ gap: 6 }}><Activity size={15} /> Drift & Trigger</span>
            <ProvenanceBadge kind={drift_status.available ? 'SYNTHETIC' : 'UNAVAILABLE'} />
          </div>
          <b style={{ fontSize: 24 }}>
            {drift_status.available ? `${drift_status.dataset_drift_alert_count}/${drift_status.scenarios_count} Drift` : '—'}
          </b>
          <div className="cx-between" style={{ marginTop: 8 }}>
            <StatusPill
              tone={retraining_trigger.retrain_recommended_count ? 'warn' : 'ok'}
              label={
                retraining_trigger.available
                  ? `${retraining_trigger.retrain_recommended_count}/${retraining_trigger.signals_evaluated} Retrain Rec.`
                  : 'Trigger Unavailable'
              }
            />
          </div>
        </div>

        <div className="cx-card cx-glass cx-kpi">
          <div className="cx-between">
            <span className="cx-row" style={{ gap: 6 }}><Cpu size={15} /> Live API & Inference</span>
            <ProvenanceBadge kind="LIVE" />
          </div>
          <b style={{ fontSize: 24 }}>{prom.http.requests_total} reqs</b>
          <div style={{ marginTop: 6, fontSize: 11.5, color: 'rgba(255,255,255,.72)' }}>
            Inference: {prom.inference.success_count} ok / {prom.inference.error_count} err
            {prom.inference.avg_latency_ms != null ? ` · ${prom.inference.avg_latency_ms} ms` : ' · No inference yet'}
          </div>
        </div>
      </div>

      {/* Pipeline Status & Recent Runs */}
      <div className="cx-grid" style={{ gridTemplateColumns: '1.15fr 1fr' }}>
        <div className="cx-card cx-glass">
          <div className="cx-between" style={{ marginBottom: 12 }}>
            <div>
              <div className="cx-label">Pipeline Readiness & Controls</div>
              <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.7)', marginTop: 2 }}>
                Authoritative AHP precedence active; automatic model promotion disabled.
              </div>
            </div>
            <ProvenanceBadge kind="LIVE" />
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
            {[
              ['Spatial Dataset (1,879)', pipeline_status.dataset_loaded ? 'Loaded' : 'Offline', pipeline_status.dataset_loaded],
              ['Surrogate Container', pipeline_status.surrogate_model_loaded ? 'Loaded' : 'Unloaded', pipeline_status.surrogate_model_loaded],
              ['Registry Checksums', pipeline_status.registry_verified ? 'Verified' : 'Failed', pipeline_status.registry_verified],
              ['Challenger Staged', pipeline_status.challenger_staged ? 'v1.1.0-candidate' : 'None', pipeline_status.challenger_staged],
              ['Auto-Promotion', pipeline_status.auto_promotion_enabled ? 'Enabled' : 'Disabled (Safe)', !pipeline_status.auto_promotion_enabled],
            ].map(([name, val, ok]: any) => (
              <div
                key={name}
                style={{ padding: 12, borderRadius: 14, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)' }}
              >
                <div style={{ fontSize: 11.5, color: 'rgba(255,255,255,.68)' }}>{name}</div>
                <div className="cx-row" style={{ gap: 6, marginTop: 6, fontWeight: 700, fontSize: 13 }}>
                  <CheckCircle2 size={14} color={ok ? '#9BE7D8' : '#FFACA4'} />
                  {val}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="cx-card cx-glass">
          <div className="cx-between" style={{ marginBottom: 12 }}>
            <div>
              <div className="cx-label">Latest Experiment Runs & Quick Navigation</div>
              <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.7)', marginTop: 2 }}>
                Stored Phase 3 experiment timestamps (not live streaming metrics).
              </div>
            </div>
            <ProvenanceBadge kind="EXPERIMENT" />
          </div>
          <div style={{ display: 'grid', gap: 8, fontSize: 12.5 }}>
            <div className="cx-between" style={{ padding: '8px 10px', borderRadius: 10, background: 'rgba(255,255,255,.05)' }}>
              <span>Sprint 2 · Drift Simulation</span>
              <span className="cx-mono" style={{ fontSize: 11 }}>{fmtUtc(overview.last_experiment_runs.sprint2_drift_utc)}</span>
            </div>
            <div className="cx-between" style={{ padding: '8px 10px', borderRadius: 10, background: 'rgba(255,255,255,.05)' }}>
              <span>Sprint 3 · Performance Degradation</span>
              <span className="cx-mono" style={{ fontSize: 11 }}>{fmtUtc(overview.last_experiment_runs.sprint3_degradation_utc)}</span>
            </div>
            <div className="cx-between" style={{ padding: '8px 10px', borderRadius: 10, background: 'rgba(255,255,255,.05)' }}>
              <span>Sprint 4 · Retraining & Challenger</span>
              <span className="cx-mono" style={{ fontSize: 11 }}>{fmtUtc(overview.last_experiment_runs.sprint4_retraining_utc)}</span>
            </div>
          </div>
          <div className="cx-row" style={{ marginTop: 12, flexWrap: 'wrap', gap: 8 }}>
            <button className="cx-btn" style={{ padding: '7px 12px', fontSize: 12 }} onClick={() => onJumpTab('dq_drift')}>
              Inspect Drift & Quality
            </button>
            <button className="cx-btn" style={{ padding: '7px 12px', fontSize: 12 }} onClick={() => onJumpTab('retrain_challenger')}>
              Compare Champion vs Challenger
            </button>
            <button className="cx-btn" style={{ padding: '7px 12px', fontSize: 12 }} onClick={() => onJumpTab('registry_infra')}>
              Registry & Live Metrics
            </button>
          </div>
        </div>
      </div>

      {/* Latest Retraining Summary Banner */}
      {retraining_trigger.available && (
        <div className="cx-card cx-glass" style={{ padding: '14px 18px' }}>
          <div className="cx-between" style={{ flexWrap: 'wrap', gap: 10 }}>
            <div className="cx-row" style={{ gap: 10, flexWrap: 'wrap' }}>
              <ProvenanceBadge kind="EXPERIMENT" />
              <span style={{ fontSize: 13, fontWeight: 600 }}>
                Latest Retraining Policy Evaluation: {retraining_trigger.retrain_recommended_count} of {retraining_trigger.signals_evaluated} signals recommended candidate retraining
                ({(retraining_trigger.retrain_recommended_signals || []).join(', ') || 'none'}).
              </span>
            </div>
            <span className="cx-mono" style={{ fontSize: 11.5, color: '#9BE7D8' }}>
              Human Approval Required · Auto-Promote: {String(retraining_trigger.auto_promote_permitted)}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
