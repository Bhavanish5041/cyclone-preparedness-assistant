import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MlopsExperimentsData } from '../../types/mlops';
import { ProvenanceBadge, StatusPill, UnavailableCard, fmtNum, fmtPct, mlopsChartTip } from './MlopsShared';

export const DataQualityAndDriftTab: React.FC<{
  experiments: MlopsExperimentsData;
  onOpenSyntheticLab?: () => void;
}> = ({ experiments, onOpenSyntheticLab }) => {
  const s2Env = experiments.sprint2_drift;
  const s3Env = experiments.sprint3_degradation;
  const s2Scenarios: any[] = s2Env.data?.scenarios || [];
  const s3Scenarios: any[] = s3Env.data?.scenarios || [];
  const [selectedDriftId, setSelectedDriftId] = useState<string>(
    s2Scenarios[1]?.scenario_id || s2Scenarios[0]?.scenario_id || ''
  );

  const selectedDrift = s2Scenarios.find((s) => s.scenario_id === selectedDriftId) || s2Scenarios[0];
  const missS3 = s3Scenarios.find((s) => s.scenario_id === 'missingness_data_quality_degradation');
  const missS2 = s2Scenarios.find((s) => s.scenario_id === 'missingness_data_quality_degradation');

  const driftChartData = s2Scenarios.map((s) => ({
    name: s.scenario_id.replace('synthetic_', 'syn_').replace('_data_quality_degradation', '_missing'),
    driftPct: Number(((s.drift_summary?.drift_share || 0) * 100).toFixed(1)),
    driftedCount: s.drift_summary?.drifted_features_count || 0,
    alert: Boolean(s.drift_summary?.dataset_drift_detected),
  }));

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Section 2: Data Quality Monitoring */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Data Quality & Coverage Monitoring</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Strict 26-feature schema validation with zero silent imputation. Rejected rows reduce effective coverage.
            </div>
          </div>
          <div className="cx-row" style={{ gap: 6 }}>
            <ProvenanceBadge kind="EXPERIMENT" />
            <ProvenanceBadge kind="SYNTHETIC" text="SYNTHETIC MISSINGNESS" />
          </div>
        </div>

        {!s3Env.available ? (
          <UnavailableCard title="Sprint 3 Data Quality Results Unavailable" reason={s3Env.reason} />
        ) : (
          <div style={{ display: 'grid', gap: 14 }}>
            <div style={{ overflowX: 'auto' }}>
              <table className="cx-table">
                <thead>
                  <tr>
                    <th>Scenario</th>
                    <th>Schema Valid</th>
                    <th>Valid / Total</th>
                    <th>Rejected (%)</th>
                    <th>Valid-Subset Acc</th>
                    <th>Effective Coverage Acc</th>
                  </tr>
                </thead>
                <tbody>
                  {s3Scenarios.map((sc) => {
                    const cnt = sc.sample_counts;
                    const valid = sc.schema_validation?.batch_schema_valid;
                    return (
                      <tr key={sc.scenario_id} style={{ cursor: 'default' }}>
                        <td className="cx-mono">{sc.scenario_id}</td>
                        <td>
                          <StatusPill tone={valid ? 'ok' : 'bad'} label={valid ? 'VALID' : 'REJECTED'} />
                        </td>
                        <td className="cx-mono">{cnt.valid_samples_evaluated}/{cnt.total_samples}</td>
                        <td className="cx-mono" style={{ color: cnt.rejected_invalid_samples > 0 ? '#FFACA4' : undefined }}>
                          {cnt.rejected_invalid_samples} ({fmtPct(cnt.rejection_rate, 1)})
                        </td>
                        <td className="cx-mono">{fmtNum(sc.performance_metrics?.accuracy, 4)}</td>
                        <td className="cx-mono" style={{ fontWeight: 700, color: cnt.rejected_invalid_samples > 0 ? '#FFD294' : '#9BE7D8' }}>
                          {fmtNum(cnt.effective_coverage_accuracy, 4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {missS3 && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 14,
                  background: 'rgba(255,107,94,.1)',
                  border: '1px solid rgba(255,107,94,.35)',
                  fontSize: 12.5,
                  lineHeight: 1.55,
                }}
              >
                <b>Coverage Safeguard (Sprint 3 Missingness):</b> Valid-subset accuracy appears high (
                <code>{fmtNum(missS3.performance_metrics?.accuracy, 4)}</code>), but{' '}
                <b>{missS3.sample_counts.rejected_invalid_samples} / {missS3.sample_counts.total_samples}</b> (
                {fmtPct(missS3.sample_counts.rejection_rate, 1)}) rows were rejected due to nulls (
                <span className="cx-mono">{JSON.stringify(missS3.schema_validation?.null_counts)}</span>), dropping{' '}
                <b>effective coverage accuracy to {fmtNum(missS3.sample_counts.effective_coverage_accuracy, 4)}</b>.
                {missS2 && ` Sprint 2 batch simulation also flagged ${missS2.data_quality_issues?.total_null_cells || 0} null cells across 500 rows.`}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 3: Synthetic Drift Monitoring */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Synthetic Drift Simulation & Detection (Sprint 2)</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Distributional shifts (KS α=0.05, Wasserstein, PSI) vs training split (N=1,315). Drift alone does NOT prove model degradation.
            </div>
          </div>
          <div className="cx-row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <ProvenanceBadge kind="SYNTHETIC" text="SYNTHETIC EXPERIMENT DATA ONLY" />
            {onOpenSyntheticLab && (
              <button type="button" className="cx-btn" style={{ padding: '6px 12px', fontSize: 12 }} onClick={onOpenSyntheticLab}>
                Run Controlled Drift Experiments →
              </button>
            )}
          </div>
        </div>

        {!s2Env.available ? (
          <UnavailableCard title="Sprint 2 Drift Simulation Unavailable" reason={s2Env.reason} />
        ) : (
          <div style={{ display: 'grid', gap: 16 }}>
            <div className="cx-grid" style={{ gridTemplateColumns: '1.15fr 1fr' }}>
              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)' }}>
                <div className="cx-label" style={{ marginBottom: 8 }}>Drifted Feature Share (%) by Synthetic Scenario</div>
                <div style={{ height: 220 }}>
                  <ResponsiveContainer>
                    <BarChart data={driftChartData} margin={{ left: -12, bottom: 18 }}>
                      <CartesianGrid vertical={false} stroke="rgba(255,255,255,.1)" />
                      <XAxis dataKey="name" tick={{ fill: 'rgba(255,255,255,.72)', fontSize: 10.5 }} interval={0} angle={-12} textAnchor="end" />
                      <YAxis domain={[0, 100]} tick={{ fill: 'rgba(255,255,255,.6)', fontSize: 11 }} />
                      <Tooltip {...mlopsChartTip} />
                      <ReferenceLine y={33} stroke="#F5A94A" strokeDasharray="4 4" />
                      <Bar dataKey="driftPct" name="Drift Share (%)" radius={[8, 8, 4, 4]}>
                        {driftChartData.map((d) => (
                          <Cell key={d.name} fill={d.alert ? '#F5A94A' : '#6EC3F5'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div style={{ fontSize: 11, color: 'rgba(255,255,255,.6)' }}>
                  Dashed line: 33% native dataset-drift alert threshold (seed={s2Env.data?.experiment_metadata?.seed}, N=500/scenario).
                </div>
              </div>

              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)', display: 'grid', gap: 8 }}>
                <div className="cx-label">Scenario Selector</div>
                <div style={{ display: 'grid', gap: 6 }}>
                  {s2Scenarios.map((sc) => {
                    const active = sc.scenario_id === selectedDrift?.scenario_id;
                    return (
                      <button
                        key={sc.scenario_id}
                        onClick={() => setSelectedDriftId(sc.scenario_id)}
                        className="cx-between"
                        style={{
                          padding: '9px 12px',
                          borderRadius: 12,
                          border: active ? '1px solid #9BE7D8' : '1px solid var(--line-soft)',
                          background: active ? 'rgba(155,231,216,.16)' : 'rgba(255,255,255,.04)',
                          color: '#fff',
                          cursor: 'pointer',
                          fontFamily: 'inherit',
                          fontSize: 12,
                          textAlign: 'left',
                        }}
                      >
                        <span className="cx-mono">{sc.scenario_id}</span>
                        <span className="cx-row" style={{ gap: 6 }}>
                          <span className="cx-mono">{sc.drift_summary.drifted_features_count}/26</span>
                          <StatusPill
                            tone={sc.drift_summary.dataset_drift_detected ? 'warn' : 'ok'}
                            label={sc.drift_summary.dataset_drift_detected ? 'DRIFT' : 'NOMINAL'}
                          />
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {selectedDrift && (
              <div style={{ padding: 16, borderRadius: 16, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)' }}>
                <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
                  <div>
                    <b style={{ fontSize: 15 }}>{selectedDrift.title}</b>
                    <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)', marginTop: 3 }}>
                      {selectedDrift.scenario_documentation?.description}
                    </div>
                  </div>
                  <div className="cx-row" style={{ gap: 8 }}>
                    <StatusPill tone={selectedDrift.drift_summary.dataset_drift_detected ? 'warn' : 'ok'} label={`Share: ${fmtPct(selectedDrift.drift_summary.drift_share, 1)}`} />
                    <StatusPill tone="neutral" label={`Max PSI: ${fmtNum(selectedDrift.drift_summary.max_psi, 3)}`} />
                  </div>
                </div>

                {selectedDrift.gradual_window_progression && (
                  <div style={{ fontSize: 12, marginBottom: 10, color: '#9BE7D8' }}>
                    <b>Gradual Windows:</b>{' '}
                    {selectedDrift.gradual_window_progression
                      .map((w: any) => `${w.window}: ${w.drifted_features_count}/26 (${fmtPct(w.drift_share, 1)})`)
                      .join(' → ')}
                  </div>
                )}

                <div style={{ marginBottom: 10, fontSize: 12 }}>
                  <b>Drifted Features ({selectedDrift.drift_summary.drifted_features.length}): </b>
                  {selectedDrift.drift_summary.drifted_features.length === 0 ? (
                    <span style={{ color: 'rgba(255,255,255,.65)' }}>None</span>
                  ) : (
                    <span className="cx-mono" style={{ color: '#FFD294' }}>
                      {selectedDrift.drift_summary.drifted_features.join(', ')}
                    </span>
                  )}
                </div>

                <div style={{ overflowX: 'auto' }}>
                  <table className="cx-table">
                    <thead>
                      <tr>
                        <th>Top Feature</th>
                        <th>KS Statistic</th>
                        <th>p-value</th>
                        <th>Wasserstein</th>
                        <th>PSI</th>
                        <th>Drifted</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(selectedDrift.feature_level_drift || []).slice(0, 6).map((f: any) => (
                        <tr key={f.feature} style={{ cursor: 'default' }}>
                          <td className="cx-mono">{f.feature}</td>
                          <td className="cx-mono">{fmtNum(f.ks_statistic, 4)}</td>
                          <td className="cx-mono">{Number(f.p_value).toExponential(2)}</td>
                          <td className="cx-mono">{fmtNum(f.wasserstein_distance, 4)}</td>
                          <td className="cx-mono">{fmtNum(f.psi, 4)}</td>
                          <td><StatusPill tone={f.drift_detected ? 'warn' : 'ok'} label={f.drift_detected ? 'YES' : 'NO'} /></td>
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
    </div>
  );
};
