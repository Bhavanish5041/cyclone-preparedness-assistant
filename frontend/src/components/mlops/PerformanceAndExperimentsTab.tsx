import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MlopsExperimentsData } from '../../types/mlops';
import {
  ConfusionMatrixGrid,
  ProvenanceBadge,
  StatusPill,
  UnavailableCard,
  fmtNum,
  fmtPct,
  fmtSigned,
  fmtUtc,
  mlopsChartTip,
} from './MlopsShared';

export const PerformanceAndExperimentsTab: React.FC<{ experiments: MlopsExperimentsData }> = ({ experiments }) => {
  const s3Env = experiments.sprint3_degradation;
  const s2Env = experiments.sprint2_drift;
  const s4CompEnv = experiments.sprint4_champion_challenger;
  const scenarios: any[] = s3Env.data?.scenarios || [];
  const [selectedId, setSelectedId] = useState<string>(scenarios[0]?.scenario_id || 'baseline_holdout_test');

  const selected = scenarios.find((s) => s.scenario_id === selectedId) || scenarios[0];

  const chartData = scenarios.map((sc) => ({
    name: sc.scenario_id
      .replace('baseline_holdout_test', 'Baseline')
      .replace('covariate_shift_hinterland_weighted', 'Cov. Hinterland')
      .replace('covariate_shift_coastal_weighted', 'Cov. Coastal')
      .replace('feature_perturbation_moderate', 'Perturb. Mod*')
      .replace('feature_perturbation_severe', 'Perturb. Sev*')
      .replace('missingness_data_quality_degradation', 'Missingness'),
    Accuracy: Number(((sc.performance_metrics?.accuracy || 0) * 100).toFixed(2)),
    EffCoverage: Number(((sc.sample_counts?.effective_coverage_accuracy || 0) * 100).toFixed(2)),
    MacroF1: Number(((sc.performance_metrics?.macro_f1 || 0) * 100).toFixed(2)),
    LowRecall: Number(((sc.low_tier_recall || 0) * 100).toFixed(2)),
  }));

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Section 4: Model Performance & Degradation */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Model Performance & Degradation Experiments (Sprint 3)</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Evaluates <code>village-preparedness-classifier:v1.0.0</code> on held-out split (N=282, Low=23).
              (*) Feature-perturbation scenarios hold original AHP labels fixed to measure input sensitivity only.
            </div>
          </div>
          <div className="cx-row" style={{ gap: 6 }}>
            <ProvenanceBadge kind="EXPERIMENT" />
            <ProvenanceBadge kind="SYNTHETIC" text="PERTURBATIONS SYNTHETIC" />
          </div>
        </div>

        {!s3Env.available ? (
          <UnavailableCard title="Sprint 3 Performance Degradation Report Unavailable" reason={s3Env.reason} />
        ) : (
          <div style={{ display: 'grid', gap: 16 }}>
            <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)' }}>
              <div className="cx-label" style={{ marginBottom: 8 }}>
                Accuracy, Effective Coverage, Macro F1 & Low-Tier Recall (%) Across Scenarios
              </div>
              <div style={{ height: 260 }}>
                <ResponsiveContainer>
                  <BarChart data={chartData} margin={{ left: -12, bottom: 10 }}>
                    <CartesianGrid vertical={false} stroke="rgba(255,255,255,.1)" />
                    <XAxis dataKey="name" tick={{ fill: 'rgba(255,255,255,.76)', fontSize: 11 }} />
                    <YAxis domain={[0, 105]} tick={{ fill: 'rgba(255,255,255,.6)', fontSize: 11 }} />
                    <Tooltip {...mlopsChartTip} />
                    <Legend wrapperStyle={{ fontSize: 11.5 }} />
                    <Bar dataKey="Accuracy" name="Valid Accuracy %" fill="#6EC3F5" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="EffCoverage" name="Eff. Coverage Acc %" fill="#9BE7D8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="MacroF1" name="Macro F1 %" fill="#F5A94A" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="LowRecall" name="Low Recall %" fill="#FF6B5E" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div style={{ overflowX: 'auto' }}>
              <table className="cx-table">
                <thead>
                  <tr>
                    <th>Scenario</th>
                    <th>Label Type</th>
                    <th>Valid/Total</th>
                    <th>Accuracy (Δ)</th>
                    <th>Eff. Cov. (Δ)</th>
                    <th>Macro F1 (Δ)</th>
                    <th>Low Recall (Δ)</th>
                    <th>Log Loss</th>
                    <th>Boundary %</th>
                  </tr>
                </thead>
                <tbody>
                  {scenarios.map((sc) => {
                    const pm = sc.performance_metrics;
                    const cnt = sc.sample_counts;
                    const d = sc.delta_vs_baseline;
                    const isSel = sc.scenario_id === selected?.scenario_id;
                    return (
                      <tr
                        key={sc.scenario_id}
                        onClick={() => setSelectedId(sc.scenario_id)}
                        style={{ background: isSel ? 'rgba(155,231,216,.12)' : undefined }}
                      >
                        <td className="cx-mono">{sc.scenario_id}</td>
                        <td>
                          <StatusPill
                            tone={sc.is_synthetic_perturbation ? 'warn' : 'ok'}
                            label={sc.category === 'feature_perturbation_robustness' ? 'Fixed Labels*' : sc.is_synthetic_perturbation ? 'No-Impute' : 'Valid AHP'}
                          />
                        </td>
                        <td className="cx-mono">{cnt.valid_samples_evaluated}/{cnt.total_samples}</td>
                        <td className="cx-mono">
                          {fmtNum(pm?.accuracy, 4)} {d ? `(${fmtSigned(d.accuracy_delta, 3)})` : ''}
                        </td>
                        <td className="cx-mono">
                          {fmtNum(cnt.effective_coverage_accuracy, 4)} {d ? `(${fmtSigned(d.effective_coverage_accuracy_delta, 3)})` : ''}
                        </td>
                        <td className="cx-mono">
                          {fmtNum(pm?.macro_f1, 4)} {d ? `(${fmtSigned(d.macro_f1_delta, 3)})` : ''}
                        </td>
                        <td className="cx-mono" style={{ color: (sc.low_tier_recall ?? 1) < 0.7 ? '#FFACA4' : undefined }}>
                          {fmtNum(sc.low_tier_recall, 4)} {d ? `(${fmtSigned(d.low_tier_recall_delta, 3)})` : ''}
                        </td>
                        <td className="cx-mono">{fmtNum(pm?.log_loss_value, 4)}</td>
                        <td className="cx-mono">{fmtPct(pm?.boundary_case_ratio, 1)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {selected && selected.performance_metrics && (
              <div className="cx-grid" style={{ gridTemplateColumns: '1.15fr 1fr' }}>
                <div style={{ padding: 16, borderRadius: 16, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)' }}>
                  <div className="cx-between" style={{ marginBottom: 8 }}>
                    <b style={{ fontSize: 14.5 }}>{selected.title}</b>
                    <ProvenanceBadge kind={selected.is_synthetic_perturbation ? 'SYNTHETIC' : 'EXPERIMENT'} />
                  </div>
                  <p style={{ margin: '0 0 8px', fontSize: 12, color: 'rgba(255,255,255,.76)', lineHeight: 1.5 }}>
                    <b>Label Semantics:</b> {selected.label_semantics}
                  </p>
                  <p style={{ margin: '0 0 10px', fontSize: 12, color: 'rgba(255,255,255,.68)', lineHeight: 1.5 }}>
                    <b>Perturbation / Sampling:</b> {selected.perturbation_details}
                  </p>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8, fontSize: 12 }}>
                    <div style={{ padding: 10, borderRadius: 10, background: 'rgba(255,255,255,.05)' }}>
                      <span style={{ color: 'rgba(255,255,255,.65)' }}>Weighted F1</span>
                      <div className="cx-mono" style={{ fontWeight: 700, marginTop: 3 }}>{fmtNum(selected.performance_metrics.weighted_f1, 4)}</div>
                    </div>
                    <div style={{ padding: 10, borderRadius: 10, background: 'rgba(255,255,255,.05)' }}>
                      <span style={{ color: 'rgba(255,255,255,.65)' }}>AHP Agreement</span>
                      <div className="cx-mono" style={{ fontWeight: 700, marginTop: 3 }}>{fmtPct(selected.performance_metrics.ahp_agreement_rate, 2)}</div>
                    </div>
                    <div style={{ padding: 10, borderRadius: 10, background: 'rgba(255,255,255,.05)' }}>
                      <span style={{ color: 'rgba(255,255,255,.65)' }}>Brier (Low)</span>
                      <div className="cx-mono" style={{ fontWeight: 700, marginTop: 3 }}>
                        {fmtNum(selected.performance_metrics.brier_scores?.Low, 4)}
                      </div>
                    </div>
                  </div>
                </div>

                <div style={{ padding: 16, borderRadius: 16, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)' }}>
                  <ConfusionMatrixGrid
                    title={`Confusion Matrix · ${selected.scenario_id}`}
                    labels={selected.performance_metrics.confusion_matrix.labels}
                    matrix={selected.performance_metrics.confusion_matrix.matrix}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 8: Experiment History Archive */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 10 }}>
          <div>
            <div className="cx-label">Phase 3 Experiment Artifacts Inventory</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Sourced directly from allowlisted JSON artifacts on disk (zero fabricated history).
            </div>
          </div>
          <ProvenanceBadge kind="EXPERIMENT" />
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 10 }}>
          {[
            ['Sprint 2 · Drift Simulation', s2Env, s2Env.data?.experiment_metadata?.generated_at_utc, `${s2Env.data?.scenarios?.length || 0} scenarios (N=500)`],
            ['Sprint 3 · Degradation', s3Env, s3Env.data?.experiment_metadata?.generated_at_utc, `${s3Env.data?.scenarios?.length || 0} scenarios (N=282)`],
            ['Sprint 4 · Champion vs Challenger', s4CompEnv, s4CompEnv.data?.experiment_metadata?.timestamp_utc, `Gates: ${s4CompEnv.data?.quality_gates?.overall_status || 'Unavailable'}`],
          ].map(([title, env, ts, detail]: any) => (
            <div key={title} style={{ padding: 14, borderRadius: 14, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)' }}>
              <div className="cx-between" style={{ marginBottom: 6 }}>
                <b style={{ fontSize: 13 }}>{title}</b>
                <StatusPill tone={env.available ? 'ok' : 'bad'} label={env.available ? 'AVAILABLE' : 'UNAVAILABLE'} />
              </div>
              <div className="cx-mono" style={{ fontSize: 11, color: 'rgba(255,255,255,.68)' }}>{env.report_path}</div>
              <div style={{ fontSize: 12, marginTop: 6 }}>{env.available ? detail : env.reason}</div>
              <div className="cx-mono" style={{ fontSize: 11, color: '#9BE7D8', marginTop: 4 }}>{fmtUtc(ts)}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
