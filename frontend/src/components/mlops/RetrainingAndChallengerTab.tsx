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
  mlopsChartTip,
} from './MlopsShared';

const ACTION_TONE: Record<string, 'ok' | 'warn' | 'bad' | 'neutral'> = {
  NO_ACTION_HEALTHY: 'ok',
  INVESTIGATE_DRIFT_AND_MONITOR: 'warn',
  STRESS_TEST_SENSITIVITY_ALERT_ONLY: 'warn',
  DATA_REMEDIATION_AND_PIPELINE_FIX: 'bad',
  RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW: 'bad',
};

export const RetrainingAndChallengerTab: React.FC<{ experiments: MlopsExperimentsData }> = ({ experiments }) => {
  const trigEnv = experiments.sprint4_retraining_trigger;
  const compEnv = experiments.sprint4_champion_challenger;
  const gatesEnv = experiments.sprint4_candidate_gates;

  const decisions: any[] = trigEnv.data?.decisions || [];
  const [selectedSignal, setSelectedSignal] = useState<string>(
    decisions.find((d) => d.should_retrain)?.signal_id || decisions[0]?.signal_id || ''
  );
  const activeDec = decisions.find((d) => d.signal_id === selectedSignal) || decisions[0];

  const comp = compEnv.data;
  const champM = comp?.champion?.test_evaluation?.metrics;
  const chalM = comp?.challenger?.test_evaluation?.metrics;
  const champCov = comp?.champion?.test_evaluation?.data_quality_coverage;
  const chalCov = comp?.challenger?.test_evaluation?.data_quality_coverage;
  const deltas = comp?.comparison?.test_deltas_challenger_minus_champion;
  const gates = gatesEnv.data || comp?.quality_gates;

  const tradeOffChart =
    champM && chalM
      ? [
          { metric: 'Accuracy', Champion: Number((champM.accuracy * 100).toFixed(2)), Challenger: Number((chalM.accuracy * 100).toFixed(2)) },
          { metric: 'Macro F1', Champion: Number((champM.macro_f1 * 100).toFixed(2)), Challenger: Number((chalM.macro_f1 * 100).toFixed(2)) },
          { metric: 'Weighted F1', Champion: Number((champM.weighted_f1 * 100).toFixed(2)), Challenger: Number((chalM.weighted_f1 * 100).toFixed(2)) },
          { metric: 'Low Recall', Champion: Number((champM.low_tier_recall * 100).toFixed(2)), Challenger: Number((chalM.low_tier_recall * 100).toFixed(2)) },
          { metric: 'AHP Agree', Champion: Number((champM.ahp_agreement_rate * 100).toFixed(2)), Challenger: Number((chalM.ahp_agreement_rate * 100).toFixed(2)) },
        ]
      : [];

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {/* Section 5: Retraining Trigger Monitoring */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Retraining Trigger Policy Decisions (Sprint 4)</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Evaluates structured signals. Drift alone triggers investigation; data-quality errors trigger remediation; retraining never auto-promotes.
            </div>
          </div>
          <div className="cx-row" style={{ gap: 6 }}>
            <ProvenanceBadge kind="EXPERIMENT" />
            <StatusPill tone="ok" label="Human Approval Required · Auto-Promote: False" />
          </div>
        </div>

        {!trigEnv.available ? (
          <UnavailableCard title="Retraining Trigger Report Unavailable" reason={trigEnv.reason} />
        ) : (
          <div className="cx-grid" style={{ gridTemplateColumns: '1.25fr 1fr' }}>
            <div style={{ overflowX: 'auto', maxHeight: 330 }}>
              <table className="cx-table">
                <thead>
                  <tr>
                    <th>Signal ID</th>
                    <th>Triggers</th>
                    <th>Recommended Action</th>
                    <th>Retrain?</th>
                  </tr>
                </thead>
                <tbody>
                  {decisions.map((d) => {
                    const isSel = d.signal_id === activeDec?.signal_id;
                    return (
                      <tr
                        key={d.signal_id}
                        onClick={() => setSelectedSignal(d.signal_id)}
                        style={{ background: isSel ? 'rgba(155,231,216,.12)' : undefined }}
                      >
                        <td className="cx-mono" style={{ fontSize: 11.5 }}>{d.signal_id}</td>
                        <td className="cx-mono" style={{ fontSize: 11 }}>{(d.trigger_types || []).join(', ')}</td>
                        <td>
                          <StatusPill tone={ACTION_TONE[d.recommended_action] || 'neutral'} label={d.recommended_action} />
                        </td>
                        <td>
                          <StatusPill tone={d.should_retrain ? 'warn' : 'neutral'} label={d.should_retrain ? 'YES' : 'NO'} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {activeDec && (
              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.06)', border: '1px solid var(--line-soft)', display: 'grid', gap: 8, alignContent: 'start' }}>
                <div className="cx-between">
                  <b className="cx-mono" style={{ fontSize: 13 }}>{activeDec.signal_id}</b>
                  <ProvenanceBadge kind={activeDec.is_synthetic_evidence ? 'SYNTHETIC' : 'EXPERIMENT'} />
                </div>
                <div style={{ fontSize: 12, color: 'rgba(255,255,255,.72)' }}>
                  <b>Provenance:</b> {activeDec.signal_provenance}
                </div>
                <div style={{ fontSize: 12 }}>
                  <b>Policy Reasoning:</b>
                  <ul style={{ margin: '6px 0 0', paddingLeft: 18, color: 'rgba(255,255,255,.82)', lineHeight: 1.5 }}>
                    {(activeDec.reasons || []).map((r: string, idx: number) => (
                      <li key={idx}>{r}</li>
                    ))}
                  </ul>
                </div>
                <div className="cx-mono" style={{ fontSize: 11, color: '#9BE7D8' }}>
                  auto_promote_permitted={String(activeDec.auto_promote_permitted)} · human_approval_required={String(activeDec.human_approval_required)}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 6: Champion vs Challenger */}
      <div className="cx-card cx-glass">
        <div className="cx-between" style={{ marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <div>
            <div className="cx-label">Champion vs Challenger Paired Comparison (Held-Out Test N=282)</div>
            <div style={{ fontSize: 12.5, color: 'rgba(255,255,255,.72)', marginTop: 2 }}>
              Champion <code>v1.0.0</code> remains production. Challenger <code>v1.1.0-candidate</code> is staged read-only (no promotion controls here).
            </div>
          </div>
          <div className="cx-row" style={{ gap: 6 }}>
            <ProvenanceBadge kind="EXPERIMENT" />
            <StatusPill
              tone={gates?.overall_status === 'PASS' ? 'ok' : 'bad'}
              label={gates ? `${gates.overall_status} · ${gates.promotion_eligibility}` : 'Gates Unavailable'}
            />
          </div>
        </div>

        {!compEnv.available || !champM || !chalM ? (
          <UnavailableCard title="Champion vs Challenger Comparison Unavailable" reason={compEnv.reason} />
        ) : (
          <div style={{ display: 'grid', gap: 16 }}>
            <div className="cx-grid" style={{ gridTemplateColumns: '1fr 1.15fr' }}>
              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)' }}>
                <div className="cx-label" style={{ marginBottom: 8 }}>Metric Comparison (%) — Recall vs Precision Trade-Off</div>
                <div style={{ height: 245 }}>
                  <ResponsiveContainer>
                    <BarChart data={tradeOffChart} margin={{ left: -12 }}>
                      <CartesianGrid vertical={false} stroke="rgba(255,255,255,.1)" />
                      <XAxis dataKey="metric" tick={{ fill: 'rgba(255,255,255,.76)', fontSize: 11 }} />
                      <YAxis domain={[60, 102]} tick={{ fill: 'rgba(255,255,255,.6)', fontSize: 11 }} />
                      <Tooltip {...mlopsChartTip} />
                      <Legend wrapperStyle={{ fontSize: 11.5 }} />
                      <Bar dataKey="Champion" name="Champion (v1.0.0)" fill="#6EC3F5" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Challenger" name="Challenger (v1.1.0-candidate)" fill="#9BE7D8" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div style={{ overflowX: 'auto' }}>
                <table className="cx-table">
                  <thead>
                    <tr>
                      <th>Metric (Test N=282)</th>
                      <th>Champion (v1.0.0)</th>
                      <th>Challenger (v1.1.0-candidate)</th>
                      <th>Delta</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ['Accuracy', fmtNum(champM.accuracy, 4), fmtNum(chalM.accuracy, 4), fmtSigned(deltas?.accuracy_delta, 4)],
                      ['Macro F1', fmtNum(champM.macro_f1, 4), fmtNum(chalM.macro_f1, 4), fmtSigned(deltas?.macro_f1_delta, 4)],
                      ['Weighted F1', fmtNum(champM.weighted_f1, 4), fmtNum(chalM.weighted_f1, 4), fmtSigned(deltas?.weighted_f1_delta, 4)],
                      ['Low-Tier Recall', fmtNum(champM.low_tier_recall, 4), fmtNum(chalM.low_tier_recall, 4), fmtSigned(deltas?.low_tier_recall_delta, 4)],
                      ['Log Loss', fmtNum(champM.log_loss, 4), fmtNum(chalM.log_loss, 4), fmtSigned(deltas?.log_loss_delta, 4)],
                      ['Brier (High / Low / Med)', `${fmtNum(champM.brier_scores?.High, 3)} / ${fmtNum(champM.brier_scores?.Low, 3)} / ${fmtNum(champM.brier_scores?.Medium, 3)}`, `${fmtNum(chalM.brier_scores?.High, 3)} / ${fmtNum(chalM.brier_scores?.Low, 3)} / ${fmtNum(chalM.brier_scores?.Medium, 3)}`, '—'],
                      ['AHP Disagreements', String(champM.ahp_disagreement_count), String(chalM.ahp_disagreement_count), `${deltas?.ahp_disagreement_count_delta >= 0 ? '+' : ''}${deltas?.ahp_disagreement_count_delta}`],
                      ['Boundary Case Ratio', fmtPct(champM.boundary_case_ratio, 2), fmtPct(chalM.boundary_case_ratio, 2), fmtSigned(deltas?.boundary_case_ratio_delta, 4)],
                      ['Coverage (Valid/Total)', `${champCov?.valid_samples_evaluated}/${champCov?.total_samples}`, `${chalCov?.valid_samples_evaluated}/${chalCov?.total_samples}`, '0'],
                    ].map(([m, cVal, kVal, dVal]) => (
                      <tr key={m} style={{ cursor: 'default' }}>
                        <td>{m}</td>
                        <td className="cx-mono">{cVal}</td>
                        <td className="cx-mono">{kVal}</td>
                        <td className="cx-mono" style={{ color: dVal.startsWith('+') && m === 'Low-Tier Recall' ? '#9BE7D8' : undefined }}>{dVal}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="cx-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)' }}>
                <ConfusionMatrixGrid
                  title="Champion (v1.0.0) Test Confusion Matrix"
                  labels={champM.confusion_matrix.labels}
                  matrix={champM.confusion_matrix.matrix}
                />
              </div>
              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)' }}>
                <ConfusionMatrixGrid
                  title="Challenger (v1.1.0-candidate) Test Confusion Matrix"
                  labels={chalM.confusion_matrix.labels}
                  matrix={chalM.confusion_matrix.matrix}
                />
              </div>
            </div>

            {gates && (
              <div style={{ padding: 14, borderRadius: 16, background: 'rgba(255,255,255,.05)' }}>
                <div className="cx-between" style={{ marginBottom: 8 }}>
                  <div className="cx-label">Candidate Quality Gates (`configs/model_quality_gates.json`)</div>
                  <StatusPill tone={gates.overall_status === 'PASS' ? 'ok' : 'bad'} label={`${gates.overall_status} · Human Review Mandatory`} />
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 8 }}>
                  {(gates.checks || []).map((chk: any) => (
                    <div key={chk.name} className="cx-between" style={{ padding: '8px 10px', borderRadius: 10, background: 'rgba(255,255,255,.05)', fontSize: 12 }}>
                      <span className="cx-mono" style={{ fontSize: 11 }}>{chk.name}</span>
                      <span className="cx-row" style={{ gap: 6 }}>
                        <span className="cx-mono" style={{ fontSize: 11 }}>{String(chk.measured)}</span>
                        <StatusPill tone={chk.passed ? 'ok' : 'bad'} label={chk.passed ? 'PASS' : 'FAIL'} />
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
