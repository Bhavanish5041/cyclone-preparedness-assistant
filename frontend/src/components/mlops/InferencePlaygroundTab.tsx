import React, { useState } from 'react';
import { AlertCircle, CheckCircle2, Play, RefreshCw, ShieldAlert } from 'lucide-react';
import { predictModelTier } from '../../services/mlopsApi';
import { ModelPredictionResponse } from '../../types/mlops';
import { ProvenanceBadge, StatusPill } from './MlopsShared';

type PresetKey = 'High' | 'Medium' | 'Low';

const FEATURE_PRESETS: Record<PresetKey, { village: string; features: Record<string, number> }> = {
  High: {
    village: 'Majali',
    features: {
      dist_coast_km: 0.0,
      elevation_mean: 4.7,
      avg_household_size: 3.91,
      sc_share: 0.0026,
      st_share: 0.0005,
      vulnerable_pop_share: 0.0031,
      road_connectivity_score: 3.0,
      drinking_water_score: 0.8,
      n_hc_10km: 16.0,
      n_phc_chc_10km: 4.0,
      n_gauges_20km: 15.0,
      n_shelters_10km: 1.0,
      cvi_physical: 2.27,
      cvi_social: 3.65,
      has_pucca_road: 1.0,
      has_major_district_road: 1.0,
      bus_connectivity: 1.0,
      log1p_population: 8.9446,
      log1p_pop_density_sqkm: 6.5068,
      log1p_dist_nearest_shelter_km: 0.0,
      log1p_dist_nearest_hospital_km: 1.8294,
      coastal_risk_score: 0.855,
      evacuation_sufficiency: 0.0978,
      vulnerability_exposure: 0.3102,
      infra_composite: 0.8,
      monitoring_coverage: 0.6779,
    },
  },
  Medium: {
    village: 'Maigini',
    features: {
      dist_coast_km: 8.07,
      elevation_mean: 31.6,
      avg_household_size: 3.89,
      sc_share: 0.0,
      st_share: 0.0,
      vulnerable_pop_share: 0.0,
      road_connectivity_score: 1.5,
      drinking_water_score: 0.4,
      n_hc_10km: 18.0,
      n_phc_chc_10km: 6.0,
      n_gauges_20km: 18.0,
      n_shelters_10km: 1.0,
      cvi_physical: 2.27,
      cvi_social: 3.65,
      has_pucca_road: 1.0,
      has_major_district_road: 0.0,
      bus_connectivity: 0.0,
      log1p_population: 4.2627,
      log1p_pop_density_sqkm: 1.7047,
      log1p_dist_nearest_shelter_km: 1.9824,
      log1p_dist_nearest_hospital_km: 2.4899,
      coastal_risk_score: 0.1556,
      evacuation_sufficiency: 10.0,
      vulnerability_exposure: 0.2828,
      infra_composite: 0.2333,
      monitoring_coverage: 0.5994,
    },
  },
  Low: {
    village: 'Kamargaon',
    features: {
      dist_coast_km: 19.99,
      elevation_mean: 111.9,
      avg_household_size: 3.33,
      sc_share: 0.0,
      st_share: 0.0,
      vulnerable_pop_share: 0.0,
      road_connectivity_score: 1.5,
      drinking_water_score: 0.4,
      n_hc_10km: 2.0,
      n_phc_chc_10km: 0.0,
      n_gauges_20km: 15.0,
      n_shelters_10km: 0.0,
      cvi_physical: 2.27,
      cvi_social: 3.65,
      has_pucca_road: 1.0,
      has_major_district_road: 0.0,
      bus_connectivity: 0.0,
      log1p_population: 4.9488,
      log1p_pop_density_sqkm: 2.3418,
      log1p_dist_nearest_shelter_km: 2.9678,
      log1p_dist_nearest_hospital_km: 3.1764,
      coastal_risk_score: 0.0033,
      evacuation_sufficiency: 0.0,
      vulnerability_exposure: 0.2433,
      infra_composite: 0.2333,
      monitoring_coverage: 0.4166,
    },
  },
};

const EDITABLE_FIELDS: { key: string; label: string; step: string }[] = [
  { key: 'dist_coast_km', label: 'Distance to Coast (km)', step: '0.5' },
  { key: 'elevation_mean', label: 'Mean Elevation (m)', step: '1' },
  { key: 'n_hc_10km', label: 'Health Centres (10km)', step: '1' },
  { key: 'n_phc_chc_10km', label: 'PHC/CHC Count (10km)', step: '1' },
  { key: 'n_shelters_10km', label: 'Cyclone Shelters (10km)', step: '1' },
  { key: 'n_gauges_20km', label: 'Monitoring Gauges (20km)', step: '1' },
  { key: 'road_connectivity_score', label: 'Road Connectivity Score', step: '0.1' },
  { key: 'drinking_water_score', label: 'Drinking Water Score', step: '0.1' },
  { key: 'coastal_risk_score', label: 'Coastal Risk Score', step: '0.05' },
  { key: 'evacuation_sufficiency', label: 'Evacuation Sufficiency', step: '0.1' },
  { key: 'infra_composite', label: 'Infrastructure Composite', step: '0.05' },
  { key: 'monitoring_coverage', label: 'Monitoring Coverage', step: '0.05' },
];

const QUICK_VILLAGES = ['Tallur', 'Karaya', 'Bijoor', 'Majali', 'Kamargaon'];

export const InferencePlaygroundTab: React.FC<{ onRefreshTelemetry?: () => void }> = ({
  onRefreshTelemetry,
}) => {
  const [mode, setMode] = useState<'features' | 'area'>('features');
  const [areaId, setAreaId] = useState<string>('Tallur');
  const [features, setFeatures] = useState<Record<string, number>>({ ...FEATURE_PRESETS.High.features });
  const [activePreset, setActivePreset] = useState<string>('High (Majali)');
  const [showRawJson, setShowRawJson] = useState(false);
  const [rawJsonText, setRawJsonText] = useState<string>(() =>
    JSON.stringify(FEATURE_PRESETS.High.features, null, 2)
  );
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<ModelPredictionResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const applyPreset = (key: PresetKey) => {
    const next = { ...FEATURE_PRESETS[key].features };
    setFeatures(next);
    setRawJsonText(JSON.stringify(next, null, 2));
    setActivePreset(`${key} (${FEATURE_PRESETS[key].village})`);
    setErrorMsg(null);
  };

  const handleFieldChange = (key: string, value: string) => {
    const parsed = Number(value);
    const next = { ...features, [key]: Number.isFinite(parsed) ? parsed : 0 };
    setFeatures(next);
    setRawJsonText(JSON.stringify(next, null, 2));
    setActivePreset('Custom');
  };

  const runPrediction = async (overridePayload?: { area_id?: string; features?: Record<string, any> }) => {
    setRunning(true);
    setErrorMsg(null);
    const t0 = performance.now();
    try {
      let payload = overridePayload;
      if (!payload) {
        if (mode === 'area') {
          payload = { area_id: areaId.trim() };
        } else if (showRawJson) {
          payload = { features: JSON.parse(rawJsonText) };
        } else {
          payload = { features };
        }
      }
      const res = await predictModelTier(payload);
      setLatencyMs(Math.round(performance.now() - t0));
      setResult(res);
    } catch (err: any) {
      setLatencyMs(Math.round(performance.now() - t0));
      setResult(null);
      setErrorMsg(err?.message || 'Prediction request failed');
    } finally {
      setRunning(false);
    }
  };

  const injectInvalidTest = () => {
    setMode('features');
    const badPayload: Record<string, any> = { ...features, dist_coast_km: null };
    delete badPayload.monitoring_coverage;
    setShowRawJson(true);
    setRawJsonText(JSON.stringify(badPayload, null, 2));
    setActivePreset('Invalid / Missing & Null Test');
    void runPrediction({ features: badPayload });
  };

  const tierTone = (tier: string): 'ok' | 'warn' | 'bad' =>
    tier === 'High' ? 'ok' : tier === 'Medium' ? 'warn' : 'bad';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Header Card */}
      <div className="cx-card cx-glass" style={{ padding: 16 }}>
        <div className="cx-between" style={{ flexWrap: 'wrap', gap: 12 }}>
          <div>
            <div className="cx-row" style={{ gap: 8, marginBottom: 4 }}>
              <span className="cx-label" style={{ marginBottom: 0 }}>Live Champion Inference Playground</span>
              <ProvenanceBadge kind="LIVE" text="POST /api/models/predict" />
            </div>
            <p className="cx-sub" style={{ margin: 0 }}>
              Send live village or 26-feature payloads through the registered Champion Logistic Regression surrogate (`RobustScaler` + schema guardrails). Every request updates Prometheus &amp; Grafana in real time.
            </p>
          </div>
          <div className="cx-row" style={{ gap: 8 }}>
            <button
              className={`cx-btn${mode === 'features' ? ' primary' : ''}`}
              style={{ padding: '7px 12px', fontSize: 12 }}
              onClick={() => setMode('features')}
            >
              26-Feature Simulator
            </button>
            <button
              className={`cx-btn${mode === 'area' ? ' primary' : ''}`}
              style={{ padding: '7px 12px', fontSize: 12 }}
              onClick={() => setMode('area')}
            >
              Village Lookup (area_id)
            </button>
          </div>
        </div>
      </div>

      {/* Input & Output Split */}
      <div className="cx-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: 16 }}>
        {/* Left: Input Controls */}
        <div className="cx-card cx-glass" style={{ padding: 16 }}>
          {mode === 'area' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="cx-label">Select or Enter Village / PC11 ID</div>
              <div className="cx-row" style={{ flexWrap: 'wrap', gap: 6 }}>
                {QUICK_VILLAGES.map((v) => (
                  <button
                    key={v}
                    className={`cx-btn${areaId === v ? ' primary' : ''}`}
                    style={{ padding: '5px 10px', fontSize: 12 }}
                    onClick={() => setAreaId(v)}
                  >
                    {v}
                  </button>
                ))}
              </div>
              <input
                type="text"
                value={areaId}
                onChange={(e) => setAreaId(e.target.value)}
                placeholder="e.g. Tallur, Karaya, 603256"
                style={{
                  width: '100%',
                  padding: '9px 12px',
                  borderRadius: 8,
                  border: '1px solid rgba(255,255,255,.16)',
                  background: 'rgba(10,18,32,.65)',
                  color: '#E6F1FF',
                  fontSize: 13,
                }}
              />
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8 }}>
                <div className="cx-label" style={{ marginBottom: 0 }}>
                  Presets ({activePreset})
                </div>
                <div className="cx-row" style={{ flexWrap: 'wrap', gap: 6 }}>
                  {(['High', 'Medium', 'Low'] as PresetKey[]).map((k) => (
                    <button
                      key={k}
                      className="cx-btn"
                      style={{ padding: '4px 10px', fontSize: 11.5 }}
                      onClick={() => applyPreset(k)}
                    >
                      Load {k}
                    </button>
                  ))}
                  <button
                    className="cx-btn"
                    style={{
                      padding: '4px 10px',
                      fontSize: 11.5,
                      borderColor: 'rgba(255,107,94,.45)',
                      color: '#FFACA4',
                    }}
                    onClick={injectInvalidTest}
                  >
                    Test Null / Missing Guardrail
                  </button>
                </div>
              </div>

              <div className="cx-row" style={{ justifyContent: 'space-between' }}>
                <span className="cx-sub" style={{ margin: 0, fontSize: 12 }}>
                  Adjust key indicators or toggle raw 26-feature JSON:
                </span>
                <button
                  className="cx-btn"
                  style={{ padding: '4px 10px', fontSize: 11.5 }}
                  onClick={() => setShowRawJson((v) => !v)}
                >
                  {showRawJson ? 'Form View' : 'Raw 26-Feature JSON'}
                </button>
              </div>

              {showRawJson ? (
                <textarea
                  value={rawJsonText}
                  onChange={(e) => setRawJsonText(e.target.value)}
                  rows={14}
                  className="cx-mono"
                  style={{
                    width: '100%',
                    padding: 10,
                    borderRadius: 8,
                    border: '1px solid rgba(255,255,255,.16)',
                    background: 'rgba(10,18,32,.75)',
                    color: '#DCEBFF',
                    fontSize: 11.5,
                    resize: 'vertical',
                  }}
                />
              ) : (
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fill, minmax(165px, 1fr))',
                    gap: 10,
                  }}
                >
                  {EDITABLE_FIELDS.map((f) => (
                    <label key={f.key} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span style={{ fontSize: 11, color: '#9BB4D4' }}>{f.label}</span>
                      <input
                        type="number"
                        step={f.step}
                        value={features[f.key] ?? 0}
                        onChange={(e) => handleFieldChange(f.key, e.target.value)}
                        style={{
                          padding: '6px 8px',
                          borderRadius: 6,
                          border: '1px solid rgba(255,255,255,.16)',
                          background: 'rgba(10,18,32,.65)',
                          color: '#E6F1FF',
                          fontSize: 12.5,
                        }}
                      />
                    </label>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="cx-row" style={{ marginTop: 14, gap: 10 }}>
            <button
              className="cx-btn primary"
              onClick={() => void runPrediction()}
              disabled={running}
              style={{ padding: '9px 16px', fontSize: 13 }}
            >
              <Play size={14} />
              <span>{running ? 'Running Inference...' : 'Predict Preparedness Tier'}</span>
            </button>
            {onRefreshTelemetry && (
              <button
                className="cx-btn"
                onClick={onRefreshTelemetry}
                style={{ padding: '9px 12px', fontSize: 12 }}
                title="Refresh MLOps infrastructure & Prometheus snapshot"
              >
                <RefreshCw size={14} />
                <span>Refresh MLOps Metrics</span>
              </button>
            )}
          </div>
        </div>

        {/* Right: Prediction Output */}
        <div className="cx-card cx-glass" style={{ padding: 16 }}>
          <div className="cx-between" style={{ marginBottom: 12 }}>
            <div className="cx-label" style={{ marginBottom: 0 }}>Champion Model Output</div>
            {latencyMs !== null && <span className="cx-mono" style={{ fontSize: 11.5, color: '#9BB4D4' }}>{latencyMs} ms</span>}
          </div>

          {errorMsg && (
            <div
              style={{
                padding: 12,
                borderRadius: 8,
                background: 'rgba(255,107,94,.14)',
                border: '1px solid rgba(255,107,94,.45)',
                color: '#FFACA4',
                marginBottom: 12,
              }}
            >
              <div className="cx-row" style={{ gap: 8, marginBottom: 4 }}>
                <AlertCircle size={16} />
                <strong>Input Rejected by Production Guardrails</strong>
              </div>
              <div style={{ fontSize: 12.5 }}>{errorMsg}</div>
            </div>
          )}

          {result ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="cx-between" style={{ flexWrap: 'wrap', gap: 8 }}>
                <div>
                  <div style={{ fontSize: 12, color: '#9BB4D4' }}>
                    {result.model_name} ({result.model_version})
                  </div>
                  {result.village_name && (
                    <div style={{ fontSize: 14, fontWeight: 600 }}>
                      {result.village_name} — {result.district_name}
                    </div>
                  )}
                </div>
                <StatusPill tone={tierTone(result.predicted_tier)} label={`Predicted: ${result.predicted_tier}`} />
              </div>

              <div className="cx-row" style={{ gap: 16, flexWrap: 'wrap', fontSize: 12.5 }}>
                <span>
                  Confidence: <strong>{(result.confidence_score * 100).toFixed(1)}%</strong>
                </span>
                <span>
                  Boundary Case:{' '}
                  <strong>{result.is_boundary_case ? 'Yes' : 'No'}</strong>
                </span>
                {result.deterministic_ahp_tier && (
                  <span>
                    AHP Tier: <strong>{result.deterministic_ahp_tier}</strong> (
                    {result.ahp_agreement ? (
                      <span style={{ color: '#9BE7D8' }}>Agrees</span>
                    ) : (
                      <span style={{ color: '#FFD294' }}>Disagrees</span>
                    )}
                    )
                  </span>
                )}
              </div>

              {result.boundary_reason && (
                <div style={{ fontSize: 12, color: '#FFD294' }}>
                  Boundary Note: {result.boundary_reason}
                </div>
              )}

              {/* Class Probability Bars */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {(['High', 'Medium', 'Low'] as const).map((tier) => {
                  const p = result.probabilities?.[tier] ?? 0;
                  const barColor = tier === 'High' ? '#5FD39A' : tier === 'Medium' ? '#F5A94A' : '#FF6B5E';
                  return (
                    <div key={tier}>
                      <div className="cx-between" style={{ fontSize: 12, marginBottom: 3 }}>
                        <span>{tier}</span>
                        <span className="cx-mono">{(p * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{ height: 8, borderRadius: 999, background: 'rgba(255,255,255,.08)', overflow: 'hidden' }}>
                        <div style={{ width: `${Math.min(100, Math.max(0, p * 100))}%`, height: '100%', background: barColor }} />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 8,
                  background: 'rgba(110,195,245,.10)',
                  border: '1px solid rgba(110,195,245,.3)',
                  fontSize: 11.5,
                  color: '#CFE4FF',
                }}
              >
                <div className="cx-row" style={{ gap: 6, marginBottom: 3 }}>
                  <ShieldAlert size={14} />
                  <strong>Governance &amp; Operational Precedence</strong>
                </div>
                {result.operational_precedence_note}
              </div>

              <div className="cx-row" style={{ gap: 6, fontSize: 12, color: '#9BE7D8' }}>
                <CheckCircle2 size={14} />
                <span>Recorded in Prometheus (`/metrics`) and Grafana (`:3000`).</span>
              </div>
            </div>
          ) : !errorMsg ? (
            <div style={{ fontSize: 13, color: '#9BB4D4', padding: '24px 0' }}>
              Choose a preset or village on the left and click <strong>Predict Preparedness Tier</strong> to run live Champion model inference.
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};
