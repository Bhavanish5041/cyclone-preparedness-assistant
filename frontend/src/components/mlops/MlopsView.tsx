import React, { useCallback, useEffect, useState } from 'react';
import { Loader2, RefreshCw } from 'lucide-react';
import {
  fetchMlopsExperiments,
  fetchMlopsInfrastructure,
  fetchMlopsOverview,
  fetchMlopsRegistry,
} from '../../services/mlopsApi';
import {
  MlopsExperimentsData,
  MlopsInfrastructureData,
  MlopsOverviewData,
  MlopsRegistryData,
} from '../../types/mlops';
import { DataQualityAndDriftTab } from './DataQualityAndDriftTab';
import { MlopsOverviewTab } from './MlopsOverviewTab';
import { UnavailableCard } from './MlopsShared';
import { PerformanceAndExperimentsTab } from './PerformanceAndExperimentsTab';
import { RegistryInfraGovernanceTab } from './RegistryInfraGovernanceTab';
import { RetrainingAndChallengerTab } from './RetrainingAndChallengerTab';
import { SlmMonitoringTab } from './SlmMonitoringTab';
import { SyntheticDriftExperimentsTab } from './SyntheticDriftExperimentsTab';
import { SLM_DEMO_ENABLED } from '../../utils/constants';

type MlopsTabKey =
  | 'overview'
  | 'dq_drift'
  | 'synthetic_drift'
  | 'perf_exp'
  | 'retrain_challenger'
  | 'registry_infra'
  | 'slm_mlops';

const TABS: { key: MlopsTabKey; label: string }[] = [
  { key: 'overview', label: 'Overview' },
  { key: 'dq_drift', label: 'Data Quality & Drift' },
  { key: 'synthetic_drift', label: 'Synthetic Drift Experiments' },
  { key: 'perf_exp', label: 'Performance & History' },
  { key: 'retrain_challenger', label: 'Retraining & Challenger' },
  { key: 'registry_infra', label: 'Registry, Infra & Governance' },
  ...(SLM_DEMO_ENABLED ? [{ key: 'slm_mlops' as const, label: 'SLM (Qwen 2.5 0.5B)' }] : []),
];

export const MlopsView: React.FC = () => {
  const [tab, setTab] = useState<MlopsTabKey>('overview');
  const [loading, setLoading] = useState(true);
  const [overview, setOverview] = useState<MlopsOverviewData | null>(null);
  const [experiments, setExperiments] = useState<MlopsExperimentsData | null>(null);
  const [registry, setRegistry] = useState<MlopsRegistryData | null>(null);
  const [infra, setInfra] = useState<MlopsInfrastructureData | null>(null);
  const [errors, setErrors] = useState<{ overview?: string; experiments?: string; registry?: string; infra?: string }>({});

  const loadAll = useCallback(async () => {
    setLoading(true);
    const [ovRes, expRes, regRes, infRes] = await Promise.allSettled([
      fetchMlopsOverview(),
      fetchMlopsExperiments(),
      fetchMlopsRegistry(),
      fetchMlopsInfrastructure(),
    ]);

    const nextErrs: typeof errors = {};
    if (ovRes.status === 'fulfilled') setOverview(ovRes.value);
    else {
      setOverview(null);
      nextErrs.overview = ovRes.reason?.message || 'Failed to load MLOps overview';
    }

    if (expRes.status === 'fulfilled') setExperiments(expRes.value);
    else {
      setExperiments(null);
      nextErrs.experiments = expRes.reason?.message || 'Failed to load experiment reports';
    }

    if (regRes.status === 'fulfilled') setRegistry(regRes.value);
    else {
      setRegistry(null);
      nextErrs.registry = regRes.reason?.message || 'Failed to load model registry';
    }

    if (infRes.status === 'fulfilled') setInfra(infRes.value);
    else {
      setInfra(null);
      nextErrs.infra = infRes.reason?.message || 'Failed to load infrastructure metrics';
    }

    setErrors(nextErrs);
    setLoading(false);
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  return (
    <div className="cx-scroll">
      <div className="cx-between" style={{ marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div className="cx-label">MLOps Observatory</div>
          <h2 className="cx-h2">MLOps Monitoring & Governance</h2>
          <p className="cx-sub">
            Live telemetry, read-only model registry, synthetic drift simulation, degradation evaluations, and Champion vs Challenger governance.
          </p>
        </div>
        <button className="cx-btn" onClick={loadAll} disabled={loading} aria-label="Refresh MLOps telemetry">
          <RefreshCw size={15} className={loading ? 'cx-spin' : ''} />
          <span>Refresh</span>
        </button>
      </div>

      {/* Sub-section Navigation */}
      <div className="cx-row" style={{ flexWrap: 'wrap', gap: 8, marginBottom: 16 }} role="tablist" aria-label="MLOps sections">
        {TABS.map((t) => (
          <button
            key={t.key}
            role="tab"
            aria-selected={tab === t.key}
            className={`cx-btn${tab === t.key ? ' primary' : ''}`}
            style={{ padding: '8px 14px', fontSize: 12.5 }}
            onClick={() => setTab(t.key)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {loading && !overview && !experiments ? (
        <div className="cx-card cx-glass cx-err">
          <Loader2 size={24} className="cx-spin" />
          <span>Loading MLOps telemetry, registry verification, and Phase 3 experiment artifacts…</span>
        </div>
      ) : (
        <>
          {tab === 'overview' &&
            (overview ? (
              <MlopsOverviewTab overview={overview} onJumpTab={setTab} />
            ) : (
              <UnavailableCard title="MLOps Overview Unavailable" reason={errors.overview} />
            ))}

          {tab === 'dq_drift' &&
            (experiments ? (
              <DataQualityAndDriftTab experiments={experiments} onOpenSyntheticLab={() => setTab('synthetic_drift')} />
            ) : (
              <UnavailableCard title="Experiment Reports Unavailable" reason={errors.experiments} />
            ))}

          {tab === 'synthetic_drift' && <SyntheticDriftExperimentsTab />}

          {tab === 'perf_exp' &&
            (experiments ? (
              <PerformanceAndExperimentsTab experiments={experiments} />
            ) : (
              <UnavailableCard title="Performance Reports Unavailable" reason={errors.experiments} />
            ))}

          {tab === 'retrain_challenger' &&
            (experiments ? (
              <RetrainingAndChallengerTab experiments={experiments} />
            ) : (
              <UnavailableCard title="Retraining & Challenger Reports Unavailable" reason={errors.experiments} />
            ))}

          {tab === 'registry_infra' && (
            <RegistryInfraGovernanceTab
              registry={registry}
              registryError={errors.registry || null}
              infra={infra}
              infraError={errors.infra || null}
            />
          )}

          {SLM_DEMO_ENABLED && tab === 'slm_mlops' && <SlmMonitoringTab />}
        </>
      )}
    </div>
  );
};
