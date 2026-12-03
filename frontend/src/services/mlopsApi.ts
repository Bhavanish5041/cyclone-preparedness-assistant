import {
  MlopsExperimentsData,
  MlopsInfrastructureData,
  MlopsOverviewData,
  MlopsRegistryData,
  ModelPredictionRequest,
  ModelPredictionResponse,
  SlmEvaluationCompareData,
  SlmEvaluationEnvelope,
  SlmEvaluationHistoryData,
  SlmEvaluationJobStatus,
  SlmHealthData,
  SlmMetricsData,
  SlmOverviewData,
} from '../types/mlops';

const API_BASE: string = ((import.meta as any).env?.VITE_API_BASE as string) || '/api';

async function fetchJsonStrict<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { Accept: 'application/json', ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || errBody.message || detail;
    } catch {
      /* ignore non-json errors */
    }
    throw new Error(detail);
  }
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('json')) {
    throw new Error('Backend returned non-JSON response');
  }
  return (await res.json()) as T;
}

export const fetchMlopsOverview = () => fetchJsonStrict<MlopsOverviewData>('/mlops/overview');
export const fetchMlopsExperiments = () => fetchJsonStrict<MlopsExperimentsData>('/mlops/experiments');
export const fetchMlopsRegistry = () => fetchJsonStrict<MlopsRegistryData>('/mlops/registry');
export const fetchMlopsInfrastructure = () =>
  fetchJsonStrict<MlopsInfrastructureData>('/mlops/infrastructure');

export const fetchSlmOverview = (refresh = false) =>
  fetchJsonStrict<SlmOverviewData>(`/mlops/slm/overview${refresh ? '?refresh=true' : ''}`);

export const fetchSlmHealth = (refresh = false) =>
  fetchJsonStrict<SlmHealthData>(`/mlops/slm/health${refresh ? '?refresh=true' : ''}`);

export const fetchSlmMetrics = () => fetchJsonStrict<SlmMetricsData>('/mlops/slm/metrics');

export const fetchSlmLatestEvaluation = () =>
  fetchJsonStrict<SlmEvaluationEnvelope>('/mlops/slm/evaluations/latest');

export const fetchSlmEvaluationHistory = () =>
  fetchJsonStrict<SlmEvaluationHistoryData>('/mlops/slm/evaluations');

export const fetchSlmEvaluationDetail = (runId: string) =>
  fetchJsonStrict<Record<string, any>>(`/mlops/slm/evaluations/${encodeURIComponent(runId)}`);

export const compareSlmEvaluations = (runA: string, runB: string) =>
  fetchJsonStrict<SlmEvaluationCompareData>(
    `/mlops/slm/evaluations/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`
  );

export const startSlmEvaluation = (preset: 'quick_15' | 'standard_30' | 'full_60', wandbMode: 'offline' | 'online' | 'disabled') =>
  fetchJsonStrict<SlmEvaluationJobStatus>('/mlops/slm/evaluations/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ preset, wandb_mode: wandbMode }),
  });

export const fetchSlmJobStatus = (jobId?: string | null) =>
  fetchJsonStrict<SlmEvaluationJobStatus>(
    jobId ? `/mlops/slm/evaluations/status/${encodeURIComponent(jobId)}` : '/mlops/slm/evaluations/status'
  );

export const predictModelTier = (payload: ModelPredictionRequest) =>
  fetchJsonStrict<ModelPredictionResponse>('/models/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
