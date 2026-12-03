import {
  MlopsExperimentsData,
  MlopsInfrastructureData,
  MlopsOverviewData,
  MlopsRegistryData,
  SlmEvaluationCompareData,
  SlmEvaluationEnvelope,
  SlmEvaluationHistoryData,
  SlmEvaluationJobStatus,
  SlmHealthData,
  SlmMetricsData,
  SlmOverviewData,
  SyntheticDriftExperimentListResponse,
  SyntheticDriftExperimentReport,
  SyntheticDriftExperimentRequest,
} from '../types/mlops';

const API_BASE: string = ((import.meta as any).env?.VITE_API_BASE as string) || '/api';

export class MlopsApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'MlopsApiError';
    this.status = status;
    this.detail = detail;
  }
}

function sanitizeErrorText(text: string, secretToRedact?: string): string {
  let clean = text.trim();
  if (!clean) return '';
  if (secretToRedact) {
    const tok = secretToRedact.trim();
    if (tok) {
      clean = clean.split(tok).join('[REDACTED]');
    }
  }
  clean = clean.replace(/\bBearer\s+[A-Za-z0-9._~+/=-]+/gi, 'Bearer [REDACTED]');
  const lines = clean
    .split(/\r?\n/)
    .filter((line) => !/^\s*(Traceback|File\s+"|at\s+)/i.test(line));
  clean = lines.join(' ').trim();
  clean = clean.replace(
    /(?:\/(?:home|Users|app|var|tmp|etc|opt|srv)\/[^\s'")]+|[A-Za-z]:\\[^\s'")]+)/g,
    '[PATH_REDACTED]'
  );
  return clean;
}

function formatValidationEntry(entry: unknown): string {
  if (typeof entry === 'string') return entry.trim();
  if (!entry || typeof entry !== 'object') return '';
  const rec = entry as Record<string, unknown>;
  const msg =
    typeof rec.msg === 'string'
      ? rec.msg.trim()
      : typeof rec.message === 'string'
        ? rec.message.trim()
        : '';
  if (!msg) return '';
  if (Array.isArray(rec.loc)) {
    const locParts = rec.loc
      .map((part) => String(part))
      .filter((part, idx) => !(idx === 0 && ['body', 'query', 'path', 'header'].includes(part)));
    if (locParts.length > 0) {
      return `${locParts.join('.')}: ${msg}`;
    }
  }
  return msg;
}

export function extractMlopsErrorDetail(
  errBody: unknown,
  status: number,
  secretToRedact?: string
): string {
  const fallback = `HTTP ${status}`;
  if (!errBody || typeof errBody !== 'object') return fallback;
  const record = errBody as Record<string, unknown>;
  const raw = record.detail !== undefined ? record.detail : record.message;

  let extracted = '';
  if (typeof raw === 'string') {
    extracted = raw;
  } else if (Array.isArray(raw)) {
    const parts = raw.map(formatValidationEntry).filter(Boolean);
    extracted = parts.length > 0 ? parts.join('; ') : `HTTP ${status}: Validation error`;
  } else if (raw && typeof raw === 'object') {
    const nested = raw as Record<string, unknown>;
    if (typeof nested.msg === 'string') extracted = nested.msg;
    else if (typeof nested.message === 'string') extracted = nested.message;
    else if (typeof nested.detail === 'string') extracted = nested.detail;
  }

  const sanitized = sanitizeErrorText(extracted, secretToRedact);
  return sanitized || fallback;
}

async function fetchJsonStrict<T>(
  path: string,
  init?: RequestInit,
  secretToRedact?: string
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { Accept: 'application/json', ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = extractMlopsErrorDetail(errBody, res.status, secretToRedact);
    } catch {
      /* ignore non-json errors */
    }
    throw new MlopsApiError(res.status, detail);
  }
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('json')) {
    throw new MlopsApiError(res.status, 'Backend returned non-JSON response');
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

export const fetchSyntheticDriftExperiments = (limit = 20) =>
  fetchJsonStrict<SyntheticDriftExperimentListResponse>(
    `/mlops/drift/experiments?limit=${encodeURIComponent(String(limit))}`
  );

export const fetchSyntheticDriftExperimentDetail = (experimentId: string) =>
  fetchJsonStrict<SyntheticDriftExperimentReport>(
    `/mlops/drift/experiments/${encodeURIComponent(experimentId)}`
  );

export const runSyntheticDriftExperiment = (
  payload: SyntheticDriftExperimentRequest,
  adminToken: string
) => {
  const cleanedToken = adminToken.trim();
  if (!cleanedToken) {
    return Promise.reject(
      new MlopsApiError(401, 'Admin or operator token is required to trigger synthetic drift experiments.')
    );
  }
  return fetchJsonStrict<SyntheticDriftExperimentReport>(
    '/mlops/drift/experiments',
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Admin-Token': cleanedToken,
      },
      body: JSON.stringify(payload),
    },
    cleanedToken
  );
};
