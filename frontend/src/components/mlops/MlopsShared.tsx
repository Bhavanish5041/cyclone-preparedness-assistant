import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { ProvenanceKind } from '../../types/mlops';

const PROVENANCE_STYLES: Record<ProvenanceKind, { bg: string; border: string; color: string; label: string }> = {
  LIVE: { bg: 'rgba(95,211,154,.18)', border: 'rgba(95,211,154,.45)', color: '#9BE7D8', label: 'LIVE' },
  REGISTRY: { bg: 'rgba(110,195,245,.18)', border: 'rgba(110,195,245,.45)', color: '#9FD9FA', label: 'REGISTRY' },
  EXPERIMENT: { bg: 'rgba(183,148,246,.18)', border: 'rgba(183,148,246,.45)', color: '#D4BFFF', label: 'EXPERIMENT' },
  SYNTHETIC: { bg: 'rgba(245,169,74,.2)', border: 'rgba(245,169,74,.5)', color: '#FFD294', label: 'SYNTHETIC' },
  'W&B': { bg: 'rgba(255,210,77,.18)', border: 'rgba(255,210,77,.48)', color: '#FFE08A', label: 'W&B' },
  UNAVAILABLE: { bg: 'rgba(255,107,94,.18)', border: 'rgba(255,107,94,.45)', color: '#FFACA4', label: 'UNAVAILABLE' },
};

export const ProvenanceBadge: React.FC<{ kind: ProvenanceKind; text?: string }> = ({ kind, text }) => {
  const s = PROVENANCE_STYLES[kind] || PROVENANCE_STYLES.UNAVAILABLE;
  return (
    <span
      className="cx-mono"
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        padding: '2px 8px',
        borderRadius: 999,
        fontSize: 10,
        fontWeight: 700,
        letterSpacing: '.08em',
        background: s.bg,
        border: `1px solid ${s.border}`,
        color: s.color,
        whiteSpace: 'nowrap',
      }}
    >
      {text || s.label}
    </span>
  );
};

export const StatusPill: React.FC<{
  tone: 'ok' | 'warn' | 'bad' | 'neutral';
  label: string;
}> = ({ tone, label }) => {
  const map = {
    ok: { bg: 'rgba(95,211,154,.18)', border: 'rgba(95,211,154,.45)', color: '#9BE7D8' },
    warn: { bg: 'rgba(245,169,74,.2)', border: 'rgba(245,169,74,.5)', color: '#FFD294' },
    bad: { bg: 'rgba(255,107,94,.2)', border: 'rgba(255,107,94,.5)', color: '#FFACA4' },
    neutral: { bg: 'rgba(255,255,255,.1)', border: 'rgba(255,255,255,.22)', color: 'rgba(255,255,255,.85)' },
  }[tone];
  return (
    <span
      className="cx-chip"
      style={{ background: map.bg, border: `1px solid ${map.border}`, color: map.color, fontSize: 11 }}
    >
      {label}
    </span>
  );
};

export const UnavailableCard: React.FC<{ title: string; reason?: string | null }> = ({ title, reason }) => (
  <div
    className="cx-card cx-glass"
    style={{ borderColor: 'rgba(255,107,94,.38)', background: 'rgba(255,107,94,.08)' }}
  >
    <div className="cx-between" style={{ marginBottom: 6 }}>
      <span className="cx-row" style={{ gap: 8, fontWeight: 700, fontSize: 14 }}>
        <AlertTriangle size={16} color="#FFACA4" />
        {title}
      </span>
      <ProvenanceBadge kind="UNAVAILABLE" />
    </div>
    <p style={{ margin: 0, fontSize: 12.5, color: 'rgba(255,255,255,.76)', lineHeight: 1.5 }}>
      {reason || 'Data artifact or telemetry source is currently unavailable.'}
    </p>
  </div>
);

export const ConfusionMatrixGrid: React.FC<{
  labels: string[];
  matrix: number[][];
  title?: string;
}> = ({ labels, matrix, title }) => {
  const maxVal = Math.max(1, ...matrix.flat());
  return (
    <div>
      {title && <div className="cx-label" style={{ marginBottom: 8 }}>{title}</div>}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: `68px repeat(${labels.length}, 1fr)`,
          gap: 6,
          fontSize: 12,
        }}
      >
        <span />
        {labels.map((c) => (
          <span key={c} style={{ textAlign: 'center', color: 'rgba(255,255,255,.72)', fontWeight: 600 }}>
            Pred {c}
          </span>
        ))}
        {matrix.map((row, i) => (
          <React.Fragment key={labels[i] || i}>
            <span style={{ alignSelf: 'center', color: 'rgba(255,255,255,.72)', fontWeight: 600 }}>
              True {labels[i]}
            </span>
            {row.map((val, j) => (
              <div
                key={j}
                className="cx-mono"
                style={{
                  height: 38,
                  borderRadius: 10,
                  display: 'grid',
                  placeItems: 'center',
                  fontWeight: 700,
                  background:
                    i === j
                      ? `rgba(155,231,216,${0.14 + (val / maxVal) * 0.55})`
                      : val > 0
                        ? `rgba(255,107,94,${0.1 + (val / maxVal) * 0.55})`
                        : 'rgba(255,255,255,.04)',
                  border: '1px solid rgba(255,255,255,.1)',
                }}
              >
                {val}
              </div>
            ))}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
};

export const mlopsChartTip = {
  contentStyle: {
    background: 'rgba(18,34,36,.92)',
    border: '1px solid rgba(255,255,255,.22)',
    borderRadius: 12,
    color: '#fff',
    fontSize: 12,
    backdropFilter: 'blur(12px)',
  },
  itemStyle: { color: '#fff' },
  labelStyle: { color: '#9BE7D8', fontWeight: 700 },
};

export const fmtNum = (n: number | null | undefined, digits = 4) =>
  n === null || n === undefined || Number.isNaN(Number(n)) ? '—' : Number(n).toFixed(digits);

export const fmtPct = (n: number | null | undefined, digits = 1) =>
  n === null || n === undefined || Number.isNaN(Number(n)) ? '—' : `${(Number(n) * 100).toFixed(digits)}%`;

export const fmtSigned = (n: number | null | undefined, digits = 4) => {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return '—';
  const v = Number(n);
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;
};

export const fmtUtc = (iso?: string | null) => {
  if (!iso) return 'Unavailable';
  try {
    return new Date(iso).toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
  } catch {
    return iso;
  }
};
