/** Formatting helpers for numbers, percentages, and labels */

export function formatNumber(num: number | undefined | null): string {
  if (num === undefined || num === null) return 'N/A';
  return new Intl.NumberFormat('en-IN').format(num);
}

export function formatDecimal(num: number | undefined | null, digits: number = 2): string {
  if (num === undefined || num === null) return 'N/A';
  return num.toFixed(digits);
}

export function formatPercent(num: number | undefined | null, digits: number = 1): string {
  if (num === undefined || num === null) return 'N/A';
  return `${num.toFixed(digits)}%`;
}

export function formatBandName(band: string | undefined | null): string {
  if (!band) return 'Unassigned';
  return band.replace('BAND_', 'Band ').replace('_', ': ');
}

export function formatUnitType(unitType: string | undefined | null): string {
  const normalized = (unitType || '').trim().toUpperCase();
  if (normalized === 'VILLAGE') return 'Village';
  if (normalized === 'TOWN') return 'Town';
  if (!normalized || normalized === 'UNKNOWN' || normalized === 'NAN' || normalized === 'NONE' || normalized === 'N/A') {
    return 'Classification Unavailable';
  }
  return normalized;
}

export function isClusterAssigned(
  archetypeId: number | undefined | null,
  assignmentStatus?: string | null,
): boolean {
  if (assignmentStatus) {
    return assignmentStatus.trim().toUpperCase() === 'ASSIGNED';
  }
  return archetypeId !== null && archetypeId !== undefined && archetypeId >= 0;
}

export function computeCoveragePct(assigned: number, total: number): number {
  if (!total || total <= 0) return 0;
  return (assigned / total) * 100;
}
