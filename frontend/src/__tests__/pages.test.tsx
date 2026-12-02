import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { BrowserRouter, MemoryRouter, Route, Routes } from 'react-router-dom';
import { DashboardPage } from '../pages/DashboardPage';

vi.mock('react-leaflet', () => ({
  MapContainer: ({ children }: any) => <div data-testid="mock-map">{children}</div>,
  TileLayer: () => null,
  CircleMarker: ({ children, eventHandlers }: any) => (
    <div data-testid="mock-marker" onClick={() => eventHandlers?.click?.()}>
      {children}
    </div>
  ),
  Popup: ({ children }: any) => <div data-testid="mock-popup">{children}</div>,
  useMap: () => ({ setView: vi.fn() }),
}));
import { DistrictsPage } from '../pages/DistrictsPage';
import { AssistantPage } from '../pages/AssistantPage';
import { CommunitiesPage } from '../pages/CommunitiesPage';
import { AnalyticsPage } from '../pages/AnalyticsPage';
import { CommunityDetailPage } from '../pages/CommunityDetailPage';
import { MapPage } from '../pages/MapPage';
import * as api from '../services/api';

const createTestQueryClient = () =>
  new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
      },
    },
  });

describe('Page Integration Tests', () => {
  it('renders DashboardPage with mocked authoritative data', async () => {
    vi.spyOn(api, 'fetchDashboardOverview').mockResolvedValueOnce({
      total_units: 1879,
      districts_count: 3,
      assigned_clusters_count: 622,
      unassigned_clusters_count: 1257,
      priority_band_counts: {
        BAND_1_CRITICAL: 155,
        BAND_2_SPECIALIZED: 829,
        BAND_3_MODERATE: 299,
        BAND_4_ADEQUATE: 596,
      },
      preparedness_tier_counts: {
        High: 596,
        Medium: 1128,
        Low: 155,
      },
      cluster_counts: {},
      districts: [
        {
          district_name: 'Dakshina Kannada',
          total_units: 369,
          mean_preparedness_score: 61.06,
          band_counts: { BAND_1_CRITICAL: 2, BAND_2_SPECIALIZED: 123, BAND_3_MODERATE: 45, BAND_4_ADEQUATE: 199 },
          tier_counts: { High: 199, Medium: 168, Low: 2 },
          mean_dist_nearest_shelter_km: 34.9,
          mean_dist_nearest_hospital_km: 37.8,
          mean_dist_coast_km: 18.2,
          critical_units_count: 2,
        },
      ],
      infrastructure_highlights: {
        total_population: 3200000,
        total_households: 750000,
        mean_dist_coast_km: 15.4,
        mean_dist_nearest_shelter_km: 25.1,
        mean_dist_nearest_hospital_km: 38.2,
        mean_dist_nearest_phc_km: 8.5,
        pucca_road_pct: 88.5,
        coastal_units_under_5km: 249,
      },
      data_disclaimer: 'Scientific Governance Baseline Notice',
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <DashboardPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText('Regional Preparedness Overview')).toBeInTheDocument();
    expect(screen.getByText('1,879')).toBeInTheDocument();
    expect(screen.getAllByText('155').length).toBeGreaterThanOrEqual(1);
  });

  it('renders DistrictsPage with comparative district profiles', async () => {
    vi.spyOn(api, 'fetchDistricts').mockResolvedValueOnce({
      total_districts: 3,
      districts: [
        {
          district_name: 'Dakshina Kannada',
          total_units: 369,
          mean_preparedness_score: 61.06,
          min_preparedness_score: 25.0,
          max_preparedness_score: 88.5,
          band_counts: { BAND_1_CRITICAL: 2, BAND_2_SPECIALIZED: 123, BAND_3_MODERATE: 45, BAND_4_ADEQUATE: 199 },
          tier_counts: { High: 199, Medium: 168, Low: 2 },
          cluster_counts: {},
          mean_dist_coast_km: 18.2,
          mean_dist_nearest_shelter_km: 34.9,
          mean_dist_nearest_hospital_km: 37.8,
          mean_dist_nearest_phc_km: 8.5,
          pct_pucca_road: 88.5,
          pct_drinking_water_secure: 72.0,
          total_population: 2089649,
          total_households: 442125,
          mean_vulnerable_pop_share: 0.12,
          subdistricts: [],
        },
      ],
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <DistrictsPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText('Comparative District Intelligence')).toBeInTheDocument();
    expect(screen.getByText('Dakshina Kannada')).toBeInTheDocument();
  });

  it('renders AssistantPage and suggested inquiry prompts', () => {
    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <AssistantPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(screen.getAllByText('Preparedness Intelligence Assistant').length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText('Explain why Tallur has its current priority classification.')
    ).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Ask an operational/)).toBeInTheDocument();
  });

  it('renders CommunitiesPage with authoritative community records and filters', async () => {
    vi.spyOn(api, 'fetchCommunities').mockResolvedValueOnce({
      total: 1879,
      page: 1,
      limit: 20,
      total_pages: 94,
      items: [
        {
          area_id: '608678',
          pc11_id: '608678',
          shrid2: '11-29-569-00000-608678',
          village_name: 'Tallur',
          district_name: 'Udupi',
          subdistrict_name: 'Kundapura',
          unit_type: 'VILLAGE',
          lat: 13.6358,
          lon: 74.7089,
          preparedness_score: 65.4,
          preparedness_tier: 'High',
          priority_band: 'BAND_4_ADEQUATE',
          priority_rank: 1800,
          band_rank: 500,
          vulnerability_archetype_id: 3,
          vulnerability_archetype_label: 'Low Vulnerability / High Preparedness',
          population: 3450,
          dist_coast_km: 4.2,
          dist_nearest_shelter_km: 1.8,
          dist_nearest_hospital_km: 5.1,
        },
      ],
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <CommunitiesPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText('Tallur')).toBeInTheDocument();
    expect(screen.getByText('Community Explorer')).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Search by community name/)).toBeInTheDocument();
    expect(screen.getByText('1,879')).toBeInTheDocument();
  });

  it('renders CommunitiesPage empty state when no matching communities', async () => {
    vi.spyOn(api, 'fetchCommunities').mockResolvedValueOnce({
      total: 0,
      page: 1,
      limit: 20,
      total_pages: 1,
      items: [],
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <CommunitiesPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText('No communities match your criteria')).toBeInTheDocument();
    expect(
      screen.getByText(/Try modifying search query, district filter/)
    ).toBeInTheDocument();
  });

  it('renders CommunitiesPage error state when API fails with Failed to fetch', async () => {
    vi.spyOn(api, 'fetchCommunities').mockRejectedValueOnce(new Error('Failed to fetch'));

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <CommunitiesPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText('Error loading community table')).toBeInTheDocument();
    expect(screen.getByText('Failed to fetch')).toBeInTheDocument();
  });

  it('renders AnalyticsPage with unassigned fallback counts and coverage percentage', async () => {
    vi.spyOn(api, 'fetchModelPerformance').mockResolvedValueOnce({
      model_name: 'village-preparedness-classifier',
      model_type: 'RobustScaler + LogisticRegression',
      framework: 'scikit-learn',
      features_count: 26,
      features: ['dist_coast_km'],
      split_info: { test_size: 282 },
      train_metrics: { accuracy: 0.95, macro_f1: 0.93, weighted_f1: 0.95 },
      val_metrics: { accuracy: 0.94, macro_f1: 0.91, weighted_f1: 0.94 },
      test_metrics: { accuracy: 0.9433, macro_f1: 0.906, weighted_f1: 0.94 },
      test_confusion_matrix: { classes: ['High', 'Low', 'Medium'], matrix: [[80, 0, 5], [0, 20, 3], [4, 2, 168]] },
      test_classification_report: {},
      concordance_rate_overall: 95.37,
      disclaimer: 'Surrogate disclaimer',
    });
    vi.spyOn(api, 'fetchClustersAnalytics').mockResolvedValueOnce({
      total_units: 1879,
      assigned_count: 622,
      unassigned_count: 1257,
      coverage_percentage: 33.1,
      clusters: [
        {
          cluster_id: 0,
          label: 'Urban Corridor',
          count: 130,
          district_distribution: { 'Dakshina Kannada': 99, Udupi: 31, 'Uttara Kannada': 0 },
          primary_intervention_need: 'Drainage checks',
          detailed_description: 'Urban units',
          dimension_means: { healthcare_deficit: 0.2, demographic_vulnerability: 0.2, infrastructure_deficit: 0.2, coastal_exposure: 0.2 },
        },
      ],
      disclaimer: 'Archetype disclaimer',
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <AnalyticsPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText(/33\.1% coverage/)).toBeInTheDocument();
    expect(screen.getByText('1,257')).toBeInTheDocument();
    expect(screen.getByText('622')).toBeInTheDocument();
    expect(screen.getByText('33.1%')).toBeInTheDocument();
  });

  it('renders CommunityDetailPage with explicit unassigned fallback and unavailable unit_type', async () => {
    vi.spyOn(api, 'fetchCommunityDetail').mockResolvedValueOnce({
      area_id: '11-29-563-05482-603477',
      pc11_id: '603477',
      shrid2: '11-29-563-05482-603477',
      village_name: 'Bappalgundi',
      district_name: 'Uttara Kannada',
      subdistrict_name: 'Yellapur',
      unit_type: 'UNKNOWN',
      lat: 14.95,
      lon: 74.65,
      preparedness_score: 20.14,
      preparedness_tier: 'Low',
      score_medical: 12.0,
      score_shelters: 10.0,
      score_infrastructure: 25.0,
      score_early_warning: 30.0,
      score_socioeconomic: 22.0,
      priority_band: 'BAND_1_CRITICAL',
      priority_rank: 1,
      band_rank: 1,
      triggers_activated: ['ADV_UK_BASELINE_LOW'],
      primary_deficit_rationale: 'Low preparedness baseline.',
      actionable_advisories: ['Priority review required.'],
      predicted_preparedness_tier: 'Low',
      prob_high: 0.01,
      prob_medium: 0.09,
      prob_low: 0.9,
      probability_margin: 0.81,
      is_boundary_case: false,
      ahp_agreement: 'FULL_AGREEMENT',
      ml_disclaimer: 'Surrogate disclaimer',
      vulnerability_archetype_id: undefined,
      vulnerability_archetype_label: undefined,
      cluster_assignment_status: 'UNASSIGNED_OUT_OF_STUDY_AREA',
      archetype_intervention_need: undefined,
      population: 120,
      households: 28,
      pop_density_sqkm: 35.0,
      vulnerable_pop_share: 0.1,
      sc_share: 0.05,
      st_share: 0.05,
      dist_coast_km: 48.0,
      elevation_mean: 410.0,
      dist_nearest_shelter_km: 45.0,
      n_shelters_10km: 0,
      dist_nearest_hospital_km: 68.0,
      dist_nearest_phc_km: 14.0,
      has_phc_or_chc: false,
      road_connectivity_score: 0.4,
      drinking_water_score: 0.3,
      has_pucca_road: false,
      bus_connectivity: false,
      tauktae_affected: false,
      provenance_and_limitations: {
        census_vintage: 2011,
        healthcare_source: 'MoHFW',
        coastline_source: 'NE 10m',
        shelter_source: 'NDMA',
        operational_limitations: 'Baseline limits.',
      },
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <MemoryRouter initialEntries={['/communities/603477']}>
          <Routes>
            <Route path="/communities/:id" element={<CommunityDetailPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText(/Classification Unavailable/)).toBeInTheDocument();
    expect(screen.getByText('Unassigned (Fallback Mode)')).toBeInTheDocument();
    expect(screen.getByText(/No K-Means cluster assigned/)).toBeInTheDocument();
    expect(screen.getByText(/Geographic Coverage & Classification Notice/)).toBeInTheDocument();
  });

  it('renders MapPage showing assigned vs fallback counts cleanly', async () => {
    vi.spyOn(api, 'fetchMapCommunities').mockResolvedValueOnce({
      total: 2,
      points: [
        {
          area_id: '11-29-569-05522-608691',
          pc11_id: '608691',
          name: 'Tallur',
          district: 'Udupi',
          subdistrict: 'Kundapura',
          unit_type: 'VILLAGE',
          lat: 13.66,
          lon: 74.71,
          score: 74.34,
          tier: 'High',
          band: 'BAND_4_ADEQUATE',
          priority_rank: 1780,
          archetype_id: 3,
          cluster_assignment_status: 'ASSIGNED',
          dist_coast_km: 1.8,
          dist_nearest_shelter_km: 0.9,
          dist_nearest_hospital_km: 5.2,
          population: 8942,
        },
        {
          area_id: '11-29-563-05482-603477',
          pc11_id: '603477',
          name: 'Bappalgundi',
          district: 'Uttara Kannada',
          subdistrict: 'Yellapur',
          unit_type: 'UNKNOWN',
          lat: 14.95,
          lon: 74.65,
          score: 20.14,
          tier: 'Low',
          band: 'BAND_1_CRITICAL',
          priority_rank: 1,
          archetype_id: undefined,
          cluster_assignment_status: 'UNASSIGNED_OUT_OF_STUDY_AREA',
          dist_coast_km: 48.0,
          dist_nearest_shelter_km: 45.0,
          dist_nearest_hospital_km: 68.0,
          population: 120,
        },
      ],
    });

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <BrowserRouter>
          <MapPage />
        </BrowserRouter>
      </QueryClientProvider>
    );

    expect(await screen.findByText(/Assigned: 1 • Fallback: 1/)).toBeInTheDocument();
    expect(screen.getAllByText('Unassigned (Fallback)').length).toBeGreaterThanOrEqual(1);

    // Click unassigned marker to verify inspector drawer shows fallback notice and unavailable unit_type
    const markers = screen.getAllByTestId('mock-marker');
    fireEvent.click(markers[1]);
    expect(await screen.findByText('No K-Means Cluster Assigned')).toBeInTheDocument();
    expect(screen.getAllByText('Classification Unavailable').length).toBeGreaterThanOrEqual(1);
  });
});
