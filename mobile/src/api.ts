/**
 * Typed REST client for the SF Parking Intelligence backend (src/sf_parking/api.py).
 */

export const DEFAULT_API_BASE =
  process.env.EXPO_PUBLIC_SF_PARKING_API_URL ?? "http://127.0.0.1:8000";

export interface SpotPrediction {
  post_id: string;
  street: string;
  meter_type: string | null;
  latitude: number;
  longitude: number;
  distance_m: number;
  availability_probability: number | null;
  confidence: string;
  score?: number;
}

export interface CommunityReport {
  report_id: number;
  user_id: string;
  post_id: string | null;
  latitude: number;
  longitude: number;
  status: "open" | "taken" | "blocked" | "sweeping";
  notes: string | null;
  age_minutes: number;
  distance_m: number;
}

export interface NearbyResponse {
  mode: "forecast" | "inventory_only";
  radius_success_probability: number | null;
  model_version: string | null;
  spots: SpotPrediction[];
  community_reports: CommunityReport[];
}

export interface UserPoints {
  user_id: string;
  total_points: number;
  report_count: number;
  tier: string;
}

export interface LeaderboardEntry {
  rank: number;
  user_id: string;
  total_points: number;
  contributions: number;
  tier: string;
}

export async function fetchNearbyParking(
  lat: number,
  lon: number,
  radius = 250,
  apiBase = DEFAULT_API_BASE
): Promise<NearbyResponse> {
  const url = `${apiBase}/api/parking/nearby?lat=${lat}&lon=${lon}&radius=${radius}&limit=20`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Nearby API error (${res.status})`);
  }
  return res.json();
}

export async function fetchUserPoints(
  userId: string,
  apiBase = DEFAULT_API_BASE
): Promise<UserPoints> {
  const res = await fetch(`${apiBase}/api/users/${encodeURIComponent(userId)}/points`);
  if (!res.ok) {
    throw new Error(`Points API error (${res.status})`);
  }
  return res.json();
}

export interface AuthAccount {
  user_id: string;
  display_name: string;
  token: string;
  streak_days: number;
}

export async function registerUser(
  displayName: string,
  apiBase = DEFAULT_API_BASE
): Promise<AuthAccount> {
  const res = await fetch(`${apiBase}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ display_name: displayName }),
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.error ?? `Register error (${res.status})`);
  }
  return body;
}

export async function submitSpotReport(
  payload: {
    user_id: string;
    latitude: number;
    longitude: number;
    reporter_latitude?: number;
    reporter_longitude?: number;
    post_id?: string;
    status: "open" | "taken" | "blocked" | "sweeping";
    notes?: string;
  },
  token?: string,
  apiBase = DEFAULT_API_BASE
): Promise<{
  report_id: number;
  points_awarded: number;
  streak_days?: number;
  total_points: number;
  tier: string;
}> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(`${apiBase}/api/reports`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.error ?? `Report error (${res.status})`);
  }
  return body;
}

export async function confirmReport(
  reportId: number,
  userId: string,
  agrees = true,
  token?: string,
  apiBase = DEFAULT_API_BASE
): Promise<{ points_awarded: number; total_points: number; tier: string }> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(`${apiBase}/api/reports/${reportId}/confirm`, {
    method: "POST",
    headers,
    body: JSON.stringify({ user_id: userId, agrees }),
  });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.error ?? `Confirm error (${res.status})`);
  }
  return body;
}

export async function fetchLeaderboard(
  limit = 15,
  apiBase = DEFAULT_API_BASE
): Promise<LeaderboardEntry[]> {
  const res = await fetch(`${apiBase}/api/leaderboard?limit=${limit}`);
  if (!res.ok) {
    throw new Error(`Leaderboard API error (${res.status})`);
  }
  const data = await res.json();
  return data.leaderboard ?? [];
}
