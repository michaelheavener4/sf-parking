import React, { useCallback, useEffect, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  FlatList,
  Linking,
  Platform,
  SafeAreaView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import * as Location from "expo-location";
import MapView, { Callout, Circle, Marker } from "react-native-maps";
import { StatusBar } from "expo-status-bar";

import {
  confirmReport,
  fetchLeaderboard,
  fetchNearbyParking,
  fetchUserPoints,
  LeaderboardEntry,
  NearbyResponse,
  registerUser,
  SpotPrediction,
  submitSpotReport,
  UserPoints,
} from "./src/api";

const DEFAULT_SF_COORDS = { latitude: 37.7763, longitude: -122.4243 };
const STORAGE_TOKEN_KEY = "sf_parking_token";
const STORAGE_USER_KEY = "sf_parking_user_id";

type ViewMode = "map" | "list" | "leaderboard";

function pinColor(prob: number | null): string {
  if (prob == null) return "#38bdf8";
  if (prob >= 0.7) return "#22c55e";
  if (prob >= 0.4) return "#f59e0b";
  return "#ef4444";
}

export default function App() {
  const [coords, setCoords] = useState(DEFAULT_SF_COORDS);
  const [deviceCoords, setDeviceCoords] = useState(DEFAULT_SF_COORDS);
  const [radius, setRadius] = useState(250);
  const [nearby, setNearby] = useState<NearbyResponse | null>(null);
  const [userId, setUserId] = useState<string>("sf-mobile-driver-1");
  const [token, setToken] = useState<string | undefined>(undefined);
  const [points, setPoints] = useState<UserPoints>({
    user_id: "sf-mobile-driver-1",
    total_points: 0,
    report_count: 0,
    tier: "Scout",
  });
  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [viewMode, setViewMode] = useState<ViewMode>("map");
  const [loading, setLoading] = useState(false);

  const ensureAccount = useCallback(async (): Promise<{ uid: string; tok?: string }> => {
    const savedUid = await AsyncStorage.getItem(STORAGE_USER_KEY);
    const savedTok = await AsyncStorage.getItem(STORAGE_TOKEN_KEY);
    if (savedUid && savedTok) {
      setUserId(savedUid);
      setToken(savedTok);
      return { uid: savedUid, tok: savedTok };
    }
    try {
      const acct = await registerUser("SF Driver");
      await AsyncStorage.setItem(STORAGE_USER_KEY, acct.user_id);
      await AsyncStorage.setItem(STORAGE_TOKEN_KEY, acct.token);
      setUserId(acct.user_id);
      setToken(acct.token);
      return { uid: acct.user_id, tok: acct.token };
    } catch (_) {
      return { uid: userId, tok: token };
    }
  }, [userId, token]);

  const loadData = useCallback(
    async (lat: number, lon: number, rad: number, uidOverride?: string) => {
      const activeUid = uidOverride ?? userId;
      setLoading(true);
      try {
        const [nb, pts] = await Promise.all([
          fetchNearbyParking(lat, lon, rad),
          fetchUserPoints(activeUid),
        ]);
        setNearby(nb);
        setPoints(pts);
      } catch (err) {
        Alert.alert("Connection Error", String(err));
      } finally {
        setLoading(false);
      }
    },
    [userId]
  );

  useEffect(() => {
    (async () => {
      const { uid } = await ensureAccount();
      const { status } = await Location.requestForegroundPermissionsAsync();
      if (status === "granted") {
        const loc = await Location.getCurrentPositionAsync({});
        const next = {
          latitude: loc.coords.latitude,
          longitude: loc.coords.longitude,
        };
        setCoords(next);
        setDeviceCoords(next);
        loadData(next.latitude, next.longitude, radius, uid);
      } else {
        loadData(coords.latitude, coords.longitude, radius, uid);
      }
    })();
  }, []);

  const handleReport = async (
    status: "open" | "taken",
    spot?: SpotPrediction
  ) => {
    try {
      const { uid, tok } = token ? { uid: userId, tok: token } : await ensureAccount();
      const res = await submitSpotReport(
        {
          user_id: uid,
          latitude: spot ? spot.latitude : coords.latitude,
          longitude: spot ? spot.longitude : coords.longitude,
          reporter_latitude: deviceCoords.latitude,
          reporter_longitude: deviceCoords.longitude,
          post_id: spot?.post_id,
          status,
        },
        tok
      );
      setPoints((prev) => ({
        ...prev,
        total_points: res.total_points,
        tier: res.tier,
      }));
      const streakMsg =
        res.streak_days && res.streak_days > 1 ? ` · 🔥 ${res.streak_days}d streak` : "";
      Alert.alert(
        "Thanks!",
        `+${res.points_awarded} pts awarded (${res.total_points} pts · ${res.tier}${streakMsg})`
      );
      loadData(coords.latitude, coords.longitude, radius, uid);
    } catch (err) {
      Alert.alert("Report Error", String(err));
    }
  };

  const handleConfirm = async (reportId: number) => {
    try {
      const { uid, tok } = token ? { uid: userId, tok: token } : await ensureAccount();
      const res = await confirmReport(reportId, uid, true, tok);
      setPoints((prev) => ({
        ...prev,
        total_points: res.total_points,
        tier: res.tier,
      }));
      Alert.alert("Confirmed!", `+${res.points_awarded} pts earned`);
      loadData(coords.latitude, coords.longitude, radius, uid);
    } catch (err) {
      Alert.alert("Confirm Error", String(err));
    }
  };

  const openDirections = (lat: number, lon: number) => {
    const url =
      Platform.OS === "ios"
        ? `maps://?daddr=${lat},${lon}`
        : `https://maps.google.com/?daddr=${lat},${lon}`;
    Linking.openURL(url);
  };

  const switchMode = async (mode: ViewMode) => {
    setViewMode(mode);
    if (mode === "leaderboard") {
      try {
        setLeaderboard(await fetchLeaderboard());
      } catch (_) {}
    }
  };

  const radiusPct =
    nearby?.radius_success_probability != null
      ? `${(nearby.radius_success_probability * 100).toFixed(1)}%`
      : "—";

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="light" />
      <View style={styles.header}>
        <Text style={styles.title}>SF Parking</Text>
        <TouchableOpacity
          style={styles.badge}
          onPress={() => switchMode(viewMode === "leaderboard" ? "map" : "leaderboard")}
        >
          <Text style={styles.badgeText}>
            {points.total_points} pts · {points.tier}
          </Text>
        </TouchableOpacity>
      </View>

      <View style={styles.hero}>
        <View style={styles.cardRow}>
          <View>
            <Text style={styles.heroLabel}>Open space within {radius}m</Text>
            <Text style={styles.heroProb}>{radiusPct}</Text>
          </View>
          <View style={styles.modeToggle}>
            {(["map", "list", "leaderboard"] as ViewMode[]).map((m) => (
              <TouchableOpacity
                key={m}
                style={[styles.chip, viewMode === m && styles.chipActive]}
                onPress={() => switchMode(m)}
              >
                <Text style={styles.chipText}>
                  {m === "map" ? "Map" : m === "list" ? "List" : "Top"}
                </Text>
              </TouchableOpacity>
            ))}
          </View>
        </View>
        <View style={styles.radiusRow}>
          {[100, 250, 500].map((r) => (
            <TouchableOpacity
              key={r}
              style={[styles.chip, radius === r && styles.chipActive]}
              onPress={() => {
                setRadius(r);
                loadData(coords.latitude, coords.longitude, r);
              }}
            >
              <Text style={styles.chipText}>{r}m</Text>
            </TouchableOpacity>
          ))}
        </View>
      </View>

      <View style={styles.reportBar}>
        <TouchableOpacity
          style={[styles.reportBtn, styles.openBtn]}
          onPress={() => handleReport("open")}
        >
          <Text style={styles.reportBtnText}>Spot Open (+10 pts)</Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.reportBtn, styles.takenBtn]}
          onPress={() => handleReport("taken")}
        >
          <Text style={styles.reportBtnText}>Spot Taken (+10 pts)</Text>
        </TouchableOpacity>
      </View>

      {viewMode === "map" ? (
        <View style={styles.mapWrap}>
          <MapView
            style={styles.map}
            initialRegion={{
              latitude: coords.latitude,
              longitude: coords.longitude,
              latitudeDelta: 0.012,
              longitudeDelta: 0.012,
            }}
            onPress={(e) => {
              const next = e.nativeEvent.coordinate;
              setCoords(next);
              loadData(next.latitude, next.longitude, radius);
            }}
          >
            <Circle
              center={coords}
              radius={radius}
              strokeColor="rgba(56, 189, 248, 0.8)"
              fillColor="rgba(56, 189, 248, 0.12)"
            />
            <Marker coordinate={coords} title="Destination" pinColor="#38bdf8" />
            {(nearby?.spots ?? []).map((spot) => {
              const pct =
                spot.availability_probability != null
                  ? `${Math.round(spot.availability_probability * 100)}%`
                  : "—";
              return (
                <Marker
                  key={spot.post_id}
                  coordinate={{ latitude: spot.latitude, longitude: spot.longitude }}
                  pinColor={pinColor(spot.availability_probability)}
                >
                  <Callout onPress={() => openDirections(spot.latitude, spot.longitude)}>
                    <View style={{ width: 180 }}>
                      <Text style={{ fontWeight: "700" }}>{spot.street}</Text>
                      <Text>
                        Availability: {pct} · {spot.distance_m}m
                      </Text>
                      <Text style={{ color: "#0284c7", marginTop: 4 }}>
                        Tap to Navigate →
                      </Text>
                    </View>
                  </Callout>
                </Marker>
              );
            })}
          </MapView>
        </View>
      ) : viewMode === "leaderboard" ? (
        <FlatList
          data={leaderboard}
          keyExtractor={(item) => item.user_id}
          contentContainerStyle={styles.list}
          renderItem={({ item }) => (
            <View style={styles.card}>
              <Text style={styles.cardTitle}>
                #{item.rank} {item.user_id}
              </Text>
              <Text style={styles.cardSub}>
                {item.total_points} pts · {item.tier} ({item.contributions} reports)
              </Text>
            </View>
          )}
        />
      ) : loading ? (
        <ActivityIndicator color="#38bdf8" style={{ marginTop: 32 }} />
      ) : (
        <FlatList
          data={nearby?.spots ?? []}
          keyExtractor={(item) => item.post_id}
          contentContainerStyle={styles.list}
          ListHeaderComponent={
            nearby?.community_reports?.length ? (
              <View style={{ marginBottom: 10 }}>
                <Text style={styles.sectionTitle}>Live Community Reports</Text>
                {nearby.community_reports.slice(0, 3).map((rep) => (
                  <View key={rep.report_id} style={styles.reportCard}>
                    <View>
                      <Text style={styles.cardTitle}>
                        {rep.status.toUpperCase()} · {rep.distance_m}m away
                      </Text>
                      <Text style={styles.cardSub}>
                        {rep.age_minutes}m ago by {rep.user_id}
                      </Text>
                    </View>
                    <TouchableOpacity
                      style={styles.confirmBtn}
                      onPress={() => handleConfirm(rep.report_id)}
                    >
                      <Text style={styles.confirmText}>Confirm +5</Text>
                    </TouchableOpacity>
                  </View>
                ))}
              </View>
            ) : null
          }
          renderItem={({ item }) => {
            const pct =
              item.availability_probability != null
                ? `${Math.round(item.availability_probability * 100)}%`
                : "—";
            return (
              <View style={styles.card}>
                <View style={styles.cardRow}>
                  <Text style={styles.cardTitle}>{item.street}</Text>
                  <Text style={styles.probText}>{pct}</Text>
                </View>
                <View style={styles.cardRow}>
                  <Text style={styles.cardSub}>
                    {item.distance_m}m · {item.meter_type ?? "Meter"} · {item.confidence}
                  </Text>
                  <View style={{ flexDirection: "row", gap: 12 }}>
                    <TouchableOpacity
                      onPress={() => openDirections(item.latitude, item.longitude)}
                    >
                      <Text style={styles.linkText}>Navigate</Text>
                    </TouchableOpacity>
                    <TouchableOpacity onPress={() => handleReport("open", item)}>
                      <Text style={styles.linkText}>Report +15 pts</Text>
                    </TouchableOpacity>
                  </View>
                </View>
              </View>
            );
          }}
        />
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#0f172a" },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    padding: 16,
  },
  title: { color: "#f8fafc", fontSize: 20, fontWeight: "700" },
  badge: {
    backgroundColor: "#38bdf8",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 999,
  },
  badgeText: { color: "#082f49", fontWeight: "700", fontSize: 12 },
  hero: {
    backgroundColor: "#1e293b",
    marginHorizontal: 16,
    borderRadius: 12,
    padding: 14,
  },
  heroLabel: { color: "#94a3b8", fontSize: 12 },
  heroProb: { color: "#22c55e", fontSize: 30, fontWeight: "800", marginVertical: 2 },
  modeToggle: { flexDirection: "row", gap: 6 },
  radiusRow: { flexDirection: "row", gap: 8, marginTop: 6 },
  chip: {
    backgroundColor: "#334155",
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
  },
  chipActive: { backgroundColor: "#0284c7" },
  chipText: { color: "#f8fafc", fontSize: 12, fontWeight: "600" },
  reportBar: {
    flexDirection: "row",
    gap: 10,
    paddingHorizontal: 16,
    marginTop: 10,
  },
  reportBtn: { flex: 1, paddingVertical: 11, borderRadius: 10, alignItems: "center" },
  openBtn: { backgroundColor: "#166534" },
  takenBtn: { backgroundColor: "#991b1b" },
  reportBtnText: { color: "#f8fafc", fontWeight: "700", fontSize: 13 },
  mapWrap: { flex: 1, marginTop: 10, overflow: "hidden" },
  map: { flex: 1 },
  list: { padding: 16, gap: 10 },
  sectionTitle: { color: "#94a3b8", fontSize: 12, fontWeight: "700", marginBottom: 6 },
  card: { backgroundColor: "#1e293b", borderRadius: 10, padding: 12, marginBottom: 8 },
  reportCard: {
    backgroundColor: "#172554",
    borderRadius: 10,
    padding: 12,
    marginBottom: 8,
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  cardRow: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  cardTitle: { color: "#f8fafc", fontSize: 15, fontWeight: "600" },
  cardSub: { color: "#94a3b8", fontSize: 12, marginTop: 4 },
  probText: { color: "#22c55e", fontSize: 16, fontWeight: "700" },
  linkText: { color: "#38bdf8", fontSize: 12, fontWeight: "600", marginTop: 4 },
  confirmBtn: {
    backgroundColor: "#0284c7",
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
  },
  confirmText: { color: "#f8fafc", fontWeight: "700", fontSize: 12 },
});
