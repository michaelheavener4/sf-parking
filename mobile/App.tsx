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
import * as Location from "expo-location";
import { StatusBar } from "expo-status-bar";

import {
  confirmReport,
  fetchLeaderboard,
  fetchNearbyParking,
  fetchUserPoints,
  LeaderboardEntry,
  NearbyResponse,
  SpotPrediction,
  submitSpotReport,
  UserPoints,
} from "./src/api";

const DEFAULT_SF_COORDS = { latitude: 37.7763, longitude: -122.4243 };
const USER_ID = "sf-mobile-driver-1";

export default function App() {
  const [coords, setCoords] = useState(DEFAULT_SF_COORDS);
  const [radius, setRadius] = useState(250);
  const [nearby, setNearby] = useState<NearbyResponse | null>(null);
  const [points, setPoints] = useState<UserPoints>({
    user_id: USER_ID,
    total_points: 0,
    report_count: 0,
    tier: "Scout",
  });
  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [showBoard, setShowBoard] = useState(false);
  const [loading, setLoading] = useState(false);

  const loadData = useCallback(
    async (lat: number, lon: number, rad: number) => {
      setLoading(true);
      try {
        const [nb, pts] = await Promise.all([
          fetchNearbyParking(lat, lon, rad),
          fetchUserPoints(USER_ID),
        ]);
        setNearby(nb);
        setPoints(pts);
      } catch (err) {
        Alert.alert("Connection Error", String(err));
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    (async () => {
      const { status } = await Location.requestForegroundPermissionsAsync();
      if (status === "granted") {
        const loc = await Location.getCurrentPositionAsync({});
        const next = {
          latitude: loc.coords.latitude,
          longitude: loc.coords.longitude,
        };
        setCoords(next);
        loadData(next.latitude, next.longitude, radius);
      } else {
        loadData(coords.latitude, coords.longitude, radius);
      }
    })();
  }, []);

  const handleReport = async (
    status: "open" | "taken",
    spot?: SpotPrediction
  ) => {
    try {
      const res = await submitSpotReport({
        user_id: USER_ID,
        latitude: spot ? spot.latitude : coords.latitude,
        longitude: spot ? spot.longitude : coords.longitude,
        reporter_latitude: coords.latitude,
        reporter_longitude: coords.longitude,
        post_id: spot?.post_id,
        status,
      });
      setPoints((prev) => ({
        ...prev,
        total_points: res.total_points,
        tier: res.tier,
      }));
      Alert.alert(
        "Thanks!",
        `+${res.points_awarded} pts awarded (${res.total_points} pts · ${res.tier})`
      );
      loadData(coords.latitude, coords.longitude, radius);
    } catch (err) {
      Alert.alert("Report Error", String(err));
    }
  };

  const handleConfirm = async (reportId: number) => {
    try {
      const res = await confirmReport(reportId, USER_ID, true);
      setPoints((prev) => ({
        ...prev,
        total_points: res.total_points,
        tier: res.tier,
      }));
      Alert.alert("Confirmed!", `+${res.points_awarded} pts earned`);
      loadData(coords.latitude, coords.longitude, radius);
    } catch (err) {
      Alert.alert("Confirm Error", String(err));
    }
  };

  const toggleLeaderboard = async () => {
    if (!showBoard) {
      try {
        setLeaderboard(await fetchLeaderboard());
      } catch (_) {}
    }
    setShowBoard((v) => !v);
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
        <TouchableOpacity style={styles.badge} onPress={toggleLeaderboard}>
          <Text style={styles.badgeText}>
            {points.total_points} pts · {points.tier}
          </Text>
        </TouchableOpacity>
      </View>

      <View style={styles.hero}>
        <Text style={styles.heroLabel}>
          Chance of finding a spot within {radius}m
        </Text>
        <Text style={styles.heroProb}>{radiusPct}</Text>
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

      {showBoard ? (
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
                {item.total_points} pts · {item.tier} ({item.contributions}{" "}
                reports)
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
                    {item.distance_m}m · {item.meter_type ?? "Meter"} ·{" "}
                    {item.confidence}
                  </Text>
                  <View style={{ flexDirection: "row", gap: 12 }}>
                    <TouchableOpacity
                      onPress={() => {
                        const url =
                          Platform.OS === "ios"
                            ? `maps://?daddr=${item.latitude},${item.longitude}`
                            : `https://maps.google.com/?daddr=${item.latitude},${item.longitude}`;
                        Linking.openURL(url);
                      }}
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
    padding: 16,
  },
  heroLabel: { color: "#94a3b8", fontSize: 13 },
  heroProb: { color: "#22c55e", fontSize: 34, fontWeight: "800", marginVertical: 4 },
  radiusRow: { flexDirection: "row", gap: 8, marginTop: 6 },
  chip: {
    backgroundColor: "#334155",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
  },
  chipActive: { backgroundColor: "#0284c7" },
  chipText: { color: "#f8fafc", fontSize: 12, fontWeight: "600" },
  reportBar: {
    flexDirection: "row",
    gap: 10,
    paddingHorizontal: 16,
    marginTop: 12,
  },
  reportBtn: { flex: 1, paddingVertical: 12, borderRadius: 10, alignItems: "center" },
  openBtn: { backgroundColor: "#166534" },
  takenBtn: { backgroundColor: "#991b1b" },
  reportBtnText: { color: "#f8fafc", fontWeight: "700", fontSize: 13 },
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
