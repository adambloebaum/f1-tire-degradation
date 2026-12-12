"""Fetch 2023-2026 Formula 1 race timing, stints, pit, weather, and race control via OpenF1."""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
import requests

from f1_deg.paths import CACHE_DIR, RAW_DIR

BASE_URL = "https://api.openf1.org/v1"
YEARS = (2023, 2024, 2025, 2026)

# Canonical circuit names keyed by OpenF1 circuit_short_name
CIRCUIT_MAP = {
    "Sakhir": "Bahrain",
    "Jeddah": "Saudi Arabia",
    "Melbourne": "Australia",
    "Baku": "Azerbaijan",
    "Miami": "Miami",
    "Imola": "Emilia Romagna",
    "Monte Carlo": "Monaco",
    "Catalunya": "Spain",
    "Montreal": "Canada",
    "Spielberg": "Austria",
    "Silverstone": "Great Britain",
    "Hungaroring": "Hungary",
    "Spa-Francorchamps": "Belgium",
    "Zandvoort": "Netherlands",
    "Monza": "Italy",
    "Singapore": "Singapore",
    "Suzuka": "Japan",
    "Lusail": "Qatar",
    "Austin": "United States",
    "Mexico City": "Mexico City",
    "Interlagos": "Sao Paulo",
    "Las Vegas": "Las Vegas",
    "Yas Marina Circuit": "Abu Dhabi",
    "Shanghai": "China",
    "Madring": "Madrid",
}

DELETED_RE = re.compile(r"CAR\s+(\d+)\s+.*DELETED.*LAP\s+(\d+)", re.IGNORECASE)


def fetch_json(session: requests.Session, endpoint: str, params: dict, cache_key: str):
    cache_path = CACHE_DIR / f"{cache_key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = f"{BASE_URL}/{endpoint}"
    for attempt in range(10):
        try:
            resp = session.get(url, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                cache_path.write_text(json.dumps(data), encoding="utf-8")
                time.sleep(1.05)
                return data
            if resp.status_code == 404:
                cache_path.write_text("[]", encoding="utf-8")
                time.sleep(0.5)
                return []
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) + 1.0 if retry_after and retry_after.isdigit() else min(30.0, 2.0 * (1.7**attempt))
                print(f"    [RETRY {attempt+1}] {cache_key} HTTP {resp.status_code}, sleep {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            wait = min(30.0, 2.0 * (1.7**attempt))
            print(f"    [RETRY {attempt+1}] {cache_key} err={exc}, sleep {wait:.1f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {endpoint} {params} after retries")


def parse_neutralized_windows(rc: list[dict]) -> tuple[
    list[tuple[pd.Timestamp, pd.Timestamp]], dict[int, pd.Timestamp], dict[tuple[int, int], pd.Timestamp]
]:
    """Return flag windows and the first announcement time for lap exclusions and deletions."""
    if not rc:
        return [], {}, {}

    df = pd.DataFrame(rc)
    df["ts"] = pd.to_datetime(df["date"], format="ISO8601", utc=True, errors="coerce")
    df = df.sort_values("ts").reset_index(drop=True)

    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    neutralized_laps: dict[int, pd.Timestamp] = {}
    deleted_pairs: dict[tuple[int, int], pd.Timestamp] = {}

    sc_start: pd.Timestamp | None = None
    vsc_start: pd.Timestamp | None = None
    red_start: pd.Timestamp | None = None

    for _, row in df.iterrows():
        ts = row["ts"]
        cat = str(row.get("category") or "")
        flag = str(row.get("flag") or "").upper()
        scope = str(row.get("scope") or "").upper()
        msg = str(row.get("message") or "").upper()
        lap = row.get("lap_number")
        lap_int = int(lap) if pd.notna(lap) else None

        # Deleted laps from track limits
        m = DELETED_RE.search(msg)
        if m:
            deleted_pairs.setdefault((int(m.group(1)), int(m.group(2))), ts)

        if pd.isna(ts):
            continue

        # Safety Car window
        if cat == "SafetyCar":
            if "VIRTUAL SAFETY CAR DEPLOYED" in msg:
                vsc_start = ts
                if lap_int is not None:
                    neutralized_laps.setdefault(lap_int, ts)
            elif "VIRTUAL SAFETY CAR ENDING" in msg:
                if vsc_start is not None:
                    intervals.append((vsc_start, ts + pd.Timedelta(seconds=15)))
                    vsc_start = None
                if lap_int is not None:
                    neutralized_laps.setdefault(lap_int, ts)
            elif "SAFETY CAR DEPLOYED" in msg:
                sc_start = ts
                if lap_int is not None:
                    neutralized_laps.setdefault(lap_int, ts)
            elif "SAFETY CAR IN THIS LAP" in msg:
                if sc_start is not None:
                    intervals.append((sc_start, ts + pd.Timedelta(seconds=120)))
                    sc_start = None
                if lap_int is not None:
                    neutralized_laps.setdefault(lap_int, ts)
                    neutralized_laps.setdefault(lap_int + 1, ts)

        # Red Flag window
        if flag == "RED" or "RED FLAG" in msg:
            red_start = ts
            if lap_int is not None:
                neutralized_laps.setdefault(lap_int, ts)
        elif flag in ("GREEN", "CLEAR") and scope == "TRACK":
            if red_start is not None:
                intervals.append((red_start, ts + pd.Timedelta(seconds=30)))
                red_start = None
            if sc_start is not None:
                intervals.append((sc_start, ts))
                sc_start = None
            if vsc_start is not None:
                intervals.append((vsc_start, ts))
                vsc_start = None
        # Track-wide yellow or double yellow
        elif flag in ("YELLOW", "DOUBLE YELLOW") and scope == "TRACK":
            intervals.append((ts, ts + pd.Timedelta(seconds=45)))
            if lap_int is not None:
                neutralized_laps.setdefault(lap_int, ts)

    # Close any open windows through end of race
    last_ts = df["ts"].dropna().max()
    if pd.notna(last_ts):
        for st in (sc_start, vsc_start, red_start):
            if st is not None:
                intervals.append((st, last_ts + pd.Timedelta(seconds=180)))

    return intervals, neutralized_laps, deleted_pairs


def compute_pit_losses(laps_df: pd.DataFrame, pits_raw: list[dict]) -> pd.DataFrame:
    """Compute empirical pit-stop time loss plus OpenF1 lane/pit durations."""
    pit_lookup = {}
    for p in pits_raw:
        key = (int(p["driver_number"]), int(p["lap_number"]))
        pit_lookup[key] = (p.get("lane_duration"), p.get("pit_duration"), p.get("stop_duration"))

    records = []
    for drv, dlaps in laps_df.groupby("DriverNumber"):
        dlaps = dlaps.sort_values("LapNumber").reset_index(drop=True)
        lt = dlaps["LapTimeSec"].to_numpy()
        ln = dlaps["LapNumber"].to_numpy()
        p_in = dlaps["IsPitInLap"].to_numpy()
        p_out = dlaps["IsPitOutLap"].to_numpy()
        neut = dlaps["IsNeutralized"].to_numpy()

        for i in range(len(dlaps) - 1):
            if not (p_in[i] and p_out[i + 1]):
                continue
            if ln[i + 1] != ln[i] + 1:
                continue
            if neut[i] or neut[i + 1]:
                continue
            if not (np.isfinite(lt[i]) and np.isfinite(lt[i + 1])):
                continue

            neighbors = []
            for j in (i - 2, i - 1, i + 2, i + 3):
                if (
                    0 <= j < len(dlaps)
                    and ln[j] > 1
                    and not p_in[j]
                    and not p_out[j]
                    and not neut[j]
                    and np.isfinite(lt[j])
                ):
                    neighbors.append(lt[j])
            if len(neighbors) < 2:
                continue
            base = float(np.median(neighbors))
            loss = float((lt[i] + lt[i + 1]) - 2.0 * base)
            lane_d, pit_d, stop_d = pit_lookup.get((int(drv), int(ln[i])), (None, None, None))
            if 10.0 <= loss <= 45.0:
                records.append(
                    {
                        "DriverNumber": int(drv),
                        "Driver": str(dlaps.loc[i, "Driver"]),
                        "PitLap": int(ln[i]),
                        "PitLossSec": loss,
                        "LaneDurationSec": float(lane_d) if lane_d is not None else np.nan,
                        "PitDurationSec": float(pit_d) if pit_d is not None else np.nan,
                        "StopDurationSec": float(stop_d) if stop_d is not None else np.nan,
                    }
                )
    return pd.DataFrame(records)


def fetch_all() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    http = requests.Session()
    http.headers.update({"User-Agent": "f1-tire-degradation/0.1"})

    all_laps = []
    race_rows = []
    pit_rows = []

    t0 = time.time()
    for year in YEARS:
        sessions = fetch_json(http, "sessions", {"year": year, "session_name": "Race"}, f"sessions_{year}")
        sessions = sorted(sessions, key=lambda x: x.get("date_start") or "")
        print(f"\n=== Season {year}: {len(sessions)} candidate Race sessions ===", flush=True)

        rnd = 0
        for s in sessions:
            sk = int(s["session_key"])
            circuit_short = str(s.get("circuit_short_name") or "")
            country = str(s.get("country_name") or "")
            location = str(s.get("location") or "")
            date_start = str(s.get("date_start") or "")[:10]

            laps_raw = fetch_json(http, "laps", {"session_key": sk}, f"{sk}_laps")
            if len(laps_raw) < 200:
                print(f"  [SKIP] {year} sk={sk} {circuit_short} ({date_start}): only {len(laps_raw)} laps", flush=True)
                continue

            stints_raw = fetch_json(http, "stints", {"session_key": sk}, f"{sk}_stints")
            pits_raw = fetch_json(http, "pit", {"session_key": sk}, f"{sk}_pit")
            weather_raw = fetch_json(http, "weather", {"session_key": sk}, f"{sk}_weather")
            rc_raw = fetch_json(http, "race_control", {"session_key": sk}, f"{sk}_race_control")
            drivers_raw = fetch_json(http, "drivers", {"session_key": sk}, f"{sk}_drivers")

            if len(stints_raw) == 0 or len(drivers_raw) < 10:
                print(f"  [SKIP] {year} sk={sk} {circuit_short}: incomplete stints/drivers", flush=True)
                continue

            rnd += 1
            circuit = CIRCUIT_MAP.get(circuit_short, circuit_short)
            race_id = f"{year}_{rnd:02d}"

            # Driver metadata map
            drv_map = {}
            for d in drivers_raw:
                dn = int(d["driver_number"])
                drv_map[dn] = (
                    str(d.get("name_acronym") or dn),
                    str(d.get("team_name") or "Unknown"),
                )

            # Build laps dataframe
            ldf = pd.DataFrame(laps_raw)
            ldf["DriverNumber"] = ldf["driver_number"].astype(int)
            ldf["LapNumber"] = ldf["lap_number"].astype(int)
            ldf["LapTimeSec"] = pd.to_numeric(ldf["lap_duration"], errors="coerce")
            ldf["IsPitOutLap"] = ldf["is_pit_out_lap"].fillna(False).astype(bool)
            ldf["LapStartTS"] = pd.to_datetime(ldf["date_start"], format="ISO8601", utc=True, errors="coerce")
            ldf["LapEndTS"] = ldf["LapStartTS"] + pd.to_timedelta(ldf["LapTimeSec"], unit="s")
            ldf["Driver"] = ldf["DriverNumber"].map(lambda x, m=drv_map: m.get(x, (str(x), "Unknown"))[0])
            ldf["Team"] = ldf["DriverNumber"].map(lambda x, m=drv_map: m.get(x, (str(x), "Unknown"))[1])

            # Pit-in laps from pit endpoint
            pit_in_set = {(int(p["driver_number"]), int(p["lap_number"])) for p in pits_raw if p.get("lap_number") is not None}
            ldf["IsPitInLap"] = [
                (dn, ln) in pit_in_set for dn, ln in zip(ldf["DriverNumber"], ldf["LapNumber"])
            ]

            # Stint & compound assignment via (driver_number, lap_start..lap_end)
            stint_lookup = {}
            wet_race = False
            for st in stints_raw:
                comp = str(st.get("compound") or "UNKNOWN").upper()
                if comp in ("INTERMEDIATE", "WET"):
                    wet_race = True
                dn = int(st["driver_number"])
                l_start = st.get("lap_start")
                l_end = st.get("lap_end")
                s_num = int(st.get("stint_number") or 0)
                age0 = int(st.get("tyre_age_at_start") or 0)
                if l_start is None or l_end is None:
                    continue
                for ln in range(int(l_start), int(l_end) + 1):
                    stint_lookup[(dn, ln)] = (s_num, comp, age0 + (ln - int(l_start)) + 1, age0 == 0, age0)

            stint_vals = [stint_lookup.get((dn, ln), (np.nan, "UNKNOWN", np.nan, True, np.nan))
                          for dn, ln in zip(ldf["DriverNumber"], ldf["LapNumber"])]
            ldf["Stint"] = [v[0] for v in stint_vals]
            ldf["Compound"] = [v[1] for v in stint_vals]
            ldf["TyreLife"] = [v[2] for v in stint_vals]
            ldf["FreshTyre"] = [v[3] for v in stint_vals]
            ldf["TyreAgeAtStart"] = [v[4] for v in stint_vals]

            # Weather merge (nearest timestamp to LapStartTS)
            if weather_raw:
                wdf = pd.DataFrame(weather_raw)
                wdf["WeatherTS"] = pd.to_datetime(wdf["date"], format="ISO8601", utc=True, errors="coerce")
                wdf = wdf.dropna(subset=["WeatherTS"]).sort_values("WeatherTS")
                mean_track_temp = float(pd.to_numeric(wdf["track_temperature"], errors="coerce").mean())
                mean_air_temp = float(pd.to_numeric(wdf["air_temperature"], errors="coerce").mean())
                rain_frac = float(pd.to_numeric(wdf["rainfall"], errors="coerce").gt(0).mean())

                valid_ts = ldf[ldf["LapStartTS"].notna()].sort_values("LapStartTS")
                na_ts = ldf[ldf["LapStartTS"].isna()].copy()
                merged = pd.merge_asof(
                    valid_ts,
                    wdf[["WeatherTS", "track_temperature", "air_temperature", "humidity", "rainfall"]],
                    left_on="LapStartTS",
                    right_on="WeatherTS",
                    direction="nearest",
                )
                # Keep the historical fit unchanged. Forecasts can only see
                # weather published by the start of the observed lap.
                merged["TrackTempAsOf"] = pd.merge_asof(
                    valid_ts[["LapStartTS"]],
                    wdf[["WeatherTS", "track_temperature"]],
                    left_on="LapStartTS",
                    right_on="WeatherTS",
                    direction="backward",
                )["track_temperature"].to_numpy()
                for c in ("track_temperature", "air_temperature", "humidity", "rainfall"):
                    na_ts[c] = np.nan
                ldf = pd.concat([merged, na_ts], ignore_index=True)
                ldf = ldf.rename(
                    columns={
                        "track_temperature": "TrackTemp",
                        "air_temperature": "AirTemp",
                        "humidity": "Humidity",
                        "rainfall": "Rainfall",
                    }
                )
            else:
                mean_track_temp = mean_air_temp = rain_frac = np.nan
                for c in ("TrackTemp", "TrackTempAsOf", "AirTemp", "Humidity", "Rainfall"):
                    ldf[c] = np.nan

            # Race control: neutralized windows & deleted laps
            intervals, neut_laps, deleted_pairs = parse_neutralized_windows(rc_raw)
            overlap_flag = np.zeros(len(ldf), dtype=bool)
            if intervals:
                starts = ldf["LapStartTS"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
                ends = ldf["LapEndTS"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
                valid_se = pd.notna(starts) & pd.notna(ends)
                for iv_start, iv_end in intervals:
                    iv_s = iv_start.tz_convert("UTC").tz_localize(None).to_datetime64()
                    iv_e = iv_end.tz_convert("UTC").tz_localize(None).to_datetime64()
                    overlap = valid_se & (starts <= iv_e) & (ends >= iv_s)
                    overlap_flag |= overlap
            pairs = list(zip(ldf["DriverNumber"], ldf["LapNumber"]))
            ldf["IsNeutralized"] = overlap_flag | ldf["LapNumber"].isin(neut_laps)
            ldf["Deleted"] = [pair in deleted_pairs for pair in pairs]

            # An overlapping flag is observable by lap completion. Explicit lap
            # exclusions and deletions may be announced much later.
            ldf["ExcludedAtTS"] = pd.DataFrame({
                "overlap": ldf["LapEndTS"].where(overlap_flag),
                "flag": pd.to_datetime(ldf["LapNumber"].map(neut_laps), utc=True),
                "deleted": pd.to_datetime([deleted_pairs.get(pair) for pair in pairs], utc=True),
            }).min(axis=1)

            # Compute GapToAheadSec within each LapNumber ordered by LapEndTS
            ldf = ldf.sort_values(["LapNumber", "LapEndTS"]).reset_index(drop=True)
            ldf["GapToAheadSec"] = ldf.groupby("LapNumber")["LapEndTS"].diff().dt.total_seconds()
            ldf["PositionOnLap"] = ldf.groupby("LapNumber").cumcount() + 1

            # Also flag missing sector timings or impossible outliers later in preparation step
            ldf["HasAllSectors"] = (
                ldf["duration_sector_1"].notna()
                & ldf["duration_sector_2"].notna()
                & ldf["duration_sector_3"].notna()
            )

            total_laps = int(ldf["LapNumber"].max())
            ldf["RaceId"] = race_id
            ldf["SessionKey"] = sk
            ldf["Year"] = year
            ldf["Round"] = rnd
            ldf["Circuit"] = circuit
            ldf["CircuitShort"] = circuit_short
            ldf["Country"] = country
            ldf["Location"] = location
            ldf["EventDate"] = date_start
            ldf["TotalRaceLaps"] = total_laps
            ldf["WetRace"] = wet_race

            keep_cols = [
                "RaceId",
                "SessionKey",
                "Year",
                "Round",
                "Circuit",
                "CircuitShort",
                "Country",
                "Location",
                "EventDate",
                "TotalRaceLaps",
                "WetRace",
                "DriverNumber",
                "Driver",
                "Team",
                "LapNumber",
                "LapStartTS",
                "LapEndTS",
                "TrackTempAsOf",
                "ExcludedAtTS",
                "Stint",
                "Compound",
                "TyreLife",
                "FreshTyre",
                "TyreAgeAtStart",
                "LapTimeSec",
                "GapToAheadSec",
                "PositionOnLap",
                "IsPitInLap",
                "IsPitOutLap",
                "IsNeutralized",
                "Deleted",
                "HasAllSectors",
                "TrackTemp",
                "AirTemp",
                "Humidity",
                "Rainfall",
            ]
            all_laps.append(ldf[keep_cols])

            dry_laps = ldf[ldf["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]
            stints_per_drv = dry_laps.groupby("DriverNumber")["Stint"].nunique()

            if not wet_race:
                pl = compute_pit_losses(ldf, pits_raw)
                if len(pl) > 0:
                    pl["RaceId"] = race_id
                    pl["Year"] = year
                    pl["Round"] = rnd
                    pl["Circuit"] = circuit
                    pit_rows.append(pl)

            race_rows.append(
                {
                    "RaceId": race_id,
                    "SessionKey": sk,
                    "Year": year,
                    "Round": rnd,
                    "Circuit": circuit,
                    "CircuitShort": circuit_short,
                    "Country": country,
                    "Location": location,
                    "EventDate": date_start,
                    "TotalRaceLaps": total_laps,
                    "WetRace": wet_race,
                    "RawLaps": len(ldf),
                    "MultiStintDrivers": int((stints_per_drv >= 2).sum()),
                    "DriversWithDryLaps": len(stints_per_drv),
                    "CompoundsUsed": ",".join(sorted(dry_laps["Compound"].unique())),
                    "MeanTrackTemp": mean_track_temp,
                    "MeanAirTemp": mean_air_temp,
                    "RainFrac": rain_frac,
                }
            )
            print(
                f"  {year} R{rnd:02d} {circuit:<16} sk={sk:<5} wet={wet_race!s:<5} raw={len(ldf):>4} "
                f"T={mean_track_temp:4.1f}C ({time.time()-t0:.0f}s)",
                flush=True,
            )

    laps_all = pd.concat(all_laps, ignore_index=True)
    races_all = pd.DataFrame(race_rows)
    pits_all = pd.concat(pit_rows, ignore_index=True) if pit_rows else pd.DataFrame()

    laps_all.to_parquet(RAW_DIR / "laps_2023_2026.parquet", index=False)
    races_all.to_csv(RAW_DIR / "races_2023_2026.csv", index=False)
    pits_all.to_csv(RAW_DIR / "pit_losses_2023_2026.csv", index=False)

    print(
        f"\nDone in {time.time()-t0:.1f}s: {len(races_all)} races, {len(laps_all):,} raw laps, "
        f"{len(pits_all):,} pit-loss obs.",
        flush=True,
    )


if __name__ == "__main__":
    fetch_all()
