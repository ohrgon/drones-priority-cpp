# Waypoint flight records (Sections 4.6 and 5.4, Figure 2, Table 3, Tables S16 and S17)

Twelve DJI Matrice 4E flight records from 6 October 2026, the day on which the nine routes of
Table 3 were flown: the four final methods (Strict, Relaxed, BCD, WLG; Refined routes) on one
selected Synthetic Test map and one selected OSM-derived Test map, plus the Synthetic Relaxed-Raw
auxiliary route. All waypoint flights used a start-point altitude of 140 m, a waypoint speed command
of 14.2 m/s and a 16 m grid spacing. The test site is in Seoul, Republic of Korea, and is not the
area from which the OSM-derived maps were built.

| Name in these files | Test map |
|---|---|
| `priority_map2` (Synthetic) | `syn50_test_perlin_patch_tier1_004_active25x42` (152 mandatory cells) |
| `map_02165` (OSM-derived) | `map_02165_50x50_active33x39_cell17.00` (986 mandatory cells) |

The flown routes are the stored seed-42 routes of these two maps in `results/route_export/`; the
planned waypoints coincide with the corners of the stored routes (checked by
`scripts/tables/flight.py`). Rows of the grid increase northward and columns eastward.

## Coordinate frame

Positions are given in a **local east–north frame in metres**, not as latitude/longitude. The origin
is the home point recorded in flight `2026-10-06_12-48-35` (the flight of Figure 2a); the home points
of the other flights lie within 8 m of it (`flights_index.csv`, `home_east_m` / `home_north_m`).
The transform is the equirectangular approximation about the origin latitude φ₀:

```
east_m  = (lon − lon₀) · (111412.84·cos φ₀ − 93.5·cos 3φ₀ + 0.118·cos 5φ₀)
north_m = (lat − lat₀) · (111132.92 − 559.82·cos 2φ₀ + 1.175·cos 4φ₀)
```

Over the ≤ 1 km extent of the flights the distortion is below 1 cm, so distances, headings and the
path-correspondence RMS of Equation (S9) can be computed directly in this frame. The origin
coordinates are not published; they can be obtained from the corresponding author for a re-flight.

## Files

| Path | Description |
|---|---|
| `records_local/<date>_<HH-MM-SS>_aircraft_local.csv` | The complete DJI flight-record export (62 columns, 10 Hz) with the four coordinate columns replaced: `OSD.latitude/longitude` → `OSD.east_m/north_m`, `HOME.latitude/longitude` → `HOME.east_m/north_m`. All other cells are exactly as exported; units are imperial as stated in the headers (ft, mph, °F). |
| `trajectories_si_local/<date>_<HH-MM-SS>.csv` | SI subset for analysis: `fly_time_s`, UTC date/time, `east_m`, `north_m`, `height_m` (above take-off), `altitude_m`, horizontal and x/y/z speeds in m/s, yaw, flight-controller state, flight action, GNSS satellite count. |
| `route_binding.csv` | The route-binding file referred to in Note S13: every flown execution interval (S01–S19) with its record, its `OSD.flyTime [s]` interval and duration, its `status` (`complete`: analyzed in Table 3; `repeat`: an additional complete execution of a Synthetic route; `incomplete`: the manually interrupted repetition), whether it enters Table 3 (`in_table_3`) and the route duration `T_exec_s`. |
| `routes/<domain>_<method>_<variant>_<runs>.csv` | The recorded samples of the nine routes of Table 3, cut from the records by `route_binding.csv`. For the OSM routes, which span two or three records, the execution intervals are concatenated with a `segment` number and a cumulative `route_time_s`. The repeated executions (S03, S04, S06, S09) and the interrupted one (S02) remain inside the full records and are not cut out separately. |
| `planned_routes/<domain>_<method>_<variant>.csv` | The planned waypoint routes of the nine rows of Table 3, as uploaded to the aircraft (DJI WPML missions) and converted to the same local frame: waypoint index, `east_m`, `north_m`, execute height, waypoint speed, turn mode and heading mode. `planned_routes_index.csv` lists per route the number of waypoints, the WPML distance and duration estimates, the mission speed (14.213 m/s), height mode (relative to start point, 140 m), finish action and the take-off reference point in the local frame. The KMZ files themselves are not published because they carry absolute coordinates. For Strict, BCD and WLG the Raw and Refined waypoint lists are identical (connection refinement changes nothing on these routes), so only the Refined routes are kept; for Relaxed the Raw and Refined routes differ and both were flown on the Synthetic map. |
| `flights_index.csv` | One row per record: start time (KST from the file name; the export's own time stamps are UTC), samples and interval, total fly time, time in `Waypoints` mode, maximum height, home-point offset, and the execution intervals it contains. |

File names carry the local start time (KST, UTC+9). The `CUSTOM.date/updateTime [local]` columns
of the export are UTC despite their label.

## Flight-app messages (`APP.tip`, `APP.warning`)

The columns `APP.tip` and `APP.warning` of the records in `records_local/` hold the operational
messages of the flight app, as exported. Some of these messages are in Korean; the others (for
example `Flight mode changed to Waypoints.`, `Data Recorder File Index is 330.` and
`Downlink Lost.`) are in English in the export. A cell can hold several messages one after another,
with Korean and English mixed. No other column of the records contains Korean text, and no script
in this repository reads the two columns.

The table lists every Korean message that occurs in the twelve records. The English column is a
translation of the Korean text prepared for this repository; it is not the wording of the app's
English interface. "Rows" is the number of rows, out of the 151,240 rows of the twelve records,
whose cell contains the message.

| Column | Korean text in the records | English translation | Rows |
|---|---|---|---|
| `APP.tip` | `고도 제한 구역(500m)에서 비행 중. 비행 시 주의해주세요.` | Flying in an altitude-restricted zone (500 m). Please fly with caution. | 13 |
| `APP.tip` | `홈포인트 기록됨. RTH 고도: 140.0 m.` | Home point recorded. RTH altitude: 140.0 m. | 9 |
| `APP.tip` | `홈포인트 기록됨. RTH 고도: 100.0 m.` | Home point recorded. RTH altitude: 100.0 m. | 1 |
| `APP.tip` | `짐벌 1 피치 축 엔드포인트 도달.` | Gimbal 1 pitch axis end point reached. | 5 |
| `APP.tip` | `수동으로 비행경로 임무 일시 정지됨.` | Flight route mission paused manually. | 3 |
| `APP.warning` | `4K 동영상 녹화 불가. 메모리 카드 속도 느림.` | 4K video recording not possible. Memory card speed is slow. | 3,124 |
| `APP.warning` | `조종기 연결 끊김. 안테나를 조정하세요.` | Remote controller disconnected. Adjust the antennas. | 106 |
| `APP.warning` | `조종기 신호 약함. 안테나 조정 필요.` | Remote controller signal weak. Antenna adjustment required. | 89 |
| `APP.warning` | `이미지 전송 신호 약함. 안테나를 조정하고 주의하여 비행하세요.` | Image transmission signal weak. Adjust the antennas and fly with caution. | 6 |
| `APP.warning` | `이미지 전송 신호 약함. 안테나 조정 필요.` | Image transmission signal weak. Antenna adjustment required. | 4 |
| `APP.warning` | `안테나 조정 필요.` (without the sentence before it; one cell) | Antenna adjustment required. | 1 |

RTH stands for return to home.

## Recomputing the flight tables

```bash
python scripts/reproduce.py --table "Table 3" --table "Table S16" --table "Table S17"
python scripts/figure_data.py --figure "Figure 2"
```

`scripts/tables/flight.py` computes the following quantities for the 13 complete executions (the nine
of Table 3 and the four repeated executions).

- **Measured duration** *T*exec (Equation (S8)): the span of the `OSD.flyTime [s]` interval of each
  execution interval in `route_binding.csv`, summed over the intervals of a route. An interval starts
  at the first sample at which the horizontal speed reaches 1 m/s from rest and ends at the first
  sample at which the aircraft is within 1 m of the final waypoint and the horizontal speed drops to
  or below 1 m/s; for the OSM routes an intermediate interval ends at the interruption of waypoint
  execution. Turns and decelerations are included; take-off, climb, approach, waiting, return and
  landing are excluded.
- **Simulated duration** *T*sim and the relative duration error of Equation (18): the completion time of the stored
  route under the two-constant move-time model and, in Table S16, under the four-class model of
  Note S11 (`scripts/tables/move_time.py`).
- **Path-correspondence RMS** (Equation (S9)): the root mean square, over all recorded position
  samples of the route, of the minimum 2-D distance from the sample to the segments of the planned
  waypoint polyline. Records and planned routes share one local frame, so no transform is needed.
- **Cell visits and logged weighted first-visit latency** (Table S17): a mandatory cell is visited
  when at least one recorded position lies within it; its first-visit time is the time of the sample
  closest to the cell center during the first passage, with time accumulated over the execution
  intervals of a route. The grid is placed in the local frame by a least-squares fit of the planned
  waypoints to the corners of the stored routes.

The relative errors of Tables 3 and S16 are computed from the simulated duration rounded to 0.01 s,
as printed in the tables.

## Privacy and licensing

The export contains no serial numbers, account identifiers or personal data; `APP.tip` and
`APP.warning` hold the flight app's operational messages (partly in Korean; English translations
are listed above). Absolute positions were removed as described above. The records are released
under CC BY 4.0 (see `../../LICENSE-DATA`).
