# Preliminary sorties (Section 4.4, Note S11, Tables S16 and S18–S20)

Derived tables from the flight logs of the four preliminary DJI Matrice 4E sorties described in
Note S11. The sorties were flown separately from the evaluation flights of `../flight_logs/`, on a
16 m grid at a flight altitude of 70 m, along a route planned by the PPO policy of the authors'
earlier study and along zigzag, expanding-square and nearest-neighbor routes. Only quantities that
carry no absolute position are published: grid indices, directions, durations and speeds. The raw
logs are not part of this repository.

| File | Contents |
|---|---|
| `cell_intervals/<sortie>.csv.gz` | One row per position sample of the waypoint-mission interval of a sortie: `fly_time_s`, the 16 m grid cell to which the sample was assigned (`grid_row`, `grid_col`), the time to the next sample (`interval_s`), the speed over that interval from the recorded positions (`gps_speed_mps`) and whether the cell was classified as heading-changing (`heading_changing_cell`: the summed absolute yaw change of the samples of the cell exceeds 20°). |
| `moves.csv` | The 2,296 grid moves of the four sorties: `sortie`, `run` (an unbroken sequence of moves between adjacent grid points), `move` (position in the run), `direction` (N, E, S or W) and `duration_s`. A move is delimited by the times at which the aircraft passed closest to successive grid points of the route (within 5 m). |

Sortie names: `ppo`, `zigzag`, `expanding_square`, `nearest_neighbor`.

## The two move times of Equation (2)

The two move times used for training and for every evaluation were fixed before the experiments from
the `ppo` sortie alone. For each class of cells, the distance summed over the samples
(`gps_speed_mps × interval_s`) is divided by the summed time:

| Cells of the `ppo` sortie | Distance (m) | Time (s) | Cells | Speed (m/s) |
|---|---|---|---|---|
| Without heading change | 3,311 | 288.9 | 208 | 11.462 |
| Heading-changing | 3,617 | 637.9 | 212 | 5.670 |

so that *t*s = 16/11.462 s and *t*r = 16/5.670 s. `calibration_totals(('ppo',))` in
`scripts/tables/move_time.py` returns these sums.

## Move-level analysis of the four sorties

The first move of each of the six runs has no preceding heading and is not classified, which leaves
the 2,290 moves of Note S11 and Table S18. `scripts/tables/move_time.py` classifies each move
(heading-changing or not, reversal, whether the next or the preceding move changes heading) and takes
the class means, rounded to 0.001 s, as the move times of the fitted variants: the four-class model
(1.191, 2.211, 2.418 and 3.066 s) and the variants M2, M2a, M4a and M6 of Tables S18–S20. Variant
M2p applies the calculation of the previous section to the samples of all four sorties
(1.253 and 2.780 s). None of these variants was used for planning or training.

```bash
python scripts/reproduce.py --table "Table S18" --table "Table S19" --table "Table S20"
```

The data are released under CC BY 4.0 (see `../../LICENSE-DATA`).
