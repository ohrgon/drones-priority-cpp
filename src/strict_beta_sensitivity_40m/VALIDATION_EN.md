# Validation record and scope

> English translation of [`VALIDATION.md`](VALIDATION.md), added in version 1.2.0 of the repository. The Korean file is the record that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The record was written when the package was prepared for execution on the original server, so its statements about what had or had not been checked or run describe that time.

## Local checks performed

- 17 unit and integration tests passed with the original NumPy environment code (`validation/local_tests.log`).
- Preservation of first-visit order and arrival headings, non-increase of time, preservation of failed routes, preservation of the content and modification time of the originals.
- Checked that, when post-processing is interrupted right after Raw is stored, the original Raw is reused on resumption and inference is not repeated.
- Checked that connection refinement is not repeated when resuming completed routes, and that a damaged cache is rejected rather than ignored as a miss.
- Confirmed, in actual separate CPU processes for the three β, reuse of stored Raw → execution of connection refinement (test maps, no model inference).
- Checked the common-success set of the three β, the failure denominators, the PARTIAL marking and the ZIP CRC.
- Verified the IDs, hashes, initial conditions, timesteps, costs and performance values of the uploaded actual Strict β=0, 40M Validation180 CSV.
- Confirmed byte identity of the original `run_strict_50m.py` and of the common refinement engine.
- Additionally performed a location-discovery check that uses the actual uploaded plan/registry/manifest. This check is a **metadata connection check**: the content hash of the model files is replaced in the test only, and temporary files for existence checks are used for the map files. It is not counted as a check of inference with actual weights.

## Not performed

- The three 40M checkpoints of the user's actual server were not loaded in this container.
- The full route inference and connection refinement of the actual Validation180 × three β have not yet been performed with this package.
- New training, Test/OSM evaluation, recovery of COST1 routes and modification of the whole paper document are outside the scope of this package.

The source and the already reported Raw values are based on the raw data; Refined results that have not yet been run are neither generated nor predicted.
