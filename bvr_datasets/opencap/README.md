# opencap — OpenCap LabValidation

OpenCap LabValidation (Uhlrich et al., PLOS Comp Biol 2023): 10 subjects x 17 trials, five static iPhones (720x1280 portrait,
60 fps), Vicon markers (100 Hz) and two floor force plates (2000 Hz). We import camera `Cam1`.

- **Where:** raw `<data root>/LabValidation_withVideos/subject*/` (`bvr_datasets/paths.py: LABVALIDATION`; where to get it:
  `docs/datasets.md`); imported
  `LabValidation_withVideos/processed/<clip>/{video.mp4, forces.npz, markers.npz, meta.json}`, and `sync.json` where
  `sync_opencap.py` measured the clip; the stored runs in
  `processed/out/<clip>/` (`human_optim/` on 12 clips; `human_optim_floorplane/` on 161 is of a recipe this code no longer has).
- **Import:** `uv run python bvr_datasets/opencap/import_opencap.py [--subjects 2,3,4 --trials … --camera Cam1 --skip-existing]`
  (the defaults are 12 clips; every clip with a video: `--subjects 2,3,4,5,7,8,9,10,11 --trials all`). The shipped
  "synced" videos miss the mocap by up to 44 frames, so the importer resamples the plates and markers at each clip's
  measured video-to-mocap offset: the clip's own `sync.json` if it has one, else its entry in `sync_offsets.toml`, which
  holds all 161 Cam1 clips and says in its header how they were measured. A clip in neither stops the import. To
  measure your own offsets, run the clips through the recipe below; then `sync_opencap.py --save-dir <run> [--clips …]
  --joints` measures each clip's offset from the run's kindyn joints (without `--joints`, from its keypoints, which
  land up to 30 frames off on side-view walking) → `sync.json`, and `import_opencap.py --resample-only` re-reads the
  plates at the measured times. The table and the stored `sync.json` hold the same offsets, measured against the
  joints of `human_optim_floorplane`.
- **Videos:** a run reads a folder of links `<clip>.mp4`:
  `mkdir -p <videos> && for c in <data root>/LabValidation_withVideos/processed/*/; do [ -f "${c}video.mp4" ] && ln -s "${c}video.mp4" "<videos>/$(basename $c).mp4"; done`
- **Run:** the force-rig recipe of `bvr_datasets/peter/` with `configs/opencap.toml` (the peter delta, `[vggt].max_frames`
  above the longest trial): `scripts/pipeline.py`, then `python -m bvr_datasets.peter.chain` (see its README);
  `sensor_forces.py --save-dir <run>` rotates the plates into our world → `<run>/<clip>/human_optim/sensor_forces.npz`.
- **Score:** `export_opencap_mot.py --save-dir <run>` folds our foot forces into the plates' triple (force, centre of pressure,
  free moment; `plates.py`) → `human_optim/estimated_forces.npz` + OpenSim `.mot`; `compare_opencap_plates.py --save-dir <run>
  [--clips <list>]` scores it with the published GRF protocol (→ `<run>/_plates/summary.md`) and sets apart the clips
  whose `sync.json` says `uncertain`, a flag the table does not carry; `compare_opencap_forces.py
  --save-dir <run>` compares per-foot newtons (→ `<run>/_compare/`). Both write into the run root: never point them at a
  root inside `data/` you do not own. To score the stored runs, link their clips into a root of your own:
  `mkdir -p <links> && for c in <data root>/LabValidation_withVideos/processed/out/subject*/; do mkdir -p "<links>/$(basename $c)" && ln -s "${c}human_optim_floorplane" "<links>/$(basename $c)/human_optim"; done`.
- **Tests:** `tests/test_opencap_forces.py`.
