# Options

All options and their default values are in [config/default.yaml](../config/default.yaml). Dataset configs inherit that file automatically, so they list only what they change.

## How to set an option

In a dataset config:

```yaml
Options:
  output:
    pose_plots: true
```

For one run, with any number of `name=value` pairs:

```bash
python demo.py ... --set output.pose_plots=true output.save_full_tracker_trajectory=true
```

- **Priority:** `config/default.yaml`, then the dataset config, then `--set`. The last one wins.
- **Ablation configs:** a config can start with `inherit_from: replica_config.yaml` and list only its differences. The path is relative to the file that contains it.
- **Lists are replaced as a whole**, blocks are merged key by key.
- **Unknown option names, unknown sections and wrong types stop the run.** Names inside `Dataset`, `Tracking`, `Training` and `opt_params` are not checked. Write `1.0e-5`, because YAML reads `1e-5` as text.
- **`--set` changes only `Options`.** Values in `Dataset`, `Tracking`, `Training` and `opt_params` are changed in the dataset config.

## What a run records

Every run prints its enabled options and every value that differs from `default.yaml`, with its source. It also writes `run_settings.yaml` to the output folder: the command-line arguments, the seed, the git commit, uncommitted files and the complete merged config. State this commit or tag when you report numbers.

## Trajectory files

All files are TUM format, camera-to-world. Comparing them shows which stage causes an error.

| File | Frames | Stage | Option |
|---|---|---|---|
| `traj_kf_frontend.txt` | keyframes | before global BA, including the keyframes inserted at the end of the sequence | `output.save_stage_trajectories` (on) |
| `traj_kf_tracker.txt` | keyframes | after global BA, before 3DGS refinement | `output.save_stage_trajectories` (on) |
| `traj_full_tracker.txt` | all | after global BA, before 3DGS refinement | `output.save_full_tracker_trajectory` (off, needs an extra pass over all frames) |
| `traj_kf.txt`, `traj_full.txt` | keyframes, all | final result | always |

## Pose evaluation

`demo.py --gt <TUM file>` scores every trajectory file of the run at the end, and `scripts/eval_pose.py --output <run> --gt <TUM file> [--plots]` does the same for a finished run. Both print the table and write `results.txt` (rendering and pose metrics) and `pose_eval/summary.json`. With `output.pose_plots: true` (or `--plots`) they also draw the trajectory and the errors over time.

The errors are RMSE over all associated poses, without removing outliers. Report **Sim3** for monocular runs. SE3 errors include the scale error, and the initial scale of a monocular map is arbitrary. The translation unit is that of the ground truth. Frames are matched by timestamp, with at most 0.01 difference.

## Fixes that are always on

They have no switch. The old behaviour is in the tag `v1.0-baseline`.

- **Global BA rotation limit.** Distant keyframe pairs rotated by more than 150° should get no global BA edge. The limit had no effect before, because it was written to a copy of the distances. The number is `global_ba.max_edge_rotation_deg`, compared with the norm of the Euler angles. Neighbours within `backend_radius` always get an edge. The number of first keyframes whose poses stay fixed in global BA is now `global_ba.fixed_poses` (10, as before).
- **3DGS keyframes without depth.** A new keyframe with fewer than `pcd_downsample` pixels between depth 0 and `mapping.max_depth` (100 map units, as before) gave an empty point cloud and crashed the map. It is now skipped, and refined poses are written back by timestamp, so a skipped keyframe keeps its tracked pose.
- **Depth prior scale follows its keyframe.** When a keyframe is removed or inserted, all its data moved to the new slot except `dscales`, the scale of its depth prior. A kept keyframe then started from the scale of the removed one.
- **Loop closure (PGBA), only with `Tracking.pgba.active: true`.** Stored relative-pose constraints now follow keyframe removal. Loop candidates are passed as frame ids, which protects them from slot changes. The relative pose of a constraint takes one Gauss-Newton step from pixels inside the image, where the same step was repeated four times before. Constraints that are not finite are dropped, and solve steps that fail or are not finite are undone. The thresholds are in `pgba`.

## Debug logs

All off by default. They only read state, so results stay the same, but some are slow. Files are in `<output>/debug`.

| Option | Output | Use it to find |
|---|---|---|
| `debug.ba_log` | `ba.csv`, one row per BA call | calls that moved no pose or had non-finite inputs |
| `debug.edge_log` | `edges.csv`, one row per edge of each frontend BA (large) | edges with large residuals before and after BA, old (inactive) against active ones |
| `debug.global_ba_log` | `global_ba_edges.csv`, `global_ba_poses_<steps>.npy`, scale change per step in the console | what global BA changed and which edges disagree |
| `debug.pgba_log` | console | sizes of constraints, loop edges and solve steps of a loop closure |
| `debug.gaussian_count_log` | console | growth and pruning of the map |

The numbers `large_residual_px`, `confident_weight` and `loop_min_gap` only set the statistics of these logs.

## Record and replay 3DGS

`output.record_3dgs: true` stores everything the map receives in `<output>/gs_record` (can be several GB). `scripts/gs_replay.py` then trains the map again without tracking, which makes it fast to compare mapping options on exactly the same poses and depths. Repeat replays before trusting small differences, they are not bit-identical. Tracking options have no effect in a replay, and depth L1 is not computed.

## Depth export

`output.export_depths: true` writes the keyframe depth maps next to the rendered ones, named by frame index. All are 16-bit PNG with depth = value / 6553.5 in map units, so depths above 10 are cut off.

| Folder | Depth |
|---|---|
| `renders/depth_prior` | Omnidata prior, aligned with the estimated scales |
| `renders/depth_frontend` | at the end of tracking, before global BA |
| `renders/depth_ba` | after global BA, before 3DGS refinement. As in the original code, depth is upsampled before each solve, so it lacks the last BA step. It includes the keyframes inserted at the end, the two folders above do not |
| `renders/depth_after_opt` | rendered from the final map (always written) |

# Optional features

All are off by default. The evidence comes from light-field sequences (LiFMCR), where they were developed. None has been evaluated on monocular benchmarks yet, so compare with and without before relying on one.

| Option | Stage | What it does |
|---|---|---|
| [`robust_loss`](#robust_loss) | frontend BA | down-weights old edges that disagree with the current poses |
| [`frontend_step_check`](#frontend_step_check) | frontend BA | undoes BA steps that raise the residual |
| [`global_step_check`](#global_step_check) | global BA | undoes and retries failed or harmful steps |
| [`pose_prediction`](#pose_prediction) | frontend | starts new keyframes from a constant-velocity prediction |
| [`view_dependent_color`](#view_dependent_color) | 3DGS refinement | lets the colour depend on the viewing direction |
| [`long_refinement`](#long_refinement) | 3DGS refinement | refines longer, with poses frozen after a while |

## robust_loss

**What it does:** Before each frontend BA, the stored (inactive) edges get a Huber weight. Pixels whose reprojection residual is above `delta_px` are multiplied by `delta_px / residual`. Active edges are unchanged, because the network predicts them again in every update.

**When to use it:** Tracking jumps or drifts after a blurred or blank stretch, when old edges pull the poses the wrong way.

**Parameters:** `delta_px` (0.3, pixels at 1/8 resolution, above 0). Smaller values down-weight more pixels.

**Cost and interactions:** One extra reprojection per BA call. `frontend_step_check` measures its residual with these weights.

**Evidence:** Failed runs fell from 16 to 8 of 84 on LiFMCR.

## frontend_step_check

**What it does:** After each frontend BA, the weighted reprojection residual of its edges is compared with the value before, over the pixels that were valid before. If it rose too much or a value is not finite, poses, depths and depth prior scales are restored, and the step is repeated with more and more damping. If every attempt is undone, nothing changes in that call.

**When to use it:** Tracking suddenly breaks at one point of the sequence.

**Parameters:** A step is undone when the residual rises above `max_ratio` (1.5) times the value before and by more than `min_increase_px` (0.2 px at 1/8 resolution). `residual_clip_px` (64) limits the influence of single pixels. `retry_lm` (1, 10, 100) and `retry_ep` (0.1) damp the pose step of the retries, `depth_damping` (1.0) times lm damps their depth step. After `max_rejects` (3) calls in a row with every attempt undone, one call runs unchecked and moves only the newest `fallback_keyframes` (2), so that tracking cannot freeze.

**Cost and interactions:** Two extra reprojections per BA call, more when a step is retried. The limits were tuned on LiFMCR. Console lines start with `[stepcheck]`.

**Evidence:** With `global_step_check` on 29 LiFMCR sequences: mean Sim3 error 8.45 to 5.17 mm, failed runs 9 to 6. Easy sequences did not change.

## global_step_check

**What it does:** A global BA step that moves no pose (the solver failed) or raises the weighted residual is undone and retried with the entries of `retries`. If every attempt fails, the step changes nothing, except that the depths of a normal step that moved no pose are kept, as without the option.

**When to use it:** The trajectory is worse after global BA than before. Compare `traj_kf_frontend.txt` with `traj_kf_tracker.txt`.

**Parameters:** `max_ratio` (1.1), `min_increase_px` (0.02) and `residual_clip_px` (64) as in `frontend_step_check`. `retries` lists the retries as `[lm, ep, factor on the depth damping]`. The normal step uses `global_ba.lm` and `global_ba.ep`.

**Cost and interactions:** Two extra reprojections of all edges per step, and a copy of all poses and depths. Every attempt is printed with `[gbastep]`.

**Evidence:** See `frontend_step_check`.

## pose_prediction

**What it does:** A new keyframe starts at the pose predicted from the motion between the two previous keyframes, scaled by the ratio of the frame gaps. Without it, a new keyframe starts at the previous keyframe's pose.

**When to use it:** Fast camera motion.

**Parameters:** `max_gap_ratio` (3.0) limits the scaling, so that a long gap after a short one cannot extrapolate too far.

**Cost and interactions:** None worth noting. It changes which edges the frontend selects for the new keyframe, because they depend on its pose.

**Evidence:** Part of the final system on LiFMCR, no isolated gain measured.

## view_dependent_color

**What it does:** Every Gaussian gets spherical harmonics coefficients, so its colour can depend on the viewing direction. They are optimised only in the final refinement. Without it, the colour is the same from all directions.

**When to use it:** Rendering quality matters and the scene has reflections or highlights. Poses and tracking are not affected before the refinement.

**Parameters:** `sh_degree` (3, from 1 to 3). Degree 3 stores 45 more values per Gaussian.

**Cost and interactions:** More GPU memory and a larger `3dgs_final.ply`. Do not compare rendering numbers of runs with and without it as if they were the same method.

**Evidence:** +1.1 to +1.3 dB held-out PSNR on two LiFMCR sequences, poses unchanged.

## long_refinement

**What it does:** The final refinement runs `steps_per_kf` times the number of keyframes, but never fewer steps than `opt_params.position_lr_max_steps` of the dataset config. Keyframe poses are optimised only in the first `pose_steps` steps. With `Training.compensate_exposure`, exposure is optimised throughout. The weight of the normal loss still halves after 7000 steps, whatever the length.

**When to use it:** Best rendering quality, when time is less important.

**Parameters:** `steps_per_kf` (400). `pose_steps` (15000). A long refinement without frozen poses lost several dB, because the keyframe poses kept drifting, so do not raise `pose_steps` far above the default.

**Cost and interactions:** The Replica config refines for only 2000 steps, so 400 steps per keyframe is many times slower there. Use [record and replay](#record-and-replay-3dgs) to try values without tracking again.

**Evidence:** +0.6 to +0.9 dB held-out PSNR on top of `view_dependent_color`, in replays of two LiFMCR sequences, not confirmed in a full SLAM run.

# Scripts

| Script | What it does |
|---|---|
| `scripts/eval_pose.py` | scores the trajectories of a run, see [Pose evaluation](#pose-evaluation) |
| `scripts/gs_replay.py` | trains the map of a recorded run again, see [Record and replay 3DGS](#record-and-replay-3dgs) |
| `scripts/render_flythrough.py` | `--run <run>` renders a smooth video of the final map along the trajectory, `<run>/flythrough.mp4`. `--hz` is the frame rate of the sequence (default 30), `--speed 1` is real time. It counts one pose per frame. Needs `pip install imageio-ffmpeg` |

# Tests

Smoke test on Replica office0 (2000 frames), seed 0, one RTX 3090, 1 December 2026. It checks that the code runs and that the defaults do not change the results. It is not a benchmark: only one scene was used, and no option was tested alone.

The extensions were built from the recorded submodule commits with PyTorch 2.1.2 and CUDA 11.8. All runs used `SEED=0`, the environment variables of `run.sh`, and:

```bash
python demo.py --imagedir data/Replica/office0/colors --gtdepthdir data/Replica/office0/depths \
  --calib calib/replica.txt --config config/replica_config.yaml \
  --gt data/Replica/office0/traj_tum.txt --output outputs/smoke/<run>
```

## Test cases

| Run | Commit | Difference to the command above | Purpose |
|---|---|---|---|
| `base` | `v1.0-baseline` | no `--gt`, scored afterwards | reference and run-to-run spread, two identical runs |
| `new_tools` | `d4b276c` | none | config and evaluation must not change results |
| `new_postA` | `58a2923` | none | effect of the always-on fixes |
| `new_default` | `ae12c65` | none | options must do nothing when off |
| `fix_default` | `56f2270` | none | the same, after the review fixes |
| `fix_all_on` | `56f2270` | `--config config/smoke_all.yaml` (below), without `PYTORCH_CUDA_ALLOC_CONF` | all options, outputs, logs and PGBA run together |
| `fix_forced` | `56f2270` | `--length 600` and limits that reject nearly every step (below) | undo, retry and fallback of both step checks |
| `fix_replay` | `56f2270` | `scripts/gs_replay.py --run outputs/smoke/fix_all_on` | record and replay |
| fly-through | `56f2270` | `scripts/render_flythrough.py --run outputs/smoke/fix_all_on` | video |

`config/smoke_all.yaml` is not part of the repository. Its refinement settings are small to keep the test short:

```yaml
inherit_from: replica_config.yaml
Tracking:
  pgba: {active: true}
Options:
  robust_loss: {enabled: true}
  frontend_step_check: {enabled: true}
  global_step_check: {enabled: true}
  pose_prediction: {enabled: true}
  view_dependent_color: {enabled: true}
  long_refinement: {enabled: true, steps_per_kf: 30, pose_steps: 1500}
  output: {save_full_tracker_trajectory: true, pose_plots: true, export_depths: true, record_3dgs: true}
  debug: {ba_log: true, edge_log: true, global_ba_log: true, pgba_log: true, gaussian_count_log: true}
```

Options of `fix_forced`:

```bash
--length 600 --set frontend_step_check.enabled=true frontend_step_check.max_ratio=0.9 frontend_step_check.min_increase_px=-1000 \
  global_step_check.enabled=true global_step_check.max_ratio=0.5 global_step_check.min_increase_px=-1000
```

## Results

Translation RMSE in mm after Sim3 alignment, over all associated poses. Before and after global BA are keyframes, final is all frames. PSNR is over the evaluated frames (every 5th frame, keyframes and the last frame). `-` means not saved or not applicable.

| Run | Before global BA | After global BA | Final | PSNR (dB) |
|---|---|---|---|---|
| `base` | - | - | 2.29 | 42.18 |
| `new_tools` | 10.15 | 2.32 | 2.30 | 42.20 |
| `new_postA` | 10.18 | 2.32 | 2.29 | 42.21 |
| `new_default` | 10.15 | 2.32 | 2.29 | 42.21 |
| `fix_default` | 10.16 | 2.32 | 2.29 | 42.21 |
| `fix_all_on` | 3.31 | 2.31 | 2.25 | 42.57 |
| `fix_replay` | - | - | 2.25 | 42.62 |

- **All runs finished without errors.** Run times are not listed, because two or three runs shared the GPU.
- **Defaults do not change the results.** All default runs are within the spread of the two baseline runs.
- **The always-on fixes show no gain on this scene.** The rotation limit removed 26 of 1301 candidate edges in the first global BA call and 25 of 1304 in the second.
- **`fix_all_on` is not evidence for any single option.** Everything was switched on at once, in one run. The step checks rejected no step in it.
- **`fix_forced`:** 844 frontend attempts and 60 global BA attempts were undone, and 30 frontend calls ran unchecked as intended. With every global BA step undone, the keyframe poses before and after global BA are identical. Its errors are not listed, because the run is degraded on purpose and covers only 600 frames.
- **Fly-through:** 2000 frames, 66.7 s.

## Not covered

- Code paths that never ran: a retry that is kept, the guards against non-finite values, the skip of keyframes with too little depth, the undo of failed PGBA steps, and the viewers (`--gsvis`, `--droidvis`).
- Data that was not used: other Replica scenes, ScanNet, EuRoC and own recordings.
- The effect of each option alone.
