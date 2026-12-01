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
- **Unknown names and wrong types stop the run.** Write `1.0e-5`, because YAML reads `1e-5` as text.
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

- **Global BA rotation limit.** Keyframe pairs rotated by more than 150° should get no global BA edge. The limit had no effect before, because it was written to a copy of the distances. The number is `global_ba.max_edge_rotation_deg`. The number of first keyframes whose poses stay fixed in global BA is now `global_ba.fixed_poses` (10, as before).
- **3DGS keyframes without depth.** A new keyframe with no depth between 0 and `mapping.max_depth` (100 map units, as before) crashed the map. It is now skipped, and refined poses are written back by timestamp, so a skipped keyframe keeps its tracked pose.
- **Depth prior scale follows its keyframe.** When a keyframe is removed or inserted, all its data moved to the new slot except `dscales`, the scale of its depth prior. A kept keyframe then started from the scale of the removed one.
- **Loop closure (PGBA), only with `Tracking.pgba.active: true`.** Stored relative-pose constraints now follow keyframe removal. Loop candidates are passed as frame ids, so they cannot point to the wrong keyframe after a removal. The relative pose of a constraint takes one Gauss-Newton step from pixels inside the image, where the same step was repeated four times before. Constraints that are not finite are dropped, and solve steps that fail or are not finite are undone.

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

`output.record_3dgs: true` stores everything the map receives in `<output>/gs_record` (several GB for long sequences). `scripts/gs_replay.py` then trains the map again without tracking, which makes it fast to compare mapping options on exactly the same poses and depths. Repeat replays before trusting small differences, they are not bit-identical.

## Depth export

`output.export_depths: true` writes the keyframe depth maps next to the rendered ones, named by frame index. All are 16-bit PNG with depth = value / 6553.5 in map units, so depths above 10 are cut off.

| Folder | Depth |
|---|---|
| `renders/depth_prior` | Omnidata prior, aligned with the estimated scales |
| `renders/depth_frontend` | at the end of tracking, before global BA |
| `renders/depth_ba` | after global BA, before 3DGS refinement |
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

**Evidence:** Failed runs fell from 16 to 8 of 84 on LiFMCR. From hi-slam-lf `47844af`.
