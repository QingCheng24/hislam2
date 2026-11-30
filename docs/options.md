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
