"""Run configuration: config/default.yaml < config file (with inherit_from) < --set. See docs/options.md."""
import copy
import os
import subprocess
from pathlib import Path

import yaml

from util.utils import update_recursive

REPO = Path(__file__).resolve().parents[2]
DEFAULT = REPO / "config" / "default.yaml"


def _type_ok(value, default):
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, list):
        return isinstance(value, list) and all(_type_ok(v, default[0]) for v in value)
    return isinstance(value, type(default))


def _as_default(value, default):
    """1 is accepted where the default is 1.0, and becomes a float."""
    if isinstance(default, float):
        return float(value)
    if isinstance(default, list):
        return [_as_default(v, default[0]) for v in value]
    return value


def _merge_options(options, new, source, changes, defaults, path=""):
    if not isinstance(new, dict):
        raise SystemExit(f"{source}: Options{'.' + path if path else ''} must be a block of options, got {new!r}")
    for key, value in new.items():
        name = f"{path}.{key}" if path else str(key)
        if key not in defaults:
            known = ", ".join(defaults) or "none"
            raise SystemExit(f"{source}: unknown option '{name}'. Known here: {known}. All options: {DEFAULT}")
        if isinstance(defaults[key], dict):
            _merge_options(options[key], value, source, changes, defaults[key], name)
            continue
        if not _type_ok(value, defaults[key]):
            raise SystemExit(f"{source}: option '{name}' must be like {defaults[key]!r}, got {value!r} "
                             f"(note: YAML reads 1e-5 as text, write 1.0e-5)")
        options[key] = _as_default(value, defaults[key])
        if options[key] == defaults[key]:
            changes.pop(name, None)
        else:
            changes[name] = (options[key], source)


SECTIONS = ("Dataset", "Tracking", "Training", "opt_params", "Options", "inherit_from")


def _read(path):
    with open(path) as f:
        content = yaml.safe_load(f) or {}
    for key, value in content.items():
        if key not in SECTIONS:
            raise SystemExit(f"{path}: unknown section '{key}', known: {', '.join(SECTIONS)}")
        if key not in ("Options", "inherit_from") and not isinstance(value, dict):
            raise SystemExit(f"{path}: section '{key}' is empty or not a block")
    return content


def _chain(path, seen=()):
    """[(file, content)] from the base config to path, following inherit_from (relative to the file that names it)."""
    path = Path(path).resolve()
    if path in seen:
        raise SystemExit(f"inherit_from loop at {path}")
    content = _read(path)
    parent = content.pop("inherit_from", None)
    return (_chain(path.parent / parent, seen + (path,)) if parent else []) + [(path, content)]


def load_run_config(path, overrides=()):
    """Returns the merged config and {option: (value, source)} of everything that differs from default.yaml."""
    defaults = _read(DEFAULT)["Options"]
    cfg, options, changes = {}, copy.deepcopy(defaults), {}
    for file, content in _chain(path):
        if "Options" in content:
            _merge_options(options, content.pop("Options") or {}, file.name, changes, defaults)
        update_recursive(cfg, content)
    _merge_overrides(options, overrides, changes, defaults)
    _check_ranges(options)
    cfg["Options"] = options
    return cfg, changes


def apply_overrides(cfg, overrides):
    """--set on an already merged config, e.g. that of a recorded run."""
    cfg, defaults = copy.deepcopy(cfg), _read(DEFAULT)["Options"]
    options, changes = copy.deepcopy(defaults), {}
    _merge_options(options, cfg["Options"], "recorded run", changes, defaults)
    _merge_overrides(options, overrides, changes, defaults)
    _check_ranges(options)
    cfg["Options"] = options
    return cfg, changes


def _merge_overrides(options, overrides, changes, defaults):
    for item in overrides or ():
        name, sep, text = item.partition("=")
        if not sep:
            raise SystemExit(f"--set needs option=value, got '{item}'")
        try:
            new = yaml.safe_load(text)
        except yaml.YAMLError:
            raise SystemExit(f"--set {item}: '{text}' is not a valid value")
        for key in reversed(name.split(".")):
            new = {key: new}
        _merge_options(options, new, "--set", changes, defaults)


def _check_ranges(o):
    """Values that would break a run in a way that is hard to trace back."""
    def need(ok, text):
        if not ok:
            raise SystemExit(f"Options: {text}")
    need(o["global_ba"]["fixed_poses"] >= 2, "global_ba.fixed_poses must be at least 2, otherwise the scale of the map is free")
    for name in ("frontend_step_check", "global_step_check"):
        need(o[name]["residual_clip_px"] > 0, f"{name}.residual_clip_px must be above 0")
    front = o["frontend_step_check"]
    need(front["max_rejects"] >= 1, "frontend_step_check.max_rejects must be at least 1")
    need(front["fallback_keyframes"] >= 1, "frontend_step_check.fallback_keyframes must be at least 1")
    need(all(len(a) == 3 for a in o["global_step_check"]["retries"]), "global_step_check.retries needs [lm, ep, depth factor] per attempt")
    for name in ("frontend_ba", "global_ba"):
        need(o[name]["lm"] >= 0 and o[name]["ep"] >= 0, f"{name}.lm and {name}.ep must not be negative")
    need(o["global_ba"]["max_edge_rotation_deg"] > 0, "global_ba.max_edge_rotation_deg must be above 0")
    need(o["mapping"]["max_depth"] > 0, "mapping.max_depth must be above 0")
    need(o["pgba"]["max_candidates"] >= 1, "pgba.max_candidates must be at least 1")
    need(o["pose_prediction"]["max_gap_ratio"] > 0, "pose_prediction.max_gap_ratio must be above 0")
    need(1 <= o["view_dependent_color"]["sh_degree"] <= 3, "view_dependent_color.sh_degree must be 1, 2 or 3")
    need(o["long_refinement"]["steps_per_kf"] >= 1 and o["long_refinement"]["pose_steps"] >= 0,
         "long_refinement needs steps_per_kf >= 1 and pose_steps >= 0")
    need(0 < o["robust_loss"]["delta_px"] < float("inf"), "robust_loss.delta_px must be above 0 and finite")


def print_options(cfg, changes):
    on = [k for k, v in cfg["Options"].items() if isinstance(v, dict) and v.get("enabled")]
    print(f"[options] enabled: {', '.join(on) or 'none'}", flush=True)
    for name, (value, source) in changes.items():
        print(f"[options] {name} = {value}   ({source})", flush=True)


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_settings(args, cfg, changes):
    """<output>/run_settings.yaml: arguments, seed, code version and the complete merged config of this run."""
    status = _git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    out = {"args": {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, list, type(None)))},
           "seed": int(os.environ.get("SEED", "0")),
           "git": {"commit": _git("rev-parse", "HEAD"), "version": _git("describe", "--tags", "--always"),
                   "uncommitted_changes": None if status is None else status.splitlines()},
           "options_changed": {k: {"value": v, "source": s} for k, (v, s) in changes.items()},
           "config": copy.deepcopy(cfg)}
    with open(Path(args.output) / "run_settings.yaml", "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)
