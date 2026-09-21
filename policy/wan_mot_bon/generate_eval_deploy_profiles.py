"""Generate per-pairing `deploy_eval_<pairing>.yml` profiles for a best-of-N eval grid.

Reads a JSON pairing table (a list of entries, one per flow/value checkpoint pairing to evaluate)
and, for each entry, writes a deploy config obtained by loading this adapter's own `deploy.yml` as
the base and overriding only the fields the pairing specifies: `flow_train_config` /
`flow_checkpoint_dir`, `value_train_config` / `value_checkpoint_dir`, `bon_num_samples`,
`bon_selection`, and optionally `bon_softmax_temperature`. Every generated profile also gets
`request_timeout_s: 600.0` (the two-model best-of-N path's first JAX compile routinely exceeds the
protocol's 120-second default -- see `deploy_diagnostics.yml`) and `codec_action_space:
unified_20d` (the eval grid this script serves always targets the unified-action-space config
families). Everything else, including `text_embeddings_dirs`, is copied from the base unchanged.

The generated profiles are meant to be written into a run's own output directory at manifest time
and are not checked into this repo -- `deploy.yml` itself is never modified by this script. Output
key order mirrors the base file's order (new keys, i.e. `request_timeout_s` when absent from the
base, are appended at the end), so re-running this script against an unchanged base and pairing
table produces byte-identical output.

Pairing table entry schema (JSON):
    {
        "pairing_name": "bc_only",                      # required; also the output filename stem
        "flow_train_config": "wan_robodojo_mot_flow_bc", # required
        "flow_checkpoint_dir": "/path/to/flow/ckpt",     # required
        "value_train_config": null,                      # optional; must be set together with
        "value_checkpoint_dir": null,                     # value_checkpoint_dir (both or neither)
        "bon_num_samples": 1,                            # required; >= 1
        "bon_selection": "argmax",                       # required; "argmax" or "softmax"
        "bon_softmax_temperature": 1.0                   # optional; only meaningful for "softmax"
    }

Usage:
    uv run policy/wan_mot_bon/generate_eval_deploy_profiles.py \\
        --pairing-table pairing_table.json --output-dir /path/to/output_root/deploy_profiles
"""

import argparse
import json
from pathlib import Path

import yaml

_REQUIRED_ENTRY_KEYS = frozenset(
    {"pairing_name", "flow_train_config", "flow_checkpoint_dir", "bon_num_samples", "bon_selection"}
)
_OPTIONAL_ENTRY_KEYS = frozenset({"value_train_config", "value_checkpoint_dir", "bon_softmax_temperature"})
_ALL_ENTRY_KEYS = _REQUIRED_ENTRY_KEYS | _OPTIONAL_ENTRY_KEYS

# Mirrors BestOfNMotPolicy's own `_VALID_SELECTIONS` (best_of_n_mot_policy.py) -- restated here
# rather than imported so this script has no batch_value_learning import dependency and can run
# from a plain Python interpreter with only PyYAML installed.
_VALID_SELECTIONS = ("argmax", "softmax")

_REQUEST_TIMEOUT_S = 600.0
_CODEC_ACTION_SPACE = "unified_20d"

_DEFAULT_DEPLOY_YML_PATH = Path(__file__).resolve().parent / "deploy.yml"

# Keep generated filenames predictable and free of path-traversal or shell-hostile characters.
_SAFE_PAIRING_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def _entry_label(index: int, entry: dict) -> str:
    pairing_name = entry.get("pairing_name") if isinstance(entry, dict) else None
    return f"entry {index} (pairing_name={pairing_name!r})" if pairing_name else f"entry {index}"


def _validate_entry(index: int, entry: object) -> dict:
    if not isinstance(entry, dict):
        raise ValueError(f"entry {index} must be a JSON object, got {type(entry).__name__}")

    unknown_keys = sorted(set(entry) - _ALL_ENTRY_KEYS)
    if unknown_keys:
        raise ValueError(
            f"{_entry_label(index, entry)} has unrecognized keys {unknown_keys}; expected a subset of "
            f"{sorted(_ALL_ENTRY_KEYS)}"
        )

    missing_keys = sorted(_REQUIRED_ENTRY_KEYS - set(entry))
    if missing_keys:
        raise ValueError(f"{_entry_label(index, entry)} is missing required keys {missing_keys}")

    pairing_name = entry["pairing_name"]
    if not isinstance(pairing_name, str) or not pairing_name:
        raise ValueError(f"entry {index}'s pairing_name must be a non-empty string, got {pairing_name!r}")
    bad_chars = sorted(set(pairing_name) - _SAFE_PAIRING_NAME_CHARS)
    if bad_chars:
        raise ValueError(
            f"{_entry_label(index, entry)}'s pairing_name contains characters unsafe for a filename: {bad_chars} "
            f"(only letters, digits, '_', and '-' are allowed)"
        )

    flow_train_config = entry["flow_train_config"]
    flow_checkpoint_dir = entry["flow_checkpoint_dir"]
    if not isinstance(flow_train_config, str) or not flow_train_config:
        raise ValueError(f"{_entry_label(index, entry)}'s flow_train_config must be a non-empty string")
    if not isinstance(flow_checkpoint_dir, str) or not flow_checkpoint_dir:
        raise ValueError(f"{_entry_label(index, entry)}'s flow_checkpoint_dir must be a non-empty string")

    value_train_config = entry.get("value_train_config")
    value_checkpoint_dir = entry.get("value_checkpoint_dir")
    if bool(value_train_config) != bool(value_checkpoint_dir):
        raise ValueError(
            f"{_entry_label(index, entry)} must set value_train_config and value_checkpoint_dir together (both or "
            f"neither; leave both unset/null for a policy-only pairing). Got "
            f"value_train_config={value_train_config!r}, value_checkpoint_dir={value_checkpoint_dir!r}"
        )

    bon_num_samples = entry["bon_num_samples"]
    if not isinstance(bon_num_samples, int) or isinstance(bon_num_samples, bool) or bon_num_samples < 1:
        raise ValueError(
            f"{_entry_label(index, entry)}'s bon_num_samples must be an integer >= 1, got {bon_num_samples!r}"
        )
    if bon_num_samples > 1 and value_checkpoint_dir is None:
        raise ValueError(
            f"{_entry_label(index, entry)} has bon_num_samples={bon_num_samples} > 1 but no value checkpoint; "
            "best-of-N selection requires a value expert to score the candidates with (mirrors "
            "BestOfNMotPolicy's own construction-time check)."
        )

    bon_selection = entry["bon_selection"]
    if bon_selection not in _VALID_SELECTIONS:
        raise ValueError(
            f"{_entry_label(index, entry)}'s bon_selection must be one of {_VALID_SELECTIONS}, got {bon_selection!r}"
        )

    bon_softmax_temperature = entry.get("bon_softmax_temperature")
    if bon_softmax_temperature is not None:
        if not isinstance(bon_softmax_temperature, (int, float)) or isinstance(bon_softmax_temperature, bool):
            raise ValueError(
                f"{_entry_label(index, entry)}'s bon_softmax_temperature must be a number, got "
                f"{bon_softmax_temperature!r}"
            )
        if bon_softmax_temperature <= 0:
            raise ValueError(
                f"{_entry_label(index, entry)}'s bon_softmax_temperature must be > 0, got {bon_softmax_temperature!r}"
            )

    return entry


def _load_pairing_table(pairing_table_path: Path) -> list[dict]:
    with open(pairing_table_path) as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"pairing table {pairing_table_path} must be a JSON list of entries, got {type(raw).__name__}")
    if not raw:
        raise ValueError(f"pairing table {pairing_table_path} is empty; expected at least one entry")

    entries = [_validate_entry(index, entry) for index, entry in enumerate(raw)]

    pairing_names = [entry["pairing_name"] for entry in entries]
    seen: set[str] = set()
    duplicates: set[str] = set()
    for pairing_name in pairing_names:
        if pairing_name in seen:
            duplicates.add(pairing_name)
        seen.add(pairing_name)
    if duplicates:
        raise ValueError(f"pairing table {pairing_table_path} has duplicate pairing_name values: {sorted(duplicates)}")

    return entries


def _check_checkpoint_dirs_exist(entries: list[dict]) -> None:
    missing: list[str] = []
    for entry in entries:
        for key in ("flow_checkpoint_dir", "value_checkpoint_dir"):
            checkpoint_dir = entry.get(key)
            if checkpoint_dir is not None and not Path(checkpoint_dir).is_dir():
                missing.append(f"{entry['pairing_name']}.{key}={checkpoint_dir}")
    if missing:
        raise FileNotFoundError(
            f"the following checkpoint directories do not exist: {missing}. Pass --skip-existence-check to "
            "generate profiles ahead of a checkpoint download (e.g. to capture the intended layout before the "
            "transfer runs)."
        )


def _load_base_deploy_config(deploy_yml_path: Path) -> dict:
    with open(deploy_yml_path) as f:
        base = yaml.safe_load(f)
    if not isinstance(base, dict):
        raise ValueError(
            f"base deploy config {deploy_yml_path} must parse to a YAML mapping, got {type(base).__name__}"
        )
    return base


def _build_profile(base: dict, entry: dict) -> dict:
    profile = dict(base)
    profile["flow_train_config"] = entry["flow_train_config"]
    profile["flow_checkpoint_dir"] = entry["flow_checkpoint_dir"]
    profile["value_train_config"] = entry.get("value_train_config")
    profile["value_checkpoint_dir"] = entry.get("value_checkpoint_dir")
    profile["bon_num_samples"] = entry["bon_num_samples"]
    profile["bon_selection"] = entry["bon_selection"]
    if "bon_softmax_temperature" in entry:
        profile["bon_softmax_temperature"] = entry["bon_softmax_temperature"]
    profile["request_timeout_s"] = _REQUEST_TIMEOUT_S
    profile["codec_action_space"] = _CODEC_ACTION_SPACE
    return profile


def generate_profiles(
    pairing_table_path: Path,
    output_dir: Path,
    *,
    deploy_yml_path: Path = _DEFAULT_DEPLOY_YML_PATH,
    skip_existence_check: bool = False,
) -> list[Path]:
    """Write one `deploy_eval_<pairing>.yml` per pairing-table entry into `output_dir`.

    Returns the list of written file paths, in pairing-table order. Raises before writing any file
    if any entry is malformed, pairing names collide, or (unless `skip_existence_check`) a
    referenced checkpoint directory does not exist.
    """
    entries = _load_pairing_table(pairing_table_path)
    if not skip_existence_check:
        _check_checkpoint_dirs_exist(entries)
    base = _load_base_deploy_config(deploy_yml_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths = []
    for entry in entries:
        profile = _build_profile(base, entry)
        output_path = output_dir / f"deploy_eval_{entry['pairing_name']}.yml"
        with open(output_path, "w") as f:
            yaml.safe_dump(profile, f, sort_keys=False, default_flow_style=False)
        written_paths.append(output_path)
    return written_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairing-table", required=True, type=Path, help="Path to the JSON pairing-table file.")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory to write deploy_eval_<pairing>.yml files into."
    )
    parser.add_argument(
        "--deploy-yml-path",
        type=Path,
        default=_DEFAULT_DEPLOY_YML_PATH,
        help="Base deploy config to override (default: this adapter's own deploy.yml).",
    )
    parser.add_argument(
        "--skip-existence-check",
        action="store_true",
        help="Skip the flow/value checkpoint directory existence check, e.g. to generate profiles ahead of a "
        "checkpoint download.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    written_paths = generate_profiles(
        args.pairing_table,
        args.output_dir,
        deploy_yml_path=args.deploy_yml_path,
        skip_existence_check=args.skip_existence_check,
    )
    print(f"Wrote {len(written_paths)} deploy profile(s) to {args.output_dir}:")
    for path in written_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
