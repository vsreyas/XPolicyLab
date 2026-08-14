"""Throwaway smoke test for the wan_mot_bon adapter -- NOT part of the adapter contract.

Loads the actual shipped `deploy.yml` as the base config for every case (via `_load_shipped_cfg`),
overriding only what a given case must change (checkpoint paths, stubs). Testing against a
hand-maintained copy of the config is exactly what let a previous shipped default
(`value_train_config` non-null with `value_checkpoint_dir` null) crash BC-only startup without any
test catching it -- this file must test what actually ships, not a parallel description of it.

Runs, without any checkpoint or Isaac Sim:
  1. Model.__init__ raises a clear error when flow_checkpoint_dir is left unset (the fail-fast
     path deploy.yml's null default is supposed to hit).
  2. Model.__init__ succeeds with the shipped deploy.yml defaults plus only flow_checkpoint_dir set
     -- the exact BC-only startup path a real launch hits first (regression test for the crash
     above; BestOfNMotPolicy.from_checkpoints is stubbed at the boundary, since the point is
     Model.__init__'s config handling, not model loading).
  3. Model.__init__ raises a clear error naming both value keys when exactly one of
     value_train_config / value_checkpoint_dir is set.
  4. Model.__init__ succeeds and forwards both value keys (non-None) when both are set.
  5. With BestOfNMotPolicy.from_checkpoints stubbed out (no checkpoint I/O, no JAX model), drives
     Model.update_obs -> Model.get_action end to end against a synthetic XPolicyLab observation:
     checks the returned action dicts have the keys/shapes the live env's validate_action_dict
     (src/eval_client/eval_env.py in the RoboDojo repo) requires, and that deploy.yml's
     text_embeddings_dirs is forwarded to from_checkpoints unchanged (there is no adapter-side
     embedding lookup to exercise instead -- see model.py's module docstring).

Run with the batch_value_learning venv python, with the RoboDojo repo root on PYTHONPATH so
`XPolicyLab` resolves (mirrors setup_eval_policy_server.sh):

    JAX_PLATFORMS=cuda,cpu PYTHONPATH=/home/sreyasv/Projects/RoboDojo \
        /home/sreyasv/Projects/batch_value_learning/.venv/bin/python \
        /home/sreyasv/Projects/RoboDojo/XPolicyLab/policy/wan_mot_bon/_smoke_test.py
"""

import pathlib

import numpy as np
import yaml
from openpi.policies import best_of_n_mot_policy as _bon
from XPolicyLab.policy.wan_mot_bon import model as _wan_mot_bon_model

_DEPLOY_YML_PATH = pathlib.Path(__file__).resolve().parent / "deploy.yml"

# A real prompt from /home/sreyasv/data/RoboDojo/wan22_text_embeddings_seq64/prompts.json (task_001).
# No longer exercises a real embedding lookup (model.py has none -- see its module docstring); kept
# only as a realistic "instruction" value for the synthetic observation.
_REAL_PROMPT = "Build a tower using the wooden blocks and wooden boards."


def _load_shipped_cfg(**overrides) -> dict:
    """Load the actual shipped deploy.yml, overriding only the keys a case must change."""
    with open(_DEPLOY_YML_PATH) as f:
        cfg = yaml.safe_load(f)
    cfg.update(overrides)
    return cfg


class _StubPolicy:
    """Stands in for BestOfNMotPolicy: no checkpoint I/O, no JAX model."""

    def __init__(self, action_horizon: int, action_dim: int):
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self.reset_calls = 0

    def infer(self, obs):
        # No "text_embeddings" here: that key is produced by BestOfNMotPolicy.infer()'s OWN input
        # transform (a PromptTextEmbeddingLookup over text_embeddings_dirs), which this stub
        # replaces entirely -- model.py's get_action() never sees or produces that key itself.
        for key in ("observation_video", "state", "prompt"):
            assert key in obs, f"stub policy did not receive expected key {key!r}; got {sorted(obs)}"
        actions = np.arange(self._action_horizon * self._action_dim, dtype=np.float32).reshape(
            self._action_horizon, self._action_dim
        )
        return {"actions": actions, "q_values": None, "selected_index": 0, "policy_timing": {"infer_ms": 0.0}}

    def reset(self):
        self.reset_calls += 1


def _install_stub(stub_policy):
    """Replace BestOfNMotPolicy.from_checkpoints with a stub that returns stub_policy, recording
    every call's args/kwargs so callers can assert on what Model.__init__ forwarded."""
    calls = []

    def fake_from_checkpoints(cls, *args, **kwargs):
        calls.append((args, kwargs))
        return stub_policy

    _bon.BestOfNMotPolicy.from_checkpoints = classmethod(fake_from_checkpoints)
    return calls


def check_missing_checkpoint_raises():
    cfg = _load_shipped_cfg()  # flow_checkpoint_dir left at its shipped null default
    try:
        _wan_mot_bon_model.Model(cfg)
    except ValueError as exc:
        assert "flow_checkpoint_dir" in str(exc), f"error message did not name the missing key: {exc}"
        print("[PASS] Model.__init__ raises ValueError naming flow_checkpoint_dir when unset")
    else:
        raise AssertionError("Model.__init__ did not raise with flow_checkpoint_dir unset")


def check_shipped_defaults_bc_only_startup(install_stub=_install_stub):
    """Regression test for the crash the reviewer reproduced: shipped deploy.yml defaults plus only
    flow_checkpoint_dir set must construct Model without raising."""
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    assert cfg["value_train_config"] is None, (
        "deploy.yml's shipped value_train_config default changed; this regression test (and "
        f"BC-only startup) assumes it is null, got {cfg['value_train_config']!r}"
    )
    assert cfg["value_checkpoint_dir"] is None
    assert cfg["bon_num_samples"] == 1

    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    calls = install_stub(stub_policy)

    _wan_mot_bon_model.Model(cfg)  # must not raise

    assert len(calls) == 1
    _args, kwargs = calls[0]
    assert kwargs["value_config_name"] is None, kwargs["value_config_name"]
    assert kwargs["value_checkpoint_dir"] is None, kwargs["value_checkpoint_dir"]
    print("[PASS] shipped deploy.yml defaults + flow_checkpoint_dir alone construct Model without raising (BC-only)")


def check_value_pair_incoherence_raises():
    """Exactly one of value_train_config / value_checkpoint_dir set must raise a clear,
    adapter-level error naming both keys -- not whatever from_checkpoints' own check says (it is
    never even reached: the coherence check runs before Model.__init__ touches from_checkpoints)."""
    name_without_dir = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_train_config="wan_robodojo_mot_value",
        # value_checkpoint_dir intentionally left at its shipped null default
    )
    dir_without_name = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_checkpoint_dir="/nonexistent/value-ckpt",
        # value_train_config intentionally left at its shipped null default
    )
    for cfg, label in ((name_without_dir, "name-without-dir"), (dir_without_name, "dir-without-name")):
        try:
            _wan_mot_bon_model.Model(cfg)
        except ValueError as exc:
            assert "value_train_config" in str(exc) and "value_checkpoint_dir" in str(exc), (
                f"[{label}] error message did not name both value keys: {exc}"
            )
        else:
            raise AssertionError(f"[{label}] Model.__init__ did not raise with only one value key set")
    print("[PASS] Model.__init__ raises ValueError naming both value keys when exactly one is set")


def check_value_pair_both_set_ok(install_stub=_install_stub):
    """Both value keys set together must construct fine and forward both (non-None) downstream."""
    cfg = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_train_config="wan_robodojo_mot_value",
        value_checkpoint_dir="/nonexistent/value-ckpt",
        bon_num_samples=4,
    )
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    calls = install_stub(stub_policy)

    _wan_mot_bon_model.Model(cfg)  # must not raise

    assert len(calls) == 1
    _args, kwargs = calls[0]
    assert kwargs["value_config_name"] == "wan_robodojo_mot_value", kwargs["value_config_name"]
    assert kwargs["value_checkpoint_dir"] == "/nonexistent/value-ckpt", kwargs["value_checkpoint_dir"]
    assert kwargs["num_samples"] == 4, kwargs["num_samples"]
    print("[PASS] Model.__init__ forwards both value keys downstream when both are set")


def _synthetic_xpl_obs() -> dict:
    def frame():
        return (np.arange(480 * 640 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(480, 640, 3)

    return {
        "vision": {
            "cam_head": {"color": frame()},
            "cam_left_wrist": {"color": frame()},
            "cam_right_wrist": {"color": frame()},
        },
        "state": {
            "left_ee_pose": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "left_ee_joint_state": np.array([0.5], dtype=np.float32),
            "right_ee_pose": np.array([-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "right_ee_joint_state": np.array([0.4], dtype=np.float32),
        },
        "instruction": _REAL_PROMPT,
    }


def check_obs_to_action_data_path(install_stub=_install_stub):
    action_horizon = 40
    action_dim = 16
    stub_policy = _StubPolicy(action_horizon, action_dim)
    calls = install_stub(stub_policy)

    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", execute_horizon=5)
    model = _wan_mot_bon_model.Model(cfg)

    # deploy.yml's text_embeddings_dirs must reach from_checkpoints unchanged: it is the only place
    # that list is consumed now that there is no adapter-side embedding lookup.
    assert len(calls) == 1
    _args, kwargs = calls[0]
    assert list(kwargs["text_embeddings_dirs"]) == cfg["text_embeddings_dirs"], (
        f"text_embeddings_dirs not forwarded unchanged: got {kwargs['text_embeddings_dirs']!r}, "
        f"expected {cfg['text_embeddings_dirs']!r}"
    )

    model.update_obs(_synthetic_xpl_obs())
    actions = model.get_action()

    assert isinstance(actions, list), f"get_action() must return a list, got {type(actions)}"
    assert len(actions) == 5, f"execute_horizon=5 should return 5 steps, got {len(actions)}"

    expected_keys = {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}
    for step_idx, step in enumerate(actions):
        assert set(step) == expected_keys, (
            f"step {step_idx} has keys {sorted(step)}, expected {sorted(expected_keys)}"
        )
        for key in ("left_ee_pose", "right_ee_pose"):
            arr = np.asarray(step[key])
            assert arr.shape == (7,), f"step {step_idx} {key} shape {arr.shape}, expected (7,)"
        for key in ("left_ee_joint_state", "right_ee_joint_state"):
            arr = np.asarray(step[key])
            # validate_action_dict (src/eval_client/eval_env.py) requires 1-D array-like matching
            # ee_dim (1 for arx_x5) -- a bare Python float (ndim 0) would be rejected.
            assert arr.shape == (1,), (
                f"step {step_idx} {key} shape {arr.shape}, expected (1,) "
                "(the env requires 1-D array-like, not a bare scalar)"
            )

    model.reset()
    assert stub_policy.reset_calls == 1, "Model.reset() must call the underlying policy's reset()"
    assert model._latest_obs is None, "Model.reset() must clear the stored observation"  # noqa: SLF001

    print("[PASS] deploy.yml's text_embeddings_dirs is forwarded unchanged to from_checkpoints")
    print("[PASS] update_obs -> get_action produces the expected per-arm action-dict keys/shapes")
    print(f"[PASS] Model.reset() clears stored obs and forwards to the underlying policy ({stub_policy.reset_calls} call)")


def main():
    check_missing_checkpoint_raises()
    check_value_pair_incoherence_raises()

    original_from_checkpoints = _bon.BestOfNMotPolicy.from_checkpoints
    try:
        check_shipped_defaults_bc_only_startup()
        check_value_pair_both_set_ok()
        check_obs_to_action_data_path()
    finally:
        _bon.BestOfNMotPolicy.from_checkpoints = original_from_checkpoints

    print("[SMOKE TEST] all checks passed")


if __name__ == "__main__":
    main()
