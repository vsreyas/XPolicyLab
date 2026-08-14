"""Throwaway smoke test for the wan_mot_bon adapter -- NOT part of the adapter contract.

Runs two checks without any checkpoint or Isaac Sim:
  1. Model.__init__ raises a clear error when flow_checkpoint_dir is left unset (the fail-fast
     path deploy.yml's null default is supposed to hit).
  2. With BestOfNMotPolicy.from_checkpoints stubbed out (no checkpoint I/O, no JAX model), drives
     Model.update_obs -> Model.get_action end to end against a synthetic XPolicyLab observation and
     checks the returned action dicts have the keys/shapes the live env's validate_action_dict
     (src/eval_client/eval_env.py in the RoboDojo repo) requires.

Run with the batch_value_learning venv python, with the RoboDojo repo root on PYTHONPATH so
`XPolicyLab` resolves (mirrors setup_eval_policy_server.sh):

    JAX_PLATFORMS=cuda,cpu PYTHONPATH=/home/sreyasv/Projects/RoboDojo \
        /home/sreyasv/Projects/batch_value_learning/.venv/bin/python \
        /home/sreyasv/Projects/RoboDojo/XPolicyLab/policy/wan_mot_bon/_smoke_test.py
"""

import numpy as np
from openpi.policies import best_of_n_mot_policy as _bon
from XPolicyLab.policy.wan_mot_bon import model as _wan_mot_bon_model

# A real prompt from /home/sreyasv/data/RoboDojo/wan22_text_embeddings_seq64/prompts.json (task_001)
# so the embedding lookup exercises its real, local, already-cached pack rather than being stubbed.
_REAL_PROMPT = "Build a tower using the wooden blocks and wooden boards."


def _base_deploy_cfg(**overrides):
    cfg = {
        "policy_name": "wan_mot_bon",
        "protocol": "ws",
        "host": "localhost",
        "port": None,
        "bench_name": "RoboDojo",
        "task_name": "stack_bowls",
        "ckpt_name": "smoke",
        "env_cfg_type": "arx_x5",
        "seed": 0,
        "action_type": "ee",
        "gpu_id": None,
        "eval_batch": False,
        "flow_train_config": "wan_robodojo_mot_flow_bc",
        "value_train_config": None,
        "flow_checkpoint_dir": None,
        "value_checkpoint_dir": None,
        "bon_num_samples": 1,
        "bon_selection": "argmax",
        "bon_softmax_temperature": 1.0,
        "text_embeddings_dirs": ["/home/sreyasv/data/RoboDojo/wan22_text_embeddings_seq64"],
        "execute_horizon": None,
    }
    cfg.update(overrides)
    return cfg


def check_missing_checkpoint_raises():
    cfg = _base_deploy_cfg()  # flow_checkpoint_dir left None
    try:
        _wan_mot_bon_model.Model(cfg)
    except ValueError as exc:
        assert "flow_checkpoint_dir" in str(exc), f"error message did not name the missing key: {exc}"
        print("[PASS] Model.__init__ raises ValueError naming flow_checkpoint_dir when unset")
    else:
        raise AssertionError("Model.__init__ did not raise with flow_checkpoint_dir unset")


class _StubPolicy:
    """Stands in for BestOfNMotPolicy: no checkpoint I/O, no JAX model."""

    def __init__(self, action_horizon: int, action_dim: int):
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self.reset_calls = 0

    def infer(self, obs):
        for key in ("observation_video", "state", "prompt", "text_embeddings"):
            assert key in obs, f"stub policy did not receive expected key {key!r}; got {sorted(obs)}"
        actions = np.arange(self._action_horizon * self._action_dim, dtype=np.float32).reshape(
            self._action_horizon, self._action_dim
        )
        return {"actions": actions, "q_values": None, "selected_index": 0, "policy_timing": {"infer_ms": 0.0}}

    def reset(self):
        self.reset_calls += 1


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


def check_obs_to_action_data_path(install_stub):
    action_horizon = 40
    action_dim = 16
    stub_policy = _StubPolicy(action_horizon, action_dim)
    install_stub(stub_policy)

    cfg = _base_deploy_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", execute_horizon=5)
    model = _wan_mot_bon_model.Model(cfg)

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

    print("[PASS] update_obs -> get_action produces the expected per-arm action-dict keys/shapes")
    print(f"[PASS] Model.reset() clears stored obs and forwards to the underlying policy ({stub_policy.reset_calls} call)")


def main():
    check_missing_checkpoint_raises()

    original_from_checkpoints = _bon.BestOfNMotPolicy.from_checkpoints

    def install_stub(stub_policy):
        _bon.BestOfNMotPolicy.from_checkpoints = classmethod(lambda cls, *args, **kwargs: stub_policy)

    try:
        check_obs_to_action_data_path(install_stub)
    finally:
        _bon.BestOfNMotPolicy.from_checkpoints = original_from_checkpoints

    print("[SMOKE TEST] all checks passed")


if __name__ == "__main__":
    main()
