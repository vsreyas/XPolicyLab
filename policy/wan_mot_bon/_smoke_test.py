"""Throwaway smoke test for the wan_mot_bon adapter -- NOT part of the adapter contract.

Loads the actual shipped `deploy.yml` as the base config for every case (via `_load_shipped_cfg`),
overriding only what a given case must change (checkpoint paths, stubs). Testing against a
hand-maintained copy of the config is exactly what let a previous shipped default
(`value_train_config` non-null with `value_checkpoint_dir` null) crash BC-only startup without any
test catching it -- this file must test what actually ships, not a parallel description of it.
Some cases below deliberately construct a scenario (an unset checkpoint, an incoherent value pair,
a specific best-of-N mode) that may or may not match whatever deploy.yml currently ships; those
cases build the scenario via explicit overrides on top of the shipped config rather than assuming
deploy.yml already matches it, so they stay correct across config changes.

Runs, without any checkpoint, Isaac Sim, or GPU:
  1. Model.__init__ raises a clear error when flow_checkpoint_dir is left unset.
  2. Model.__init__ succeeds in BC-only mode (value keys unset, bon_num_samples=1) -- the exact
     startup path a previous shipped default crashed on (regression test for that crash;
     BestOfNMotPolicy.from_checkpoints is stubbed at the boundary, since the point is
     Model.__init__'s config handling, not model loading).
  3. Model.__init__ raises a clear error naming both value keys when exactly one of
     value_train_config / value_checkpoint_dir is set.
  4. Model.__init__ succeeds and forwards both value keys (non-None) when both are set.
  5. Model.__init__ raises a clear error naming the path when bon_q_log_path's parent directory
     does not exist, rather than deferring the failure to the first inference call.
  6. With BestOfNMotPolicy.from_checkpoints stubbed out (no checkpoint I/O, no JAX model), drives
     Model.update_obs -> Model.get_action end to end against a synthetic XPolicyLab observation:
     checks the returned action dicts have the keys/shapes the live env's validate_action_dict
     (src/eval_client/eval_env.py in the RoboDojo repo) requires.
  7. Drives Model.update_obs_batch -> Model.get_action_batch end to end over several synthetic
     environments: aligned, correctly-shaped per-environment action chunks.
  8. get_action() and get_action_batch([e])[0] agree, given the same observation on a fresh reset.
  9. update_obs_batch raises on a missing "env_idx", on a duplicate "env_idx", and when an
     environment that shrank out of a round reappears; get_action_batch raises on an env_idx_list
     that does not exactly match the last update_obs_batch call's order, and before any
     update_obs_batch call (including the two cross-path combinations with the single-env methods).
  10. Two environments processed by one Model instance canonicalize their quaternion streams
      exactly as if each ran alone -- checked against the real RoboDojoEvalCodec, not a
      re-implementation of its canonicalization rule.
  11. Per-inference q-log entries carry "env_idx" under batched eval and omit it for single-env
      calls; every entry from one Model instance shares one "process_run_id".
  12. The amended deploy.py driver loop (fetch the observation every step, ship it only once per
      outer iteration) is exercised for real -- by importing and calling
      `deploy.eval_one_episode_batch` against a fake TASK_ENV/model_client -- and shown to feed the
      model only the intended post-chunk observation while still fetching every step.
  13. The same driver loop, exercised against a fake TASK_ENV whose running-env set shrinks
      mid-chunk, keeps each surviving environment's action content correctly matched to its env
      index through the driver's active_batch_idx re-indexing, and presents the next round's
      update_obs_batch call with an env set Model accepts as a valid shrink.

Run with the batch_value_learning venv python, with the RoboDojo repo root on PYTHONPATH so
`XPolicyLab` resolves (mirrors setup_eval_policy_server.sh):

    JAX_PLATFORMS=cuda,cpu PYTHONPATH=/home/sreyasv/Projects/RoboDojo \
        /home/sreyasv/Projects/batch_value_learning/.venv/bin/python \
        /home/sreyasv/Projects/RoboDojo/XPolicyLab/policy/wan_mot_bon/_smoke_test.py
"""

import json
import math
import pathlib
import tempfile
import types

import numpy as np
from openpi.policies import best_of_n_mot_policy as _bon, robodojo_eval_codec as _robodojo_eval_codec
import yaml

from XPolicyLab.policy.wan_mot_bon import deploy as _wan_mot_bon_deploy, model as _wan_mot_bon_model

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


def _unit_quaternion(axis: tuple[float, float, float], theta: float) -> tuple[float, float, float, float]:
    """`qw`-first unit quaternion of the rotation `theta` about the unit `axis`.

    A test-fixture helper only (constructs an input to feed the codec), not a re-implementation of
    anything `RoboDojoEvalCodec` itself does.
    """
    norm = math.sqrt(sum(component * component for component in axis))
    unit = tuple(component / norm for component in axis)
    half = theta / 2.0
    return (math.cos(half), *(math.sin(half) * component for component in unit))


class _StubPolicy:
    """Stands in for BestOfNMotPolicy: no checkpoint I/O, no JAX model.

    Records every `infer()` call's already-encoded observation in `infer_calls`, in call order, so
    tests can assert on exactly what state/prompt reached the "model" -- not just on the (input-
    independent) actions this stub returns.
    """

    def __init__(self, action_horizon: int, action_dim: int, *, with_q_values: bool = False):
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self._with_q_values = with_q_values
        self.reset_calls = 0
        self.infer_calls = []

    def infer(self, obs):
        # No "text_embeddings" here: that key is produced by BestOfNMotPolicy.infer()'s OWN input
        # transform (a PromptTextEmbeddingLookup over text_embeddings_dirs), which this stub
        # replaces entirely -- model.py's get_action()/get_action_batch() never sees or produces
        # that key itself.
        for key in ("observation_video", "state", "prompt"):
            assert key in obs, f"stub policy did not receive expected key {key!r}; got {sorted(obs)}"
        self.infer_calls.append(obs)
        actions = np.arange(self._action_horizon * self._action_dim, dtype=np.float32).reshape(
            self._action_horizon, self._action_dim
        )
        if not self._with_q_values:
            return {"actions": actions, "q_values": None, "selected_index": 0, "policy_timing": {"infer_ms": 0.0}}
        num_candidates = 3
        q_values = np.arange(num_candidates, dtype=np.float32)
        return {
            "actions": actions,
            "q_values": q_values,
            "selected_index": num_candidates - 1,
            "policy_timing": {"infer_ms": 0.0},
        }

    def infer_with_diagnostics(self, obs, *, decode_future=True):
        for key in ("observation_video", "state", "prompt"):
            assert key in obs, f"stub policy did not receive expected key {key!r}; got {sorted(obs)}"
        self.infer_calls.append(obs)
        num_candidates = 3
        model_candidates = np.stack(
            [
                np.full((self._action_horizon, self._action_dim), candidate_index, dtype=np.float32)
                for candidate_index in range(num_candidates)
            ]
        )
        physical_candidates = model_candidates + 100.0
        selected_index = num_candidates - 1
        return types.SimpleNamespace(
            selected_actions=physical_candidates[selected_index],
            candidate_actions=physical_candidates,
            model_candidate_actions=model_candidates,
            selected_index=selected_index,
            q_values=np.arange(num_candidates, dtype=np.float32),
            future_video_latents=(np.ones((2, 2, 2, 2), dtype=np.float32) if decode_future else None),
            future_video=(np.ones((2, 4, 5, 3), dtype=np.uint8) if decode_future else None),
            policy_timing={"infer_ms": 3.0, "video_generation_ms": 2.0, "action_generation_ms": 1.0},
        )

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
    # flow_checkpoint_dir is nulled explicitly rather than relying on deploy.yml's own default:
    # this case constructs the "unset" scenario itself via a config override, independent of
    # whatever checkpoint path deploy.yml happens to ship.
    cfg = _load_shipped_cfg(flow_checkpoint_dir=None)
    try:
        _wan_mot_bon_model.Model(cfg)
    except ValueError as exc:
        assert "flow_checkpoint_dir" in str(exc), f"error message did not name the missing key: {exc}"
        print("[PASS] Model.__init__ raises ValueError naming flow_checkpoint_dir when unset")
    else:
        raise AssertionError("Model.__init__ did not raise with flow_checkpoint_dir unset")


def check_bc_only_startup_does_not_raise(install_stub=_install_stub):
    """Regression test: BC-only mode (value keys unset, bon_num_samples=1) must construct Model
    without raising (see this module's docstring for the shipped default that once crashed this
    path without any test catching it).

    BC-only is constructed here explicitly via overrides on top of the shipped config rather than
    assumed from whatever mode deploy.yml currently launches -- the property under test
    (Model.__init__ handling a null value pair) holds regardless of deploy.yml's current contents.
    """
    cfg = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_train_config=None,
        value_checkpoint_dir=None,
        bon_num_samples=1,
    )
    assert cfg["value_train_config"] is None
    assert cfg["value_checkpoint_dir"] is None
    assert cfg["bon_num_samples"] == 1

    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    calls = install_stub(stub_policy)

    _wan_mot_bon_model.Model(cfg)  # must not raise

    assert len(calls) == 1
    _args, kwargs = calls[0]
    assert kwargs["value_config_name"] is None, kwargs["value_config_name"]
    assert kwargs["value_checkpoint_dir"] is None, kwargs["value_checkpoint_dir"]
    print("[PASS] BC-only startup (value keys explicitly unset) constructs Model without raising")


def check_value_pair_incoherence_raises():
    """Exactly one of value_train_config / value_checkpoint_dir set must raise a clear,
    adapter-level error naming both keys -- not whatever from_checkpoints' own check says (it is
    never even reached: the coherence check runs before Model.__init__ touches from_checkpoints).

    Both value keys are set/nulled explicitly here rather than relying on deploy.yml's own
    defaults; an incoherent pair has to be constructed deliberately regardless of what deploy.yml
    currently ships.
    """
    name_without_dir = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_train_config="wan_robodojo_mot_value",
        value_checkpoint_dir=None,
    )
    dir_without_name = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_train_config=None,
        value_checkpoint_dir="/nonexistent/value-ckpt",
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


def check_codec_action_space_validation_and_threading(install_stub=_install_stub):
    """codec_action_space must be one of RoboDojoEvalCodecConfig's own legal action_space values,
    and a valid value must reach every RoboDojoEvalCodec this adapter constructs -- both the
    single-env self._codec and the per-env codecs update_obs_batch builds -- not just get recorded
    on the Model instance and forgotten."""
    bad_cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", codec_action_space="bogus")
    try:
        _wan_mot_bon_model.Model(bad_cfg)
    except ValueError as exc:
        assert "codec_action_space" in str(exc), f"error message did not name codec_action_space: {exc}"
        assert "bogus" in str(exc), f"error message did not include the offending value: {exc}"
    else:
        raise AssertionError("Model.__init__ did not raise with an unrecognized codec_action_space")

    stub_policy = _StubPolicy(action_horizon=40, action_dim=20)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", codec_action_space="unified_20d")
    model = _wan_mot_bon_model.Model(cfg)
    assert model._codec._config.action_space == "unified_20d", (  # noqa: SLF001
        f"codec_action_space was not threaded into the single-env codec: {model._codec._config.action_space!r}"
    )

    model.update_obs_batch([_synthetic_xpl_obs(env_idx=0)])
    batch_codec = model._batch_codecs[0]  # noqa: SLF001
    assert batch_codec._config.action_space == "unified_20d", (  # noqa: SLF001
        f"codec_action_space was not threaded into the batched per-env codec: {batch_codec._config.action_space!r}"
    )

    print("[PASS] Model.__init__ raises ValueError naming codec_action_space on an unrecognized value")
    print("[PASS] codec_action_space threads into both the single-env and per-env RoboDojoEvalCodec instances")


def check_diagnostic_rpc_retains_candidates_q_values_and_future(install_stub=_install_stub):
    cfg = _load_shipped_cfg(
        flow_checkpoint_dir="/nonexistent/flow-ckpt",
        value_train_config="wan_robodojo_mot_value",
        value_checkpoint_dir="/nonexistent/value-ckpt",
        bon_num_samples=3,
        diagnostics_enabled=True,
        diagnostics_decode_future=True,
        action_num_steps=7,
    )
    stub_policy = _StubPolicy(action_horizon=4, action_dim=16, with_q_values=True)
    calls = install_stub(stub_policy)
    model = _wan_mot_bon_model.Model(cfg)
    model.update_obs(_synthetic_xpl_obs())
    actions = model.get_action()
    diagnostics = model.get_diagnostics()

    assert len(actions) == 4
    assert diagnostics["model_candidate_actions"].shape == (3, 4, 16)
    assert diagnostics["candidate_actions"].shape == (3, 4, 16)
    assert diagnostics["q_values"].tolist() == [0.0, 1.0, 2.0]
    assert diagnostics["selected_index"] == 2
    assert diagnostics["future_video"].shape == (2, 4, 5, 3)
    assert diagnostics["future_video_latents"].dtype == np.float32
    assert calls[0][1]["sample_kwargs"] == {"num_inference_steps_override": 7}
    settings = model.get_diagnostic_settings()
    assert settings["enabled"] is True
    assert settings["flow_config_name"] == cfg["flow_train_config"]
    print("[PASS] diagnostic RPC retains candidates, q-values, selected action, future media, and settings")


def check_bad_q_log_path_raises_at_init(install_stub=_install_stub):
    """A bon_q_log_path whose parent directory does not exist must fail at Model.__init__, not at
    the first best-of-N inference call of an eval round: the harness's generic adapter-exception
    handler catches exceptions raised during inference, advances the seed manager, and continues,
    so deferring this check to first-inference time would let an entire benchmark "complete"
    without ever writing a q-log entry. BestOfNMotPolicy.from_checkpoints is stubbed only as a
    safety net -- the path check must raise before Model.__init__ ever reaches it."""
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    calls = install_stub(stub_policy)

    bad_log_path = "/nonexistent-dir-for-smoke-test/q_log.jsonl"
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", bon_q_log_path=bad_log_path)
    try:
        _wan_mot_bon_model.Model(cfg)
    except ValueError as exc:
        assert bad_log_path in str(exc), f"error message did not name the bad path: {exc}"
    else:
        raise AssertionError("Model.__init__ did not raise with an unwritable bon_q_log_path")

    assert not calls, "Model.__init__ reached from_checkpoints before validating bon_q_log_path"
    print("[PASS] Model.__init__ raises ValueError naming an unwritable bon_q_log_path")


def _synthetic_xpl_obs(env_idx: int | None = None) -> dict:
    def frame():
        return (np.arange(480 * 640 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(480, 640, 3)

    obs = {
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
    if env_idx is not None:
        obs["env_idx"] = env_idx
    return obs


_EXPECTED_ACTION_STEP_KEYS = {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}


def _assert_valid_action_step(step: dict, *, label: str) -> None:
    assert set(step) == _EXPECTED_ACTION_STEP_KEYS, (
        f"{label} has keys {sorted(step)}, expected {sorted(_EXPECTED_ACTION_STEP_KEYS)}"
    )
    for key in ("left_ee_pose", "right_ee_pose"):
        arr = np.asarray(step[key])
        assert arr.shape == (7,), f"{label} {key} shape {arr.shape}, expected (7,)"
    for key in ("left_ee_joint_state", "right_ee_joint_state"):
        arr = np.asarray(step[key])
        # validate_action_dict (src/eval_client/eval_env.py) requires 1-D array-like matching
        # ee_dim (1 for arx_x5) -- a bare Python float (ndim 0) would be rejected.
        assert arr.shape == (1,), f"{label} {key} shape {arr.shape}, expected (1,)"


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
    for step_idx, step in enumerate(actions):
        _assert_valid_action_step(step, label=f"step {step_idx}")

    model.reset()
    assert stub_policy.reset_calls == 1, "Model.reset() must call the underlying policy's reset()"
    assert model._latest_obs is None, "Model.reset() must clear the stored observation"  # noqa: SLF001

    print("[PASS] deploy.yml's text_embeddings_dirs is forwarded unchanged to from_checkpoints")
    print("[PASS] update_obs -> get_action produces the expected per-arm action-dict keys/shapes")
    print(
        f"[PASS] Model.reset() clears stored obs and forwards to the underlying policy "
        f"({stub_policy.reset_calls} call)"
    )


# =============================================================================
# Batched multi-environment eval
# =============================================================================


def check_batch_round_trip_and_action_shapes(install_stub=_install_stub):
    action_horizon, action_dim = 40, 16
    stub_policy = _StubPolicy(action_horizon, action_dim)
    install_stub(stub_policy)

    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", execute_horizon=5)
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    env_idx_list = [0, 1, 2]
    model.update_obs_batch([_synthetic_xpl_obs(env_idx=env_idx) for env_idx in env_idx_list])
    per_env_actions = model.get_action_batch(env_idx_list)

    assert len(per_env_actions) == len(env_idx_list), (
        f"expected one action-chunk list per environment, got {len(per_env_actions)}"
    )
    chunk_lengths = set()
    for env_idx, action_steps in zip(env_idx_list, per_env_actions):
        chunk_lengths.add(len(action_steps))
        for step_idx, step in enumerate(action_steps):
            _assert_valid_action_step(step, label=f"env {env_idx} step {step_idx}")
    assert chunk_lengths == {5}, (
        f"expected every environment's chunk length to be 5 (execute_horizon), got {chunk_lengths}"
    )

    print("[PASS] get_action_batch() returns one aligned, correctly-shaped action-chunk list per environment")


def check_single_vs_batch_equivalence(install_stub=_install_stub):
    """get_action() and get_action_batch([e])[0] must agree, given the same observation, on a
    fresh reset of otherwise-identically-configured Model instances -- both on the decoded action
    output and on the encoded observation each path actually fed the policy (comparing only the
    final output would let a codec-state divergence between the two paths hide behind this stub's
    input-independent actions)."""
    action_horizon, action_dim = 40, 16
    obs = _synthetic_xpl_obs()
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", execute_horizon=5)

    stub_single = _StubPolicy(action_horizon, action_dim)
    install_stub(stub_single)
    model_single = _wan_mot_bon_model.Model(cfg)
    model_single.reset()
    model_single.update_obs(obs)
    single_result = model_single.get_action()

    stub_batch = _StubPolicy(action_horizon, action_dim)
    install_stub(stub_batch)
    model_batch = _wan_mot_bon_model.Model(cfg)
    model_batch.reset()
    model_batch.update_obs_batch([{**obs, "env_idx": 0}])
    batch_result = model_batch.get_action_batch([0])[0]

    assert len(single_result) == len(batch_result) == 5
    for single_step, batch_step in zip(single_result, batch_result):
        assert set(single_step) == set(batch_step)
        for key in single_step:
            np.testing.assert_array_equal(single_step[key], batch_step[key])

    np.testing.assert_array_equal(stub_single.infer_calls[0]["state"], stub_batch.infer_calls[0]["state"])
    assert stub_single.infer_calls[0]["prompt"] == stub_batch.infer_calls[0]["prompt"]

    print("[PASS] get_action() and get_action_batch([e])[0] agree, given the same observation on a fresh reset")


def check_missing_env_idx_raises(install_stub=_install_stub):
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    obs_without_env_idx = _synthetic_xpl_obs()
    assert "env_idx" not in obs_without_env_idx
    try:
        model.update_obs_batch([_synthetic_xpl_obs(env_idx=0), obs_without_env_idx])
    except KeyError as exc:
        assert "env_idx" in str(exc), exc
    else:
        raise AssertionError("update_obs_batch() did not raise on an observation missing env_idx")
    print("[PASS] update_obs_batch() raises KeyError naming the position missing env_idx")


def check_duplicate_env_idx_raises(install_stub=_install_stub):
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    try:
        model.update_obs_batch([_synthetic_xpl_obs(env_idx=0), _synthetic_xpl_obs(env_idx=0)])
    except ValueError as exc:
        assert "duplicate" in str(exc).lower(), exc
    else:
        raise AssertionError("update_obs_batch() did not raise on duplicate env indices")
    print("[PASS] update_obs_batch() raises ValueError on duplicate env indices")


def check_shrink_then_reappear_raises(install_stub=_install_stub):
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    model.update_obs_batch([_synthetic_xpl_obs(env_idx=env_idx) for env_idx in (0, 1, 2)])
    model.get_action_batch([0, 1, 2])
    model.update_obs_batch([_synthetic_xpl_obs(env_idx=env_idx) for env_idx in (0, 1)])  # env 2 finished
    model.get_action_batch([0, 1])
    try:
        model.update_obs_batch([_synthetic_xpl_obs(env_idx=env_idx) for env_idx in (0, 1, 2)])  # env 2 reappears
    except ValueError as exc:
        assert "2" in str(exc), exc
    else:
        raise AssertionError("update_obs_batch() did not raise when a shrunk-out env index reappeared")
    print("[PASS] update_obs_batch() raises when an environment reappears after shrinking out of a round")


def check_ordered_mismatch_raises(install_stub=_install_stub):
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    model.update_obs_batch([_synthetic_xpl_obs(env_idx=env_idx) for env_idx in (0, 1, 2)])
    try:
        model.get_action_batch([2, 1, 0])  # same set, wrong order
    except ValueError as exc:
        assert "2, 1, 0" in str(exc), exc
    else:
        raise AssertionError("get_action_batch() did not raise on a reordered env_idx_list")
    print("[PASS] get_action_batch() raises on an env_idx_list that does not match update_obs_batch()'s order")


def check_missing_and_cross_path_update_raise(install_stub=_install_stub):
    """get_action_batch before any update_obs_batch, and the two cross-path combinations with the
    single-env methods, must all fail fast rather than reading stale or absent state."""
    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    try:
        model.get_action_batch([0])
    except RuntimeError as exc:
        assert "update_obs_batch" in str(exc), exc
    else:
        raise AssertionError("get_action_batch() did not raise before any update_obs_batch() call")

    model.reset()
    model.update_obs(_synthetic_xpl_obs())
    try:
        model.get_action_batch([0])
    except RuntimeError as exc:
        assert "update_obs_batch" in str(exc), exc
    else:
        raise AssertionError("get_action_batch() did not raise after only update_obs() (cross-path)")

    model.reset()
    model.update_obs_batch([_synthetic_xpl_obs(env_idx=0)])
    try:
        model.get_action()
    except RuntimeError as exc:
        assert "update_obs" in str(exc), exc
    else:
        raise AssertionError("get_action() did not raise after only update_obs_batch() (cross-path)")

    print("[PASS] get_action_batch()/get_action() fail fast on missing or cross-path update calls")


def check_per_env_codec_independence(install_stub=_install_stub):
    """Two environments processed by the same batched Model instance must canonicalize their
    quaternion streams exactly as if each ran alone -- checked against the real
    `RoboDojoEvalCodec`, not a re-implementation of its canonicalization rule. One stream flips
    sign at the episode seed (qw < 0), the other does not (qw > 0), so a leak between the two
    environments' codec state would show up as a mismatch on at least one of them."""
    flipping_axis, flipping_theta_base = (1.0, 0.0, 0.0), 3.5  # qw < 0 at the episode seed
    constant_axis, constant_theta_base = (0.0, 1.0, 0.0), 0.3  # qw > 0 at the episode seed
    num_frames = 3

    def quaternion_stream(axis, theta_base):
        return [np.array(_unit_quaternion(axis, theta_base + 0.01 * frame)) for frame in range(num_frames)]

    def obs_with_left_quaternion(env_idx, quaternion):
        obs = _synthetic_xpl_obs(env_idx=env_idx)
        obs["state"]["left_ee_pose"] = np.concatenate([[0.0, 0.0, 0.0], quaternion]).astype(np.float32)
        return obs

    flipping_frames = quaternion_stream(flipping_axis, flipping_theta_base)
    constant_frames = quaternion_stream(constant_axis, constant_theta_base)

    gripper_key = _wan_mot_bon_model._GRIPPER_KEY  # noqa: SLF001
    reference_config = _robodojo_eval_codec.RoboDojoEvalCodecConfig(gripper_key=gripper_key)
    reference_flipping_codec = _robodojo_eval_codec.RoboDojoEvalCodec(reference_config)
    reference_constant_codec = _robodojo_eval_codec.RoboDojoEvalCodec(reference_config)
    expected_flipping_states = [
        reference_flipping_codec.encode_observation(obs_with_left_quaternion(0, frame))["state"][3:7]
        for frame in flipping_frames
    ]
    expected_constant_states = [
        reference_constant_codec.encode_observation(obs_with_left_quaternion(1, frame))["state"][3:7]
        for frame in constant_frames
    ]
    # Precondition: the fixture exercises both the flip and the pass-through path.
    assert expected_flipping_states[0][0] > 0.0
    assert expected_constant_states[0][0] > 0.0

    stub_policy = _StubPolicy(action_horizon=40, action_dim=16)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt")
    model = _wan_mot_bon_model.Model(cfg)
    model.reset()

    for round_index in range(num_frames):
        model.update_obs_batch(
            [
                obs_with_left_quaternion(0, flipping_frames[round_index]),
                obs_with_left_quaternion(1, constant_frames[round_index]),
            ]
        )
        model.get_action_batch([0, 1])

    actual_flipping_states = [
        stub_policy.infer_calls[2 * round_index]["state"][3:7] for round_index in range(num_frames)
    ]
    actual_constant_states = [
        stub_policy.infer_calls[2 * round_index + 1]["state"][3:7] for round_index in range(num_frames)
    ]

    for expected, actual in zip(expected_flipping_states, actual_flipping_states):
        np.testing.assert_array_equal(expected, actual)
    for expected, actual in zip(expected_constant_states, actual_constant_states):
        np.testing.assert_array_equal(expected, actual)

    print("[PASS] per-environment codecs canonicalize quaternions independently, matching a standalone codec")


def check_q_log_env_idx_field(install_stub=_install_stub):
    """Batched q-log entries (and stdout summary lines) carry env_idx; single-env ones omit it.
    Every entry -- batched or not -- carries the same process_run_id, since one Model instance
    (one server process) generates exactly one process_run_id in __init__ and reuses it for every
    entry it writes."""
    action_horizon, action_dim = 40, 16
    with tempfile.TemporaryDirectory() as tmp_dir:
        log_path = str(pathlib.Path(tmp_dir) / "q_log.jsonl")
        cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", bon_q_log_path=log_path)

        stub_policy = _StubPolicy(action_horizon, action_dim, with_q_values=True)
        install_stub(stub_policy)
        model = _wan_mot_bon_model.Model(cfg)

        model.reset()
        model.update_obs(_synthetic_xpl_obs())
        model.get_action()

        model.reset()
        model.update_obs_batch([_synthetic_xpl_obs(env_idx=0), _synthetic_xpl_obs(env_idx=1)])
        model.get_action_batch([0, 1])

        with open(log_path) as log_file:
            entries = [json.loads(line) for line in log_file]

    assert len(entries) == 3, f"expected 1 single-env + 2 batched q-log lines, got {len(entries)}: {entries}"
    assert "env_idx" not in entries[0], f"single-env q-log line must omit env_idx, got {entries[0]}"
    assert entries[1]["env_idx"] == 0, entries[1]
    assert entries[2]["env_idx"] == 1, entries[2]

    process_run_ids = {entry["process_run_id"] for entry in entries}
    assert len(process_run_ids) == 1, f"expected one shared process_run_id across all entries, got {entries}"

    print("[PASS] q-log entries carry env_idx under batched eval and omit it for single-env calls")
    print("[PASS] q-log entries from one Model instance share a single process_run_id")


class _FakeTaskEnv:
    """Minimal TASK_ENV double for driving `deploy.eval_one_episode_batch` without Isaac Sim.

    Tags every fetched observation with a strictly increasing `fetch` counter (one increment per
    `get_obs_batch` call, shared across every environment in that call) so a test can tell exactly
    which fetch reached the model, independent of how many discarded fetches happened in between.

    `finish_after_step` (env_idx -> the global `take_action_batch` call count at which that
    env_idx stops running) lets a test make one or more environments drop out of the running set
    mid-chunk rather than only at round boundaries -- exercising `eval_one_episode_batch`'s
    `active_batch_idx` re-indexing of `actions`/`env_idx_list`. Passing none (the default) keeps
    every environment running for the whole episode, as if the running set never shrank. The
    counter is global (shared across every env_idx), not per-env, so two envs finishing at
    different call counts is expressible but two envs finishing at the same call count share one
    threshold.
    """

    def __init__(
        self,
        env_idx_list: list[int],
        chunk_size: int,
        num_rounds: int,
        finish_after_step: dict[int, int] | None = None,
    ):
        self._env_idx_list = list(env_idx_list)
        self._chunk_size = chunk_size
        self._num_rounds = num_rounds
        self._round = 0
        self._step_in_round = 0
        self._fetch_counter = 0
        self._finish_after_step = dict(finish_after_step or {})
        self._finished_env_idx_set: set[int] = set()
        self._take_action_batch_call_count = 0
        self.get_obs_batch_calls = 0
        self.take_action_batch_calls: list[tuple[list[dict], list[int]]] = []

    def is_episode_end(self) -> bool:
        return self._round >= self._num_rounds

    def get_running_env_idx_list(self) -> list[int]:
        return [env_idx for env_idx in self._env_idx_list if env_idx not in self._finished_env_idx_set]

    def get_obs_batch(self, env_idx_list: list[int]) -> list[dict]:
        self.get_obs_batch_calls += 1
        fetch_index = self._fetch_counter
        self._fetch_counter += 1
        obs_list = []
        for env_idx in env_idx_list:
            obs = _synthetic_xpl_obs(env_idx=env_idx)
            obs["instruction"] = f"fetch={fetch_index} env={env_idx}"
            obs_list.append(obs)
        return obs_list

    def take_action_batch(self, current_action_list, env_idx_list) -> None:
        self._take_action_batch_call_count += 1
        self.take_action_batch_calls.append((list(current_action_list), list(env_idx_list)))
        for env_idx in env_idx_list:
            finish_step = self._finish_after_step.get(env_idx)
            if finish_step is not None and self._take_action_batch_call_count >= finish_step:
                self._finished_env_idx_set.add(env_idx)
        self._step_in_round += 1
        if self._step_in_round >= self._chunk_size:
            self._round += 1
            self._step_in_round = 0


class _FakeModelClient:
    """Minimal model_client double: dispatches `call(func_name=..., obs=...)` onto `model`,
    mirroring `model_server.py`'s generic dispatch (`method(obs)` when a payload is present,
    `method()` otherwise)."""

    def __init__(self, model):
        self._model = model
        self.update_obs_batch_calls = 0

    def call(self, *, func_name: str, obs=None):
        if func_name == "update_obs_batch":
            self.update_obs_batch_calls += 1
        method = getattr(self._model, func_name)
        return method(obs) if obs is not None else method()


def check_driver_loop_fetches_every_step_ships_once(install_stub=_install_stub):
    """Drives the real, amended `deploy.eval_one_episode_batch` against a fake TASK_ENV/
    model_client and proves it still fetches an observation on every simulated step (video
    streaming / end-frame capture side effects) while shipping (and the model consuming) only the
    single observation immediately preceding each `get_action_batch` call."""
    action_horizon, action_dim = 40, 16
    execute_horizon = 3
    num_rounds = 3
    env_idx_list = [0, 1]

    stub_policy = _StubPolicy(action_horizon, action_dim)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", execute_horizon=execute_horizon)
    model = _wan_mot_bon_model.Model(cfg)

    fake_task_env = _FakeTaskEnv(env_idx_list, chunk_size=execute_horizon, num_rounds=num_rounds)
    fake_model_client = _FakeModelClient(model)

    _wan_mot_bon_deploy.eval_one_episode_batch(TASK_ENV=fake_task_env, model_client=fake_model_client)

    # One get_obs_batch() fetch per simulated step: execute_horizon steps per round (the top fetch
    # plus execute_horizon - 1 mid-chunk fetches), times num_rounds.
    expected_get_obs_batch_calls = num_rounds * execute_horizon
    assert fake_task_env.get_obs_batch_calls == expected_get_obs_batch_calls, (
        f"expected {expected_get_obs_batch_calls} get_obs_batch() calls (one per simulated step), "
        f"got {fake_task_env.get_obs_batch_calls}"
    )
    # update_obs_batch shipped only once per outer iteration -- not once per simulated step.
    assert fake_model_client.update_obs_batch_calls == num_rounds, (
        f"expected {num_rounds} update_obs_batch() RPCs (one per outer iteration), got "
        f"{fake_model_client.update_obs_batch_calls}"
    )

    # The observation actually consumed by inference must be the top-of-iteration fetch of each
    # round (fetch index round_index * execute_horizon), never one of the discarded mid-chunk ones.
    expected_prompts = [
        f"fetch={round_index * execute_horizon} env={env_idx}"
        for round_index in range(num_rounds)
        for env_idx in env_idx_list
    ]
    actual_prompts = [call["prompt"] for call in stub_policy.infer_calls]
    assert actual_prompts == expected_prompts, (
        f"model consumed the wrong observations; expected {expected_prompts}, got {actual_prompts}"
    )

    print("[PASS] eval_one_episode_batch fetches every step but ships/consumes only the intended one")


class _EnvTaggedStubPolicy:
    """Like `_StubPolicy`, but every returned action chunk is filled with the env index of the
    observation that produced it (read off the env-tagged prompt `_FakeTaskEnv` attaches), so a
    test can check that action content stays matched to the right env index through the driver's
    per-step re-indexing -- not just that the filtered `actions`/`env_idx_list` end up the same
    length. `decode_action_chunk` is a pure reshape (no renormalization), so a constant fill value
    survives decoding into every field of the returned action steps unchanged.
    """

    def __init__(self, action_horizon: int, action_dim: int):
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self.infer_calls = []

    def infer(self, obs):
        self.infer_calls.append(obs)
        env_idx = int(obs["prompt"].rsplit("env=", 1)[1])
        actions = np.full((self._action_horizon, self._action_dim), float(env_idx), dtype=np.float32)
        return {"actions": actions, "q_values": None, "selected_index": 0, "policy_timing": {"infer_ms": 0.0}}

    def reset(self):
        pass


def check_driver_loop_handles_mid_chunk_env_shrink(install_stub=_install_stub):
    """A regression in `eval_one_episode_batch`'s `active_batch_idx` re-indexing (which filters
    `actions` and `env_idx_list` in lockstep as environments finish) would either misalign a
    surviving environment's action with a different environment's index, or feed the model an env
    set the previous `update_obs_batch` call never authorized. `_FakeTaskEnv` here makes env 0
    finish partway through the first chunk (not at a chunk boundary), leaving env 1 -- at the
    surviving, non-zero list position -- as the sole environment for the rest of that chunk and
    for a full subsequent round, so both failure modes would be caught.
    """
    action_horizon, action_dim = 40, 16
    execute_horizon = 4
    num_rounds = 2
    env_idx_list = [0, 1]

    stub_policy = _EnvTaggedStubPolicy(action_horizon, action_dim)
    install_stub(stub_policy)
    cfg = _load_shipped_cfg(flow_checkpoint_dir="/nonexistent/flow-ckpt", execute_horizon=execute_horizon)
    model = _wan_mot_bon_model.Model(cfg)

    fake_task_env = _FakeTaskEnv(
        env_idx_list, chunk_size=execute_horizon, num_rounds=num_rounds, finish_after_step={0: 2}
    )
    fake_model_client = _FakeModelClient(model)

    _wan_mot_bon_deploy.eval_one_episode_batch(TASK_ENV=fake_task_env, model_client=fake_model_client)

    # (a) every take_action_batch() call's action content matches the env indices in that same
    # call -- a driver bug that kept the wrong action after filtering would show up as an env_idx
    # whose action content is tagged with a *different* env's index.
    for current_action_list, call_env_idx_list in fake_task_env.take_action_batch_calls:
        assert len(current_action_list) == len(call_env_idx_list), (
            f"action count {len(current_action_list)} != env_idx count {len(call_env_idx_list)} "
            f"in one take_action_batch() call"
        )
        for action, env_idx in zip(current_action_list, call_env_idx_list):
            np.testing.assert_array_equal(
                action["left_ee_pose"],
                np.full(7, float(env_idx), dtype=np.float32),
                err_msg=f"action tagged for env {env_idx} does not match that env's action content",
            )

    # env 0 must disappear from every take_action_batch() call from the point it finishes onward,
    # leaving env 1 as the sole surviving environment.
    finish_call_index = next(
        call_index
        for call_index, (_, call_env_idx_list) in enumerate(fake_task_env.take_action_batch_calls)
        if 0 not in call_env_idx_list
    )
    surviving_calls = fake_task_env.take_action_batch_calls[finish_call_index:]
    assert all(call_env_idx_list == [1] for _, call_env_idx_list in surviving_calls), (
        f"expected only env 1 in every take_action_batch() call after env 0 finished, got "
        f"{[call_env_idx_list for _, call_env_idx_list in surviving_calls]}"
    )

    # (b) the round after the shrink presents update_obs_batch() with exactly the surviving env
    # set; Model enforces that a batched round's env set may only shrink (see model.py), so a
    # driver bug that fed back a stale or reappearing index would have raised inside this call
    # instead of reaching here.
    assert len(stub_policy.infer_calls) == 3, (
        f"expected 2 inferences in round 0 (envs 0 and 1) + 1 in round 1 (env 1 only), got "
        f"{len(stub_policy.infer_calls)}"
    )
    assert stub_policy.infer_calls[-1]["prompt"].endswith("env=1"), stub_policy.infer_calls[-1]["prompt"]

    print("[PASS] eval_one_episode_batch keeps actions aligned to env indices across a mid-chunk shrink")


def main():
    check_missing_checkpoint_raises()
    check_value_pair_incoherence_raises()

    original_from_checkpoints = _bon.BestOfNMotPolicy.from_checkpoints
    try:
        check_bc_only_startup_does_not_raise()
        check_value_pair_both_set_ok()
        check_codec_action_space_validation_and_threading()
        check_diagnostic_rpc_retains_candidates_q_values_and_future()
        check_bad_q_log_path_raises_at_init()
        check_obs_to_action_data_path()

        check_batch_round_trip_and_action_shapes()
        check_single_vs_batch_equivalence()
        check_missing_env_idx_raises()
        check_duplicate_env_idx_raises()
        check_shrink_then_reappear_raises()
        check_ordered_mismatch_raises()
        check_missing_and_cross_path_update_raise()
        check_per_env_codec_independence()
        check_q_log_env_idx_field()
        check_driver_loop_fetches_every_step_ships_once()
        check_driver_loop_handles_mid_chunk_env_shrink()
    finally:
        _bon.BestOfNMotPolicy.from_checkpoints = original_from_checkpoints

    print("[SMOKE TEST] all checks passed")


if __name__ == "__main__":
    main()
