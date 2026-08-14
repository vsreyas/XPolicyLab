"""XPolicyLab adapter for batch_value_learning's best-of-N MoT policy.

Composes two already-built batch_value_learning components (both imported, never reimplemented
here — see each module for its own contract):

  - `openpi.policies.robodojo_eval_codec.RoboDojoEvalCodec` converts between XPolicyLab's live
    per-step observation dict and the MoT model's `observation_video`/`state`/`prompt` inputs, and
    inverts a predicted action chunk back into the live per-arm action dicts.
  - `openpi.policies.best_of_n_mot_policy.BestOfNMotPolicy` runs the flow-BC action expert (and,
    optionally, a value expert for best-of-N scoring) and returns the selected action chunk.

There is no adapter-side prompt-embedding lookup: the flow config's own input transforms already
run a `PromptTextEmbeddingLookup` over `deploy.yml`'s `text_embeddings_dirs` (threaded through via
`BestOfNMotPolicy.from_checkpoints(text_embeddings_dirs=...)`, which replaces — not merges with —
the flow config's registered store), and unconditionally overwrite `data["text_embeddings"]`
inside `infer()`. A second, adapter-side lookup here would just be clobbered; see
`best_of_n_mot_policy`'s module docstring for `_with_text_embeddings_dirs`.

This module only wires those two together; it holds no modeling logic of its own.
"""

from typing import Any

import numpy as np
from XPolicyLab.model_template import ModelTemplate

from openpi.policies import best_of_n_mot_policy as _bon
from openpi.policies import robodojo_eval_codec as _codec

# The live protocol's per-arm gripper field is `{prefix}ee_joint_state` (confirmed against
# env/observation_manager/obs_manager.py's `robot_manager.process_name(robot.gripper_name)` output
# and env/robot_manager/robot_manager.py's `validate_action_dict` expected-key table in
# src/eval_client/eval_env.py, both in the RoboDojo repo) — not `RoboDojoEvalCodecConfig`'s own
# `gripper_key` default of `"gripper_state"`, which its module docstring flags as an open question.
_GRIPPER_KEY = "ee_joint_state"


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        self.model_cfg = model_cfg

        action_type = model_cfg.get("action_type")
        if action_type is not None and action_type != "ee":
            raise ValueError(
                f"wan_mot_bon only supports action_type='ee' (the MoT model's trained action space "
                f"is end-effector pose + gripper); got action_type={action_type!r}."
            )

        flow_train_config = model_cfg.get("flow_train_config")
        flow_checkpoint_dir = model_cfg.get("flow_checkpoint_dir")
        if not flow_train_config or not flow_checkpoint_dir:
            raise ValueError(
                "wan_mot_bon requires both 'flow_train_config' and 'flow_checkpoint_dir' to be set "
                "in deploy.yml (flow_checkpoint_dir is null by default and must be pointed at a real "
                f"checkpoint directory before serving). Got flow_train_config={flow_train_config!r}, "
                f"flow_checkpoint_dir={flow_checkpoint_dir!r}."
            )

        value_train_config = model_cfg.get("value_train_config")
        value_checkpoint_dir = model_cfg.get("value_checkpoint_dir")
        if bool(value_train_config) != bool(value_checkpoint_dir):
            raise ValueError(
                "wan_mot_bon requires 'value_train_config' and 'value_checkpoint_dir' to be set "
                "together in deploy.yml (both or neither; leave both null for BC-only mode). Got "
                f"value_train_config={value_train_config!r}, value_checkpoint_dir={value_checkpoint_dir!r}."
            )

        bon_num_samples = int(model_cfg.get("bon_num_samples", 1))
        bon_selection = model_cfg.get("bon_selection", "argmax")
        bon_softmax_temperature = float(model_cfg.get("bon_softmax_temperature", 1.0))

        text_embeddings_dirs = model_cfg.get("text_embeddings_dirs")
        if not text_embeddings_dirs:
            raise ValueError(
                "wan_mot_bon requires a non-empty 'text_embeddings_dirs' list in deploy.yml (the "
                "precomputed Wan2.2 text-embedding store(s) to look prompts up in)."
            )

        execute_horizon = model_cfg.get("execute_horizon")
        if execute_horizon is not None:
            execute_horizon = int(execute_horizon)
            if execute_horizon <= 0:
                raise ValueError(f"execute_horizon must be a positive integer or null, got {execute_horizon}")
        self._execute_horizon = execute_horizon

        seed = model_cfg.get("seed")

        self._codec = _codec.RoboDojoEvalCodec(_codec.RoboDojoEvalCodecConfig(gripper_key=_GRIPPER_KEY))
        self._policy = _bon.BestOfNMotPolicy.from_checkpoints(
            flow_train_config,
            flow_checkpoint_dir,
            # Pass the value pair only when a checkpoint dir is actually set: the coherence check
            # above already guarantees value_checkpoint_dir set <=> value_train_config set, so this
            # is equivalent to passing both unconditionally, but it stays correct even if that
            # invariant is ever loosened above (from_checkpoints itself still fail-fasts on a
            # name-without-dir or dir-without-name split).
            value_config_name=value_train_config if value_checkpoint_dir else None,
            value_checkpoint_dir=value_checkpoint_dir if value_checkpoint_dir else None,
            num_samples=bon_num_samples,
            selection=bon_selection,
            softmax_temperature=bon_softmax_temperature,
            seed=int(seed) if seed is not None else 0,
            text_embeddings_dirs=tuple(text_embeddings_dirs),
        )

        self._latest_obs: dict[str, Any] | None = None
        print(
            f"[Model] wan_mot_bon initialized: flow={flow_train_config!r}, value={value_train_config!r}, "
            f"num_samples={bon_num_samples}, execute_horizon={self._execute_horizon!r}"
        )

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._latest_obs = obs

    def get_action(self) -> list[dict[str, Any]]:
        if self._latest_obs is None:
            raise RuntimeError("get_action() called before update_obs(); no observation to act on")

        encoded = self._codec.encode_observation(self._latest_obs)
        # No adapter-side embedding lookup: BestOfNMotPolicy.infer()'s own input transform runs a
        # PromptTextEmbeddingLookup over deploy.yml's text_embeddings_dirs (threaded through at
        # construction) and raises KeyError itself on an unknown prompt.
        result = self._policy.infer(encoded)
        decoded_steps = self._codec.decode_action_chunk(result["actions"])

        horizon = len(decoded_steps) if self._execute_horizon is None else self._execute_horizon
        if horizon > len(decoded_steps):
            raise ValueError(
                f"execute_horizon={horizon} exceeds the model's action_horizon={len(decoded_steps)}"
            )
        return [self._wrap_action_step(step) for step in decoded_steps[:horizon]]

    def reset(self) -> None:
        self._codec.reset()
        self._policy.reset()
        self._latest_obs = None

    def _wrap_action_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Match the live protocol's array-valued action fields.

        `RoboDojoEvalCodec.decode_action_chunk` returns the gripper value as a bare Python float
        (its own docstring: `"{prefix}gripper_state" (a Python float)`), but
        `src/eval_client/eval_env.py`'s `validate_action_dict` requires every action-dict value to be
        1-D array-like (`np.asarray(value).ndim == 1`) matching `ee_dim` (1 for `arx_x5`) — a bare
        float has `ndim == 0` and would be rejected. The 7-D `ee_pose` values are already arrays and
        pass through unchanged.
        """
        wrapped: dict[str, Any] = {}
        for key, value in step.items():
            if key.endswith(_GRIPPER_KEY):
                wrapped[key] = np.asarray([value], dtype=np.float32)
            else:
                wrapped[key] = np.asarray(value, dtype=np.float32)
        return wrapped
