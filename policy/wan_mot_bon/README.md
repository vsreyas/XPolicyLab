# wan_mot_bon

**Contributor:** RoboDojo Team | **Paper:** Not applicable — internal batch_value_learning adapter | **arXiv:** Not applicable | **Original code:** `batch_value_learning` (`src/openpi/policies/best_of_n_mot_policy.py`, `src/openpi/policies/robodojo_eval_codec.py`, `src/openpi/video_prediction/text_embedding_lookup.py`)

`wan_mot_bon` serves batch_value_learning's best-of-N Wan MoT (mixture-of-transformers) policy to RoboDojo: a flow-matching action expert samples `bon_num_samples` candidate 40-step action chunks from the current observation, an optional value expert scores them, and the best chunk (or the sole candidate, in BC-only mode) is returned. `model.py` is a thin composition of three already-built batch_value_learning components — it holds no modeling logic itself; see their own docstrings for the loading/inference contract.

**Eval-only submission**: `process_data.sh` / `train.sh` are intentionally absent. Data conversion and training for this checkpoint family live entirely in `batch_value_learning` (`scripts/train_value_function.py`, `scripts/train.py`, `src/openpi/training/config.py`'s `wan_robodojo_mot_*` configs), not in this repo.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Unlike every other adapter here, `wan_mot_bon` does not install into (or need) a policy conda env: the policy server always execs `batch_value_learning`'s own uv-managed venv python directly (`/home/sreyasv/Projects/batch_value_learning/.venv/bin/python`), in-process. `install.sh` is a documentation-only no-op — see it for a **hard stop as shipped**: that venv is missing `msgpack_numpy` (`msgpack-numpy` on PyPI/uv), imported at module level by `client_server/ws/protocol/codec.py`, so the websocket policy server cannot even construct until it is installed there (`uv add msgpack-numpy && uv sync` from the `batch_value_learning` checkout).

```bash
cd XPolicyLab/policy/wan_mot_bon
bash install.sh   # prints the missing-dependency note; nothing to run otherwise
```

The env-client side (RoboDojo/Isaac Sim) uses a normal RoboDojo conda env, same as every other adapter.

## Data Processing / Training

Not supported from this repo — see "Eval-only submission" above.

## Evaluation

```bash
cd XPolicyLab/policy/wan_mot_bon
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_placeholder> <eval_env_conda_env>

# Example
bash eval.sh RoboDojo stack_bowls wan_mot_bon arx_x5 ee 0 0 0 unused <eval_env_conda_env>
```

`action_type` must be `ee` — this adapter's codec only encodes/decodes end-effector pose + gripper actions (the 16-D `[left_pose(7), left_gripper(1), right_pose(7), right_gripper(1)]` "quat16" layout the MoT model was trained on); `Model.__init__` raises if any other value is passed. It targets `env_cfg_type=arx_x5` (the `dual_x5` robot: 2 arms, 1-D gripper each) specifically — action dimensions are fixed by the trained model's action space rather than looked up from `get_robot_action_dim_info(env_cfg_type)` (see "Deviations" below).

Argument 9 (`policy_env_placeholder`) is accepted only to keep the standard 10-positional-arg `eval.sh` contract byte-compatible with every other adapter; `setup_eval_policy_server.sh` ignores it and always execs the batch_value_learning venv.

`EVAL_ENV_TYPE=debug` runs the offline wiring check (no simulator); leave it unset or set `EVAL_ENV_TYPE=sim` for RoboDojo simulation. For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [Deployment Flow](../../README.md#-deployment-flow).

## Configuration (`deploy.yml`)

Beyond the standard key set (see [CONTRIBUTING.md](../../CONTRIBUTING.md)), this adapter adds:

| Key | Default | Meaning |
| --- | --- | --- |
| `flow_train_config` | `wan_robodojo_mot_flow_bc` | Registered openpi config name for the flow-BC action expert (`predict_actions=True`, `expert_video_conditioning="none"`). |
| `flow_checkpoint_dir` | `null` | Checkpoint directory for the flow expert. **Required** — `Model.__init__` raises a clear error if left unset. |
| `value_train_config` | `wan_robodojo_mot_value` | Registered openpi config name for the value expert. Only loaded when `value_checkpoint_dir` is also set. |
| `value_checkpoint_dir` | `null` | Checkpoint directory for the value expert. Leave both value keys `null` for BC-only mode (`bon_num_samples` must then be `1`). |
| `bon_num_samples` | `1` | Number of action chunks sampled per inference call. `> 1` requires both value keys set. |
| `bon_selection` | `argmax` | `argmax` or `softmax` over the per-candidate value estimates. |
| `bon_softmax_temperature` | `1.0` | Temperature for `softmax` selection; unused for `argmax`. |
| `text_embeddings_dirs` | `[/home/sreyasv/data/RoboDojo/wan22_text_embeddings_seq64]` | List of precomputed Wan2.2 text-embedding store directories (`PromptTextEmbeddingLookup`); later entries override earlier ones on prompt collision. This box's store covers 45 of 54 eval tasks today — append `/home/sreyasv/data/RoboDojo/wan22_text_embeddings_seq64_eval_tasks` here once it exists for the remaining 5, rather than replacing the first entry. A prompt missing from every configured store raises at inference time (fail-fast; no silent fallback). |
| `execute_horizon` | `null` | How many steps of the sampled 40-step action chunk `get_action()` returns (the replan cadence). `null` returns the full chunk — one inference call per 40 env steps. **This default is a starting point, not a tuned value** — a shorter `execute_horizon` replans more often (fresher observations, more inference calls); revisit once real eval numbers exist. |

The standard `seed` key (already in the base key set) also seeds `BestOfNMotPolicy`'s internal sampling rng — no separate key for this.

## Notes

- **Batch eval is not supported.** `eval_batch` must stay `false`: `Model` implements only `update_obs`/`get_action`/`reset`, not `update_obs_batch`/`get_action_batch` — `BestOfNMotPolicy` has no batched-across-environments inference path, only per-observation best-of-N sampling. Calling the batch methods raises `NotImplementedError` (inherited from `ModelTemplate`).
- **Gripper key.** `RoboDojoEvalCodec`'s own default `gripper_key` (`"gripper_state"`) does not match the live protocol; `model.py` overrides it to `"ee_joint_state"` (confirmed against `env/observation_manager/obs_manager.py` and `src/eval_client/eval_env.py`'s `validate_action_dict` in the RoboDojo repo, and cross-checked against `policy/H_RDT/model.py`'s use of the same convention via `unpack_robot_state`).
- **Quaternion normalization.** The codec does not renormalize predicted quaternions to unit length, and this adapter does not add that itself. The RoboDojo env's action-consumption path (`utils/transformer.py`'s `pose_to_matrix` via `scipy.spatial.transform.Rotation.from_quat`, and `env/planner_manager/curobo_planner.py`'s `_trans_from_world_to_base` via `transforms3d.quaternions.quat2mat`/`mat2quat`) normalizes internally regardless of input scale — verified empirically (see this adapter's build report) — so no renormalization is needed on the wire.
- **Action dimensions are hard-coded**, not derived from `get_robot_action_dim_info(env_cfg_type)`: the trained MoT model always emits the fixed 16-D dual-arm quat16 layout, independent of `env_cfg_type`. This is a deliberate scope limitation for a single-robot-family adapter, not an oversight — flagged here per `CONTRIBUTING.md`'s dimension-lookup convention.
- **Gripper units are UNVERIFIED, not confirmed.** The live wire's gripper value is a `[0, 1]`-normalized opening fraction (`env/observation_manager/obs_manager.py` normalizes it into `[0, 1]` before writing `state`; `src/eval_client/eval_env.py`'s `take_action_batch` does `np.clip(val, 0, 1)` then rescales by `robot.gripper_scale` — both in the RoboDojo repo). This adapter passes that `[0, 1]` value straight into `state[7]`/`state[15]` and back out unchanged. Whether the *training* data (`scripts/convert_robodojo_lerobot_v30_to_v21.py` in `batch_value_learning`) stored the gripper in that same `[0, 1]` convention or in raw joint units was not established while building this adapter — the converter treats the gripper generically as "the last scalar of the arm block" with no unit-specific comment, and no RoboDojo demonstration-collection script was available in this checkout to trace the source convention. If the training data used raw units, `np.clip(..., 0, 1)` at the env would turn the gripper into effectively bang-bang while every shape/key check here still passes silently. Verify this before trusting gripper behavior in eval.
