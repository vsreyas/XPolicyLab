#!/bin/bash
set -euo pipefail

# JAX must not be allowed to probe the GCE metadata server for a TPU backend on this GPU box (it
# hangs indefinitely) -- restrict to cuda/cpu. Isaac Sim shares this box's single GPU with the
# policy server, so XLA is capped well under the whole device rather than the 0.9 used by
# standalone JAX training runs. 0.35 was sized for BC-only (one resident fp32 flow model);
# num_samples > 1 keeps a SECOND resident fp32 model (the value expert) and likely needs more --
# override via WAN_MOT_BON_XLA_MEM_FRACTION rather than editing this default (see README).
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_MEM_FRACTION="${WAN_MOT_BON_XLA_MEM_FRACTION:-0.35}"

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
VENDOR_DIR="${SCRIPT_DIR}/_vendor"

policy_name="$(basename "${SCRIPT_DIR}")"
deploy_config_name="${WAN_MOT_BON_DEPLOY_CONFIG:-deploy.yml}"
if [[ "${deploy_config_name}" == */* || "${deploy_config_name}" != *.yml ]]; then
    echo "[SERVER][ERROR] WAN_MOT_BON_DEPLOY_CONFIG must name a .yml file in ${SCRIPT_DIR}; got ${deploy_config_name}" >&2
    exit 1
fi
yaml_file="${SCRIPT_DIR}/${deploy_config_name}"
if [[ ! -f "${yaml_file}" ]]; then
    echo "[SERVER][ERROR] deploy config does not exist: ${yaml_file}" >&2
    exit 1
fi

# Unlike every other adapter in this repo, wan_mot_bon's server process is NOT a policy conda env:
# it always execs batch_value_learning's own uv-managed venv python in-process (user-approved
# design -- the policy code lives there, not in a RoboDojo-side env). arg 8 is still accepted so
# eval.sh's 10-positional-arg contract stays byte-compatible with every other adapter; it is unused.
echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}, config=${yaml_file}"
echo "[SERVER] policy_conda_env argument (${policy_conda_env}) is ignored: this adapter always uses the batch_value_learning venv."

BVL_ROOT="${BVL_ROOT:-/home/sreyasv/Projects/batch_value_learning}"
PYTHON_BIN="${BVL_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "[SERVER][ERROR] batch_value_learning venv python not found/executable: ${PYTHON_BIN}" >&2
    echo "[SERVER][ERROR] see ${SCRIPT_DIR}/install.sh" >&2
    exit 1
fi

# _ROBODOJO_LOCAL (batch_value_learning's src/openpi/training/config.py) resolves norm stats from
# checkpoint_dir/assets/<asset_id> at serving time (policy_config.create_trained_policy), not from
# any relative deploy-config path, so this cd is not required by that path today. It is cheap
# insurance anyway: cd into the repo whose relative paths (e.g. a relative flow_checkpoint_dir a
# future deploy.yml override might pass) are meant to resolve against, rather than leaving them to
# resolve against whatever directory eval.sh happened to be invoked from.
cd "${BVL_ROOT}"

# BENCH_ROOT makes the `XPolicyLab` (and, via XPL_ROOT auto-inserted at sys.path[0] by running the
# script directly, `client_server`) packages importable without pip-installing XPolicyLab into the
# batch_value_learning venv, which this adapter deliberately never does. VENDOR_DIR fills the one
# gap that venv currently has -- msgpack_numpy, vendored --no-deps at _vendor/ (see install.sh) so
# it carries no numpy copy of its own to shadow the venv's. It goes LAST on PYTHONPATH: it exists
# only to supply the one missing module, never to take precedence over a real venv package.
exec env \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}:${VENDOR_DIR}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    "${PYTHON_BIN}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}"
