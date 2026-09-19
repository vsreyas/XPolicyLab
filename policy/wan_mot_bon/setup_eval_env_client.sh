#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
BVL_ROOT="${BVL_ROOT:-/home/sreyasv/Projects/batch_value_learning}"

policy_name="$(basename "${SCRIPT_DIR}")"
deploy_config_name="${WAN_MOT_BON_DEPLOY_CONFIG:-deploy.yml}"
if [[ "${deploy_config_name}" != "$(basename "${deploy_config_name}")" || "${deploy_config_name}" != *.yml ]]; then
    echo "WAN_MOT_BON_DEPLOY_CONFIG must be a .yml basename, got: ${deploy_config_name}" >&2
    exit 2
fi
yaml_file="${XPL_ROOT}/policy/${policy_name}/${deploy_config_name}"
if [[ ! -f "${yaml_file}" ]]; then
    echo "Deploy config not found: ${yaml_file}" >&2
    exit 2
fi

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}, config=${yaml_file}"

# utils/setup_env_client.sh (shared, unmodified) dispatches to run_{debug,sim,real}_env_client.sh,
# every one of which does `conda activate ${eval_env_conda_env}`. Every shell on this box carries
# an ambient VIRTUAL_ENV pointing at batch_value_learning's venv (see setup_eval_policy_server.sh's
# docstring); left set, it would leak into that conda activation. Unset it here, at the one point
# in the chain this adapter owns, rather than relying on the caller's shell to have cleared it.
#
# ROBODOJO_DEPLOY_CONFIG_NAME is the generic channel RoboDojo's src/eval_client/main.py reads to
# pick an alternate deploy.yml profile (e.g. deploy_diagnostics.yml); WAN_MOT_BON_DEPLOY_CONFIG
# above is this adapter's own selector and must not leak into RoboDojo's generic code, so translate
# it here, at the one point this adapter owns, rather than teaching main.py the adapter-specific
# name. Plain env inheritance carries it through setup_env_client.sh -> run_*_env_client.sh ->
# scripts/eval_policy.sh -> main.py (the same mechanism ROBODOJO_RUN_ID/ROBODOJO_NUM_ENVS already
# rely on), and main.py's own os.execv self-restart preserves it too.
env -u VIRTUAL_ENV -u VIRTUAL_ENV_PROMPT \
    PYTHONPATH="${BVL_ROOT}/src:${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    ROBODOJO_DEPLOY_CONFIG_NAME="${deploy_config_name}" \
    bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
