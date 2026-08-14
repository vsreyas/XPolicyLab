#!/bin/bash
set -euo pipefail

# No-op by design: unlike every other adapter, wan_mot_bon's policy code and all its dependencies
# live in batch_value_learning's own uv-managed venv (/home/sreyasv/Projects/batch_value_learning/
# .venv), not in a conda env this script would create/populate. That venv is expected to already
# exist (`uv sync` inside batch_value_learning) and is never modified by this repo's tooling.
#
# msgpack_numpy (imported at module level by client_server/ws/protocol/codec.py, so the ws policy
# server cannot construct one without it) is not installed into that venv, and this script still
# deliberately never does that. It is no longer a hard stop, though: it is vendored, --no-deps, at
# ./_vendor/msgpack_numpy.py -- a --no-deps install means no numpy copy ships alongside it to
# shadow the venv's own numpy -- and setup_eval_policy_server.sh appends _vendor/ to PYTHONPATH
# (last, so it only fills this one gap and never shadows a real venv package) to make it
# importable. Do not add anything else to _vendor/, and do not reinstall msgpack_numpy with deps.
#
# This vendoring is a stopgap, not the durable fix: adding msgpack-numpy as a real
# batch_value_learning dependency (`uv add msgpack-numpy` in that project's own pyproject.toml) is
# pending a user decision, since that repo is outside this adapter's write scope.
#
# Everything else setup_policy_server.py's websocket path imports (websockets, msgpack, pydantic,
# numpy, opencv-python, pyyaml) was confirmed importable from that venv's python at the time this
# adapter was built.
echo "[INSTALL] wan_mot_bon has nothing to install: it runs entirely inside the existing"
echo "[INSTALL] batch_value_learning venv (/home/sreyasv/Projects/batch_value_learning/.venv)."
echo "[INSTALL] msgpack_numpy is not installed in that venv; it is vendored at ./_vendor and"
echo "[INSTALL] added to PYTHONPATH by setup_eval_policy_server.sh instead. A durable fix (adding"
echo "[INSTALL] msgpack-numpy to batch_value_learning's own dependencies) is pending a user decision."
