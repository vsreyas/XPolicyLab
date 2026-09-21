"""XPolicyLab `wan_mot_bon` adapter package.

Deliberately has no eager `from .deploy import *` / `from .model import *` (unlike most sibling
adapters' `try/except ImportError: pass` template -- see `XPolicyLab/policy/FastWAM/__init__.py`
for the same fix applied there first). This package is imported by TWO different processes in TWO
different Python environments, and an eager import here would either load the wrong one into the
wrong process or silently swallow a real dependency failure:

- RoboDojo's Isaac Sim client (`src/eval_client/eval_env.py`'s `__import__(f"...{policy_name}.deploy",
  fromlist=[...])`) imports `.deploy` directly, under a Python 3.11 conda env with no JAX installed.
- The policy server (`XPolicyLab/setup_policy_server.py`'s `eval_function_decorator`, via
  `importlib.import_module(f"...{policy_name}.model")` + `getattr(module, "Model")`, running in
  `batch_value_learning`'s JAX venv) imports `.model` directly and reads `Model` off THAT submodule.

Neither consumer reads `Model`/`eval_one_episode`/etc. off this PACKAGE -- both import the
submodule directly and read attributes off it -- so this file only needs to mark the directory as
a package. Importing any submodule always executes its parent package's `__init__.py` first, so an
eager `from .model import *` here would drag `openpi.policies.best_of_n_mot_policy` (and JAX) into
the Isaac Sim process the moment `.deploy` is imported: it crashes outright under the sim env's
Python 3.11 (JAX/openpi are 3.12-only there), and even where it didn't crash, it would violate the
client/server split `model.py`'s server-side code depends on. No module-level `__getattr__` either
-- nothing here needs lazy package-level re-exports; add one only if a genuine consumer does.
"""
