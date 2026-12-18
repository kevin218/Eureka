"""Configure the shared JAX backend before importing Stage 5 models."""
import multiprocessing
import os
import shlex

# JAX is required by the model implementations used by both fitter families.
# XLA reads this option when initializing the backend.
flags = os.environ.get("XLA_FLAGS", "")
device_flag = "--xla_force_host_platform_device_count"
# XLA also accepts a filename containing flags. Leave that form intact.
if not flags.strip() or flags.lstrip().startswith("-"):
    if not any(flag.split("=")[0] == device_flag
               for flag in shlex.split(flags)):
        ncpu = multiprocessing.cpu_count()
        os.environ["XLA_FLAGS"] = f"{flags} {device_flag}={ncpu}".strip()

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
