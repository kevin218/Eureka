"""Install the generated Eureka! environment on Intel macOS."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from packaging.requirements import Requirement
from ruamel.yaml import YAML


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conda-executable", choices=["conda", "micromamba"],
                        default="conda")
    parser.add_argument("--name", default="eureka")
    args = parser.parse_args()

    yaml = YAML(typ="safe")
    environment = yaml.load(
        Path(__file__).resolve().parents[1] / "environment.yml")
    conda_deps = []
    pip_deps = []
    transit_deps = []
    for dependency in environment["dependencies"]:
        if not isinstance(dependency, dict) or "pip" not in dependency:
            conda_deps.append(dependency)
            continue
        for requirement in dependency["pip"]:
            name = Requirement(requirement).name
            if name == "celerite2":
                # Conda-forge provides an Intel build, but no arm64 build.
                conda_deps.append(requirement)
            elif name in ("batman-package", "catwoman"):
                transit_deps.append(requirement)
            else:
                pip_deps.append(requirement)

    # Install the compiled dependencies before running pip so Batman and
    # Catwoman can build against the environment's NumPy 2.
    environment["dependencies"] = [*conda_deps, "python=3.12"]
    environment["platforms"] = ["osx-64"]
    if "nodefaults" not in environment["channels"]:
        environment["channels"].append("nodefaults")
    conda = args.conda_executable
    python = [conda, "run", "--name", args.name, "python"]

    with tempfile.TemporaryDirectory() as directory:
        spec = Path(directory) / "environment.yml"
        yaml.dump(environment, spec)
        subprocess.run(
            [conda, "env", "create", "--yes", "--platform", "osx-64",
             "--name", args.name, "--file", str(spec)], check=True)

    prefix = subprocess.check_output(
        [*python, "-c", "import sys; print(sys.prefix)"], text=True).strip()
    if Path(prefix).name != args.name:
        raise RuntimeError(f"Expected environment {args.name}, got {prefix}")

    build_env = dict(os.environ)
    build_env["CFLAGS"] = (build_env.get("CFLAGS", "")
                           + " -fgnu89-inline").strip()
    subprocess.run(
        [*python, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
         "--no-cache-dir", "--no-binary=batman-package,catwoman",
         *transit_deps], env=build_env, check=True)
    subprocess.run([*python, "-m", "pip", "install", *pip_deps], check=True)


if __name__ == "__main__":
    main()
