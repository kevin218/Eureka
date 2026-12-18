
Installation
============

Installation methods
--------------------

``Eureka!`` should currently be installed directly from the GitHub repository.
PyPI installation is not currently supported because some runtime dependencies
are still installed from GitHub or other pip-only sources.

There are two supported installation routes:

- Install directly from GitHub with ``pip``.
- Create the repository-managed conda environment from the generated
  ``environment.yml`` file, then install ``Eureka!`` into that environment.
  Intel Macs use the ``environment-osx-64.yml`` bootstrap environment.

The examples below use the ``v1.5`` tag. If you prefer a different branch or
tag, substitute that ref in the Git URL shown below.

On an Intel Mac, use the :ref:`Intel macOS installation <intel-macos-install>`
below for versions that include JAX-based Stage 5 fitting. Conda-forge
provides Intel builds of JAX and jaxlib, which are required because JAX
stopped publishing Intel macOS wheels starting with version 0.5. See the
`JAX 0.5.0 release notes <https://docs.jax.dev/en/latest/changelog.html#jax-0-5-0-jan-17-2025>`_.

If you are using a macOS device with an Apple Silicon processor (for example,
M1), you may need to use the ``environment.yml`` route below because some pip
dependencies have been reported to fail to build on that platform.

For the current testing/support expectations, including the tested
``oldest-practical`` recipe and how it differs from declared metadata ranges,
see the :doc:`dependency policy <dependency_policy>` page.


Initial environment preparation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
It is **strongly** recommended that you install ``Eureka!`` in a fresh
``conda`` environment, since previously installed packages can introduce
dependency conflicts. You can install a lightweight version of conda at
`this link <https://docs.conda.io/en/latest/miniconda.html>`_. Once conda is
installed, create a new environment with:

.. code-block:: bash

	conda create -n eureka python=3.12
	conda activate eureka

If you use the repository ``environment.yml`` route below, the environment
creation command will create the environment for you.

Option 1) Install directly from GitHub with ``pip``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once your environment is active, install ``Eureka!`` directly from GitHub with
``pip``:

.. code-block:: bash

	python -m pip install "eureka-bang[jwst] @ git+https://github.com/kevin218/Eureka.git@v1.5"

To install from a branch or a different tag, append the desired Git ref with
``@``. For example:

.. code-block:: bash

	python -m pip install "eureka-bang[jwst] @ git+https://github.com/kevin218/Eureka.git@mybranchname"
	python -m pip install "eureka-bang[jwst] @ git+https://github.com/kevin218/Eureka.git@v1.3"

In order to use any of the demo ECF files, follow the instructions in the
:ref:`Demos <demos>` section of the :ref:`Quickstart <quickstart>` page.


Optional dependency groups
~~~~~~~~~~~~~~~~~~~~~~~~~~

``Eureka!`` defines several optional dependency groups in ``pyproject.toml``:

- ``jwst`` installs the packages needed to run Stages 1 and 2 on JWST data.
- ``hst`` installs the packages needed to run Stage 3 on HST/WFC3 data.
- ``jaxns`` installs the dependencies needed for JAX-based nested sampling
  in Stage 5.
- ``docs`` installs the dependencies needed to build the documentation.
- ``test`` installs the local test tooling.
- ``jupyter`` installs Jupyter and notebook-related tooling.
- ``dev`` installs packaging and environment-generation tools used for project
  maintenance.

The ``jwst`` group is strongly recommended for JWST users.

You can combine groups as needed. For example:

.. code-block:: bash

	python -m pip install "eureka-bang[jwst,hst] @ git+https://github.com/kevin218/Eureka.git@v1.5"
	python -m pip install "eureka-bang[jwst,test,docs] @ git+https://github.com/kevin218/Eureka.git@v1.5"

Installing with the repository ``environment.yml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The repository also includes an ``environment.yml`` file for users who want the
repository-managed conda environment. This file is generated from
``pyproject.toml`` and should not be edited manually. It currently constrains
the repository-managed conda environment to Python 3.11-3.14 on
``linux-64`` and native Apple Silicon (``osx-arm64``) for versions that
include JAX support.

This route is especially useful for contributors and for users who want the
repository-managed environment. To install this way:

.. code-block:: bash

	git clone -b v1.5 https://github.com/kevin218/Eureka.git
	cd Eureka
	conda env create --file environment.yml
	conda activate eureka
	python -m pip install --no-deps .

.. _intel-macos-install:

Installing on Intel macOS
~~~~~~~~~~~~~~~~~~~~~~~~

For Intel Macs (``osx-64``), create the Python 3.12 bootstrap environment
from ``environment-osx-64.yml``, which includes the conda-forge builds of
JAX, jaxlib, and celerite2. Install the Xcode Command Line Tools
(``xcode-select --install``) if they are missing. With the desired version
of the Eureka! repository cloned, run:

.. code-block:: bash

	conda env create --file environment-osx-64.yml
	conda activate eureka
	CFLAGS="${CFLAGS:-} -fgnu89-inline" python -m pip install --no-build-isolation \
	    --no-deps --no-cache-dir --no-binary=batman-package,catwoman \
	    batman-package "catwoman>=1.1.0"
	python -m pip install ".[jwst,hst,jaxns]"

The Batman and Catwoman extensions are compiled against NumPy in the
active environment to ensure compatibility with NumPy 2. The extra
compiler flag allows their C inline functions to link on Intel macOS.
Adjust the optional extras in the final command as needed.

Upgrading your Eureka! installation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The safest and most reliable way to upgrade ``Eureka!`` is to create a fresh
environment and reinstall the desired version there. Trying to mutate an older
environment in place can lead to dependency mismatches, and we cannot provide
support for upgrades performed that way. Remove the old environment and create a new one with:

.. code-block:: bash

	conda env remove --name eureka
	conda env create --file environment.yml

On Intel macOS, recreate the environment by following the Intel installation
steps above.

Additional ExoTiC-LD Downloads
------------------------------

If you wish to use the ExoTiC-LD package to compute model stellar
limb-darkening profile coefficients (computed in Eureka!'s Stage 4 and used in
Stage 5), you will need to download the ExoTiC-LD stellar models and
instrument throughputs. For details, please visit ExoTiC-LD's
`installation instructions <https://exotic-ld.readthedocs.io/en/latest/views/installation.html>`_,
making sure to download the files corresponding to your installed ExoTiC-LD
version. The first number in the version number should match. For example, you
can use the v3.1.2 files with the v3.0.0 ExoTiC-LD package version.


CRDS Environment Variables
--------------------------

If you install the ``jwst`` dependency group, you must also set CRDS
environment variables so the JWST Calibration Pipeline can download the
reference files it needs. NIRISS Stage 3 also uses CRDS to retrieve the
PASTASOSS reference file for trace positions and wavelengths. For users
not on the internal STScI network, set the
following variables in your ``~/.zshrc`` (for zsh users), ``~/.bashrc`` or
``~/.bash_profile`` (for bash users), or another shell initialization file.
Choose a cache location appropriate for your system, such as
``/Users/your_name/crds_cache`` on macOS or
``/home/your_name/crds_cache`` on Linux.

.. code-block:: bash

	export CRDS_PATH=/PATH/TO/FOLDER/crds_cache

	export CRDS_SERVER_URL=https://jwst-crds.stsci.edu

To apply the changes, close your current terminal and open a new one, or run
``source ~/.bashrc`` (changing ``.bashrc`` to the shell startup file you use)
in your current terminal session.

If these environment variables are not set, Stages 1-3 of the pipeline will
fail with an error message similar to ``No such file or directory:
'/grp/crds/cache/config/jwst/server_config'``.

Issues with installing the jwst dependency
------------------------------------------
If you have issues installing the ``jwst`` dependency, check the debugging
advice on the :ref:`FAQ page <faq-install>`.
