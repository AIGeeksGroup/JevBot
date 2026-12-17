#!/bin/bash
# Download the simulator bundles that env_setup.sh unpacks into $JEVBOT_ROOT/env. No root needed.
#   CoppeliaSim 4.1, PyRep, RLBench (PerAct fork), Xvfb + Mesa packages (Ubuntu 24.04), Python wheels.
# usage: bash scripts/fetch_sim_assets.sh
set -euo pipefail
E=${JB_ENV:-${JEVBOT_ROOT:?set JEVBOT_ROOT}/env}; PY=${JEVBOT_PYTHON:-python3}
mkdir -p "$E" && cd "$E"

SIM=CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
[ -f $SIM ] || wget -nv https://downloads.coppeliarobotics.com/previousVersions/V4_1_0/$SIM
echo "512de3a7347387fcc1b12fa675195a912265753f7901808382865bbf51a2a7f8  $SIM" | sha256sum -c -

REL=$(. /etc/os-release; echo $VERSION_CODENAME)
get_debs() {  # a package whose installed version is not in the apt sources falls back to the release version
  for p in "$@"; do apt-get download -q $p > /dev/null 2>&1 || apt-get download -q $p/$REL > /dev/null; done
}
if [ ! -f debs.tar ]; then
  rm -rf debs && mkdir debs
  (cd debs && get_debs xvfb xserver-common xkb-data x11-xkb-utils xauth \
     libgl1-mesa-dri libglx-mesa0 libegl-mesa0 mesa-libgallium libglu1-mesa libglvnd0 libopengl0 libvulkan1 \
     libllvm20 libelf1t64 libsensors5 libsensors-config libunwind8 libwayland-client0 libedit2 libbsd0 libmd0 \
     libsm6 libice6 libxmu6 libxt6t64 libxaw7 libxfont2 libxkbfile1 libfontenc1 libpixman-1-0)
  tar -cf debs.tar debs
fi
if [ ! -d extra_debs ]; then
  mkdir extra_debs && (cd extra_debs && get_debs libxkbcommon-x11-0 libxcb-xkb1)
fi

if [ ! -f wheels.tar ]; then
  rm -rf wheels
  $PY -m pip download -q --no-deps --only-binary :all: -d wheels cffi pycparser pyquaternion natsort
  tar -cf wheels.tar wheels
fi

if [ ! -f src_pyrep_rlbench_peract.tgz ]; then
  rm -rf PyRep RLBench
  git clone -q https://github.com/stepjam/PyRep.git
  git -C PyRep checkout -q 8f420be8064b1970aae18a9cfbc978dfb15747ef && rm -rf PyRep/.git
  mkdir RLBench
  curl -sL https://github.com/MohitShridhar/RLBench/archive/refs/heads/peract.tar.gz | tar -xz -C RLBench --strip-components 1
  tar -czf src_pyrep_rlbench_peract.tgz PyRep RLBench && rm -rf PyRep RLBench
fi
ls -la "$E"
