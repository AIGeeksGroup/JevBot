# Source-able, idempotent simulator environment (CoppeliaSim, PyRep, RLBench, a private Xvfb); no root needed.
# It unpacks the bundles that scripts/fetch_sim_assets.sh downloads.
# JB_ENV: asset dir (default $JEVBOT_ROOT/env). JB_PY: python used for pip --target (default python3).
set -e
E=${JB_ENV:-${JEVBOT_ROOT:?set JEVBOT_ROOT}/env}; PY=${JB_PY:-python3}; SR=$E/sysroot; export COPPELIASIM_ROOT=$E/CoppeliaSim
mkdir -p $E/stamp
if [ ! -f $E/stamp/coppelia ]; then
  mkdir -p $COPPELIASIM_ROOT && tar -xJf $E/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz -C $COPPELIASIM_ROOT --strip-components 1 && touch $E/stamp/coppelia
fi
if [ ! -f $E/stamp/sysroot ]; then
  rm -rf $SR $E/debs; mkdir -p $SR; tar -xf $E/debs.tar -C $E
  for d in $E/debs/*.deb; do dpkg-deb -x "$d" $SR; done
  $PY - "$SR" <<'PY'
import sys; p=sys.argv[1]+'/usr/bin/Xvfb'; b=open(p,'rb').read()
n=b.count(b'\x00/usr/bin\x00'); assert n>=1, n
open(sys.argv[1]+'/usr/bin/Xvfb.patched','wb').write(b.replace(b'\x00/usr/bin\x00',b'\x00/tmp/xbn\x00')); print('patched',n)
PY
  chmod +x $SR/usr/bin/Xvfb.patched; touch $E/stamp/sysroot
fi
if [ -d $E/extra_debs ] && [ ! -f $E/stamp/extra_debs ]; then  # libraries some hosts lack (libxkbcommon-x11-0, libxcb-xkb1)
  for d in $E/extra_debs/*.deb; do dpkg-deb -x "$d" $SR; done; touch $E/stamp/extra_debs
fi
if [ ! -f $E/stamp/src2 ]; then rm -rf $E/src; mkdir -p $E/src && tar -xzf $E/src_pyrep_rlbench_peract.tgz -C $E/src 2>/dev/null && touch $E/stamp/src2; fi
export LD_LIBRARY_PATH=$SR/usr/lib/x86_64-linux-gnu:$SR/lib/x86_64-linux-gnu:$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}
export LIBGL_DRIVERS_PATH=$SR/usr/lib/x86_64-linux-gnu/dri GALLIUM_DRIVER=llvmpipe __GLX_VENDOR_LIBRARY_NAME=mesa
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT XDG_RUNTIME_DIR=/tmp/xdg-$(id -u); mkdir -p $XDG_RUNTIME_DIR; chmod 700 $XDG_RUNTIME_DIR
if [ ! -f $E/stamp/pylib2 ]; then
  rm -rf $E/pylib $E/wheels; tar -xf $E/wheels.tar -C $E 2>/dev/null; mkdir -p $E/pylib
  PIP="$PY -m pip install -q --no-index --no-deps --target $E/pylib"
  $PIP $E/wheels/*.whl
  (cd $E/src/PyRep && PYTHONPATH=$E/pylib $PY -m pip install -q --no-index --no-deps --no-build-isolation --target $E/pylib .)
  touch $E/stamp/pylib2
fi
if [ -f $E/wheels2.tar ] && [ ! -f $E/stamp/wheels2 ]; then  # optional extra wheels
  rm -rf $E/wheels2; tar -xf $E/wheels2.tar -C $E 2>/dev/null
  $PY -m pip install -q --no-index --no-deps --target $E/pylib $E/wheels2/*.whl && touch $E/stamp/wheels2
fi
rm -rf $E/pylib/rlbench $E/pylib/rlbench-*.dist-info 2>/dev/null
export PYTHONPATH=$E/pylib:$E/src/RLBench:${PYTHONPATH:-}
start_xvfb(){ # $1 display number
  mkdir -p /tmp/xbn; ln -sf $SR/usr/bin/xkbcomp /tmp/xbn/xkbcomp
  $SR/usr/bin/Xvfb.patched :$1 -screen 0 1280x1024x24 -nolisten tcp -xkbdir $SR/usr/share/X11/xkb +extension GLX +render -noreset > /tmp/xvfb_$1.log 2>&1 &
  export DISPLAY=:$1; sleep 3; }
set +e
