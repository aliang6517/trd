#!/bin/zsh
# usage: research/ml/run.sh script.py  (lightgbm on macOS needs libomp; reuse sklearn's bundled copy)
ROOT=${0:A:h:h:h}
export DYLD_FALLBACK_LIBRARY_PATH=$ROOT/.venv/lib/python3.11/site-packages/sklearn/.dylibs
exec $ROOT/.venv/bin/python "$@"
