#!/bin/sh
set -eu
dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
if [ ! -x "$dir/trellisray" ]; then
    "$dir/build.sh"
fi
exec "$dir/trellisray" "$@"
