#!/bin/bash
# The real SO-101s' commands on franka2:  ~/edwin-coord/so101 --seat 1 read
#
#   so101 <command>     python -m edwin_real.so101 <command>
#   so101 update        take the latest code
#   so101 test          the tests, on stand-in arms
#
# The code is in a clone of its own (~/edwin-coord/so101-code), with the two small packages only this arm needs in
# so101-code/packages. The environment is edwin's. The arms' files are in ~/edwin-coord/home/so101, the seats beside them.
{
set -eu
E=$HOME/edwin-coord
C=$E/so101-code
R=$C/repo
run=(nice -n 19 ionice -c3 env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$R:$C/packages" EDWIN_REAL_HOME="$E/home")
case "${1:-}" in
    update)
        git -C "$R" pull -q --ff-only
        git -C "$R" log -1 --format='code: %h %s'
        UV_CACHE_DIR=$C/.uvcache "$HOME/.local/bin/uv" pip install -q -p "$E/venv/bin/python" --target "$C/packages" --no-deps \
            -r "$R/edwin_real/so101/requirements.txt"
        rm -rf "$C/.uvcache"
        ln -sfn "$R/edwin_real/so101/franka2.sh" "$E/so101"
        echo "this part: $(du -sh "$C" | cut -f1)" ;;
    test) shift; cd "$R" && exec "${run[@]}" EDWIN_REAL_HOME="$(mktemp -d)" "$E/venv/bin/python" -m pytest -q edwin_real/so101/tests "$@" ;;
    *) exec "${run[@]}" "$E/venv/bin/python" -m edwin_real.so101 "$@" ;;
esac
}
