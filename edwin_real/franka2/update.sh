#!/bin/bash
# franka2 follows our branch: the code, its two environments, then a look at what's plugged in. "edwin update [branch]" runs it.
# Kinova's two API files aren't in the repo (it's public): they're in ~/edwin-coord/private/, readable by us only.
{
set -eu
E=$HOME/edwin-coord
UV="$HOME/.local/bin/uv"
export UV_CACHE_DIR="$E/.uvcache"
git -C "$E/repo" sparse-checkout set edwin_real fourarms
if [ -n "${1:-}" ]; then                # another branch: from now on this one
    git -C "$E/repo" fetch -q origin "+refs/heads/$1:refs/remotes/origin/$1"                  # a name that isn't there stops it here
    git -C "$E/repo" config --get-all remote.origin.fetch | grep -qF "refs/heads/$1:" || git -C "$E/repo" remote set-branches --add origin "$1"
    git -C "$E/repo" show-ref -q --verify "refs/heads/$1" || git -C "$E/repo" branch -q "$1" "origin/$1"
    git -C "$E/repo" checkout -q "$1"
    git -C "$E/repo" branch -q -u "origin/$1" "$1"                                           # else "pull" says all is well and brings the other one's
fi
git -C "$E/repo" pull -q --ff-only && git -C "$E/repo" log -1 --format="code: %h %s ($(git -C "$E/repo" branch --show-current))"

have() {    # have <venv> <Kinova's file> <its fingerprint> <protobuf>
    echo "$3  $E/private/$2" | sha256sum -c --quiet || { echo "Kinova's API isn't the right file: $2"; exit 1; }
    [ -x "$E/$1/bin/python" ] || "$UV" venv -q -p 3.12 "$E/$1"
    "$UV" pip install -q -p "$E/$1/bin/python" -r "$E/repo/edwin_real/requirements.txt" "$4"
    "$UV" pip install -q -p "$E/$1/bin/python" --no-deps "$E/private/$2"
}
have venv kortex_api-2.9.1.dev1-py3-none-any.whl a2ca86739ce8a12d60038a57bf2df5cb96c9f29cca8709961bffa7fd7f50cb4f "protobuf>=5,<7"
have venv-old kortex_api-2.3.0.post34-py3-none-any.whl 1cffd7ca2afe4dfbe71bc9c22379c69a8d04ff197676a6902aee06a191868805 "protobuf==3.20.3"
rm -rf "$UV_CACHE_DIR"
for f in edwin root_setup.sh; do ln -sfn "$E/repo/edwin_real/franka2/$f" "$E/$f"; done
echo "our folder: $(du -sh "$E" | cut -f1)"
exec "$E/edwin" doctor
}
