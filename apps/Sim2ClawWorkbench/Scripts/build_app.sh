#!/bin/bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: build_app.sh [--recording-dir DIR] [--output-dir DIR]

Build an Apple Silicon macOS app with its own Python 3.12 runtime.
The optional recording is copied into the local app bundle.
Use an installed uv-managed CPython 3.12 and the macOS toolchain to build.
HELP
}

app_source=$(cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(cd -- "$app_source/../.." && pwd)
output="$repo/output/workbench"
recording=""

while (($#)); do
    case "$1" in
        --recording-dir|--output-dir)
            if (($# < 2)) || [[ -z "$2" ]]; then
                usage >&2
                exit 2
            fi
            if [[ "$1" == --recording-dir ]]; then
                recording="$2"
            else
                output="$2"
            fi
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$(uname -m)" != arm64 ]]; then
    echo "Build Sim2Claw Workbench on an Apple Silicon Mac." >&2
    exit 1
fi
if ! python=$(uv python find --no-config --managed-python --no-python-downloads cpython@3.12); then
    echo "Install the build runtime with uv python install 3.12." >&2
    exit 1
fi
/usr/bin/lipo -verify_arch arm64 "$python"
python_root=$(cd -- "$(dirname -- "$python")/.." && pwd)

if [[ -n "$recording" ]]; then
    for file in recording_receipt.json samples.jsonl overhead_c922.mp4; do
        if [[ ! -f "$recording/$file" ]]; then
            echo "The recording is missing $file." >&2
            exit 1
        fi
    done
fi

mkdir -p "$output"
output=$(cd -- "$output" && pwd)
build=$(mktemp -d "$output/build.XXXXXX")
app="$build/Sim2Claw Workbench.app"
complete=false
trap 'if [[ "$complete" == false ]]; then rm -rf -- "$build"; fi' EXIT

resources="$app/Contents/Resources"
runtime="$resources/Runtime"
package="$runtime/lib/python3.12/site-packages/sim2claw"
source_package="$repo/src/sim2claw"
web="$package/studio_web"
meshes="$package/demo_assets/robotstudio_so101"

mkdir -p "$app/Contents/MacOS" "$runtime/bin" "$package" "$web" "$meshes"
xcrun swiftc -swift-version 6 -target arm64-apple-macos14.0 -parse-as-library -O \
    "$app_source/Sources/Workbench.swift" -o "$app/Contents/MacOS/Sim2ClawWorkbench"
cp "$app_source/Info.plist" "$app/Contents/Info.plist"
cp "$repo/LICENSE" "$resources/Sim2Claw-LICENSE.txt"

cp "$python_root/bin/python3.12" "$runtime/bin/"
cp "$python_root/lib/libpython3.12.dylib" "$runtime/lib/"
/usr/bin/rsync -a \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='/site-packages/' \
    --exclude='/config-*' --exclude='/ensurepip/' --exclude='/idlelib/' \
    --exclude='/tkinter/' --exclude='_tkinter.*.so' --exclude='/test/' \
    "$python_root/lib/python3.12/" "$runtime/lib/python3.12/"

for file in __init__.py harness.py harness_input.py demo.py; do
    cp "$source_package/$file" "$package/"
done
for file in harness.html harness.css harness.js studio3d.js scene_adapter.js; do
    cp "$source_package/studio_web/$file" "$web/"
done
mkdir -p "$web/vendor" "$web/assets" "$web/publication"
cp -R "$source_package/studio_web/vendor/three" "$web/vendor/"
cp -R "$source_package/studio_web/assets/branding" \
      "$source_package/studio_web/assets/fonts" \
      "$source_package/studio_web/assets/workcell" "$web/assets/"
cp -R "$source_package/studio_web/publication/pawn_bg_ranked_grasp_v1" "$web/publication/"

robot_root="$repo/third_party/mujoco_menagerie/robotstudio_so101"
cp -R "$robot_root/assets" "$meshes/"
cp "$robot_root/LICENSE" "$robot_root/SOURCE.md" "$meshes/"

if [[ -n "$recording" ]]; then
    mkdir -p "$resources/Recording"
    for file in recording_receipt.json samples.jsonl overhead_c922.mp4; do
        cp "$recording/$file" "$resources/Recording/"
    done
    if [[ -f "$recording/overhead_video.json" ]]; then
        cp "$recording/overhead_video.json" "$resources/Recording/"
    fi
fi

# Keep the interpreter isolated from any Python environment on the build Mac.
(
    cd /private/tmp
    "$runtime/bin/python3.12" -I -B -m sim2claw.harness --help >/dev/null
)
/usr/bin/xattr -cr "$app"
/usr/bin/codesign --force --sign - "$app"
/usr/bin/codesign --verify --deep --strict "$app"
complete=true
printf '%s\n' "$app"
