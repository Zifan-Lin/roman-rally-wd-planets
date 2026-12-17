#!/usr/bin/env bash
# Run from the notebook's working directory. Everything lives in cache/tools.
set -euo pipefail

tools="$(pwd)/cache/tools"
crowdphot=7ad764b8a02986e6ac0e01a0eef8a9fdcfc6504d
dazzle=c2853ddac5bb9ba4167faade7bfc4b1f6e6b564b
mkdir -p "$tools"
export JULIA_DEPOT_PATH="$tools/julia-depot"
export JULIA_LOAD_PATH="@:@stdlib"

if [[ ! -x "$tools/julia/bin/julia" ]]; then
    release=$(python3 - <<'PY'
import json
import platform
import urllib.request

os_name = {"Darwin": "mac", "Linux": "linux"}[platform.system()]
arch = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64"}[platform.machine()]
with urllib.request.urlopen("https://julialang-s3.julialang.org/bin/versions.json", timeout=60) as r:
    releases = json.load(r)
version = max(
    (v for v in releases if v.startswith("1.12.") and v.count(".") == 2
     and v.split(".")[-1].isdigit() and releases[v]["stable"]),
    key=lambda v: tuple(map(int, v.split("."))),
)
package = next(
    f for f in releases[version]["files"]
    if f["os"] == os_name and f["arch"] == arch and f["kind"] == "archive"
    and f["url"].endswith((".dmg", ".tar.gz"))
    and (os_name != "linux" or "linux-gnu" in f["triplet"])
)
print(package["url"], package["sha256"])
PY
)
    read -r url sha <<< "$release"
    archive="$tools/${url##*/}"
    curl --fail --location --retry 2 --output "$archive.part" "$url"
    if command -v sha256sum >/dev/null; then
        printf '%s  %s\n' "$sha" "$archive.part" | sha256sum --check -
    else
        printf '%s  %s\n' "$sha" "$archive.part" | shasum -a 256 --check -
    fi
    mv "$archive.part" "$archive"
    mkdir -p "$tools/julia-install"
    case "$archive" in
        *.dmg)
            mount="$tools/julia-mount"
            mkdir -p "$mount"
            hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$mount" "$archive"
            trap 'hdiutil detach "$mount"' EXIT
            ditto "$mount/Julia-1.12.app/Contents/Resources/julia" "$tools/julia-install"
            hdiutil detach "$mount"
            trap - EXIT
            rmdir "$mount"
            ;;
        *.tar.gz) tar -xzf "$archive" --strip-components 1 -C "$tools/julia-install" ;;
    esac
    mv "$tools/julia-install" "$tools/julia"
    rm "$archive"
fi

if [[ ! -f "$tools/crowdphot-env/$crowdphot.ready" ]]; then
    "$tools/julia/bin/julia" --startup-file=no --project="$tools/crowdphot-env" -e '
        using Pkg
        Pkg.add(url="https://github.com/crowdphot/CrowdPhot.jl", rev=only(ARGS))
        Pkg.precompile()
        using CrowdPhot
    ' "$crowdphot"
    touch "$tools/crowdphot-env/$crowdphot.ready"
fi

if [[ ! -d "$tools/Dazzle/.git" ]]; then
    git init -q "$tools/Dazzle"
    git -C "$tools/Dazzle" remote add origin https://github.com/MichaelDAlbrow/Dazzle.git
fi
if [[ "$(git -C "$tools/Dazzle" rev-parse --verify HEAD 2>/dev/null || true)" != "$dazzle" ]]; then
    git -C "$tools/Dazzle" fetch --depth=1 origin "$dazzle"
    git -C "$tools/Dazzle" checkout --detach "$dazzle"
fi

"$tools/julia/bin/julia" --startup-file=no --version
du -sh "$tools"
