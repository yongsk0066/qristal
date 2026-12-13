#!/usr/bin/env bash
set -euo pipefail
app_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$(cd "$app_dir/../.." && pwd)"
cd "$repo_dir"
observation="${QRISTAL_OBSERVATION:-DEFAULT}"
case "$observation" in
    ADAPTIVE|LEARNED) learned=true ;;
    DEFAULT|ANALYTIC) learned=false ;;
    *) echo 'Invalid QRISTAL_OBSERVATION' >&2; exit 2 ;;
esac
"$app_dir/gradlew" -p packages/android "-PqristalLearnedLattice=$learned" assembleRelease
sdk_archive="$repo_dir/packages/android/build/outputs/aar/qristal-android-release.aar"
aar_digest=$(shasum -a 256 "$sdk_archive" | cut -c1-12)
"$app_dir/gradlew" -p "$app_dir" "-Pobservation=$observation" "-PsdkRevision=$(git rev-parse --short=12 HEAD)-$aar_digest" assembleDebug
