#!/usr/bin/env bash
# Keep the bulky generated files (prediction CSVs, curves of the task 8 runs, per-run settings, task 9 model weights, D3 region maps) out of git: pack them into tarballs and
# upload those as assets of one GitHub release. Only groups whose content changed are rebuilt and re-uploaded.
#
# Usage: scripts/pipelines/pack_preds.sh [status|pack|upload|unpack] ...   (default: pack upload)
#   status   per group: file count, whether the tarball and the upload are up to date
#   pack     rebuild archives/<group>.tar.zst for every group whose files changed (content hash, not mtime)
#   upload   push changed tarballs to release $TAG (created on first use), replacing the old asset
#   unpack   download all assets of the release into archives/ and extract them (restores a fresh clone)
# archives/ is gitignored (local only): MANIFEST.txt holds one content hash per group, the tarballs are mirrored in the public `preds-archive` release.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=archives
TAG=preds-archive
GROUPS_=(preds_plain preds_fb preds_fbc preds_base task8 task8b task8q runinfo task9 task11 task13 task14 regions qwen8b)
mkdir -p "$OUT"

# files of a group, relative to the project root, sorted
members() {
  case $1 in
    preds_plain) find results -maxdepth 1 -name 'preds_*.csv' | grep -vE '_fbc?_[0-9]+\.csv$|^results/preds_base_' ;;
    preds_fb)    find results -maxdepth 1 -name 'preds_*_fb_[0-9]*.csv' ;;
    preds_fbc)   find results -maxdepth 1 -name 'preds_*_fbc_[0-9]*.csv' ;;
    preds_base)  find results -maxdepth 1 -name 'preds_base_*.csv' ;;
    task8|task8b|task8q) find "results/$1" -name '*.csv' ;;
    runinfo)     find results -name 'preds_*.json' -not -path 'results/task9/*' -not -path 'results/task11/*' -not -path 'results/task13/*' -not -path 'results/task14/*' -not -path 'results/qwen8b/*' ;;  # settings and best epoch of every run (*.json is gitignored)
    task9)       find results/task9 -type f ;;  # _fb weights (model_*.pt), preds, curves and run settings used by retrieval
    task11)      find results/task11 -type f ;;  # task 11 follow-ups: preds, curves and run settings
    task13)      find results/task13 -type f ;;  # task 13: A1 LR scores, cosine of more families, A2 channel and B4 gray runs, D3 region runs
    task14)      find results/task14 -type f 2>/dev/null || true ;;  # task 14: three keyframes, DINOv3, D3 for more families (empty until run)
    regions)     find data/regions -type f ;;  # task 13 D3: SegFormer region maps per movie (segment_regions.py, 42 min of GPU to rebuild)
    qwen8b)      find results/qwen8b -type f \( -name 'preds_*' -o -name 'curves_*' -o -name 'model_*' \) 2>/dev/null || true ;;  # 8B run (run_qwen8b.sh): preds, curves, val-chosen weights, run settings
  esac | LC_ALL=C sort
}
# hash of the group's content: changes when a file is added, removed or edited
group_hash() { members "$1" | xargs -r sha256sum | sha256sum | cut -c1-16; }
manifest_get() { grep "^$1 " "$OUT/MANIFEST.txt" 2>/dev/null | cut -d' ' -f2 || true; }
uploaded_get() { grep "^$1 " "$OUT/.uploaded" 2>/dev/null | cut -d' ' -f2 || true; }
set_line() {  # set_line <file> <group> <value...>: replace or add the group's line
  local f=$1 g=$2; shift 2
  touch "$f"; grep -v "^$g " "$f" > "$f.tmp" || true; echo "$g $*" >> "$f.tmp"; LC_ALL=C sort "$f.tmp" > "$f"; rm "$f.tmp"
}

do_pack() {
  for g in "${GROUPS_[@]}"; do
    n=$(members "$g" | wc -l); [ "$n" -gt 0 ] || { echo "$g: no files, skipped"; continue; }
    h=$(group_hash "$g")
    if [ "$(manifest_get "$g")" = "$h" ] && [ -f "$OUT/$g.tar.zst" ]; then echo "$g: unchanged ($n files)"; continue; fi
    echo "$g: packing $n files"
    # sorted names and fixed owner/mtime keep the tarball reproducible
    members "$g" | tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -cf - -T - | zstd -q -T0 -10 -f -o "$OUT/$g.tar.zst"
    set_line "$OUT/MANIFEST.txt" "$g" "$h" "$n"
  done
}

do_upload() {
  command -v gh >/dev/null || { echo "gh is required for upload" >&2; exit 1; }
  if ! gh release view "$TAG" >/dev/null 2>&1; then
    gh release create "$TAG" --target main --title "Generated prediction CSVs" \
      --notes "Tarballs made by scripts/pipelines/pack_preds.sh. Restore with: scripts/pipelines/pack_preds.sh unpack"
  fi
  for g in "${GROUPS_[@]}"; do
    [ -f "$OUT/$g.tar.zst" ] || continue
    h=$(manifest_get "$g")
    if [ "$(uploaded_get "$g")" = "$h" ]; then echo "$g: already uploaded"; continue; fi
    echo "$g: uploading $(du -h "$OUT/$g.tar.zst" | cut -f1)"
    gh release upload "$TAG" "$OUT/$g.tar.zst" --clobber
    set_line "$OUT/.uploaded" "$g" "$h"
  done
}

do_unpack() {
  gh release download "$TAG" --dir "$OUT" --pattern '*.tar.zst' --clobber
  for f in "$OUT"/*.tar.zst; do echo "extracting $f"; zstd -dc "$f" | tar -xf -; done
}

do_status() {
  for g in "${GROUPS_[@]}"; do
    n=$(members "$g" | wc -l); h=$(group_hash "$g")
    p=stale; [ "$(manifest_get "$g")" = "$h" ] && [ -f "$OUT/$g.tar.zst" ] && p=packed
    u=pending; [ "$(uploaded_get "$g")" = "$h" ] && u=uploaded
    echo "$g: $n files, $p, $u"
  done
}

[ $# -eq 0 ] && set -- pack upload
for step in "$@"; do
  case $step in status) do_status ;; pack) do_pack ;; upload) do_upload ;; unpack) do_unpack ;;
    *) echo "unknown step $step (status|pack|upload|unpack)" >&2; exit 2 ;; esac
done
