#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/raw/coco
cd data/raw/coco

download_dir=$(mktemp -d .coco-download.XXXXXX)
trap 'rm -rf -- "$download_dir"' EXIT

check_archive() {
    printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c -
}

download_archive() {
    local url="$1" filename="$2" checksum="$3"

    if [[ -f "$filename" ]] && check_archive "$checksum" "$filename"; then
        return
    fi

    printf 'Downloading %s\n' "$filename"
    curl --fail --location --retry 2 --connect-timeout 15 \
        --output "$download_dir/$filename" "$url"
    check_archive "$checksum" "$download_dir/$filename"
    mv -f "$download_dir/$filename" "$filename"
}

# COCO lists these HTTP URLs. Verify the archives before extracting them.
# Hashes are from TensorFlow Datasets' url_checksums/coco.txt.
download_archive \
    http://images.cocodataset.org/zips/val2017.zip \
    val2017.zip \
    4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05
download_archive \
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
    annotations_trainval2017.zip \
    113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268

printf 'Extracting COCO 2017 validation photos and annotations\n'
unzip -oq val2017.zip
unzip -oq annotations_trainval2017.zip \
    annotations/captions_val2017.json annotations/instances_val2017.json
printf 'COCO files are ready in data/raw/coco/\n'
