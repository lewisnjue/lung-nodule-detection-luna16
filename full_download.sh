#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="data"
mkdir -p "$DATA_DIR"

# format: "record_id:filename"
files=(
  "2595813:annotations.csv"
  "2595813:candidates.csv"
  "2595813:subset0.zip"
  "2595813:subset1.zip"
  "2595813:subset2.zip"
  "2595813:subset3.zip"
  "2595813:subset4.zip"
  "2595813:subset5.zip"
  "2595813:subset6.zip"
  "2596479:subset7.zip"
  "2596479:subset8.zip"
  "2596479:subset9.zip"
)

# Newer Part 2 record, used if the primary one fails for subsets 7-9
FALLBACK_PART2="4121926"

# md5 checksums listed on Zenodo record 2596479
declare -A MD5=(
  [subset7.zip]="88b75a724b22a62305f19d23dd154477"
  [subset8.zip]="38260ca9a8741888997bcebedfabc3f1"
  [subset9.zip]="fe764087eca0efb142f208e0f93f101b"
)

download() {
  local rec="$1" file="$2" out="$3"
  curl -fL -C - --retry 5 --retry-delay 10 --retry-all-errors \
    "https://zenodo.org/records/${rec}/files/${file}?download=1" -o "$out"
}

for entry in "${files[@]}"; do
  rec="${entry%%:*}"
  file="${entry##*:}"
  out="$DATA_DIR/$file"
  name="${file%.zip}"

  # Skip subsets that are already extracted (makes reruns cheap)
  if [[ "$file" == *.zip ]] && compgen -G "$DATA_DIR/$name/*.mhd" > /dev/null; then
    echo "$name already extracted, skipping."
    continue
  fi

  echo "Downloading $file (record $rec)..."
  if ! download "$rec" "$file" "$out"; then
    if [[ "$rec" == "2596479" ]]; then
      echo "Primary record failed, trying record $FALLBACK_PART2..."
      download "$FALLBACK_PART2" "$file" "$out"
    else
      echo "Failed to download $file from record $rec" >&2
      exit 1
    fi
  fi

  if [[ "$file" == *.zip ]]; then
    if [[ -n "${MD5[$file]:-}" ]]; then
      echo "Verifying checksum for $file..."
      actual="$(md5sum "$out" | cut -d' ' -f1)"
      if [[ "$actual" != "${MD5[$file]}" ]]; then
        echo "Checksum mismatch for $file (got $actual). Delete it and rerun." >&2
        echo "(If you used the fallback record, the file may be a newer upload.)" >&2
        exit 1
      fi
    fi

    # Extract so the result is always data/subsetN/*.mhd,
    # whether or not the zip has a top-level subsetN/ folder.
    if unzip -Z1 "$out" | head -n 1 | grep -q "^${name}/"; then
      unzip -q -n "$out" -d "$DATA_DIR"
    else
      unzip -q -n "$out" -d "$DATA_DIR/$name"
    fi
    rm "$out"
  fi
done

echo "Checking layout..."
for i in 0 1 2 3 4 5 6 7 8 9; do
  count=$(find "$DATA_DIR/subset$i" -name '*.mhd' 2>/dev/null | wc -l)
  echo "subset$i: $count scans"
done
echo "Done. Files saved to ${DATA_DIR}/"