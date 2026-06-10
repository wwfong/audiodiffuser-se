#!/usr/bin/env bash
# Download VoiceBank-DEMAND (Valentini-Botinhao et al., 2017) into $1 (default: data/voicebank).
# After this finishes you should have:
#   $DEST/clean_trainset_28spk_wav/*.wav
#   $DEST/noisy_trainset_28spk_wav/*.wav
#   $DEST/clean_testset_wav/*.wav
#   $DEST/noisy_testset_wav/*.wav
# Audio is 48 kHz; the datamodule resamples to 16 kHz on the fly.

set -euo pipefail

DEST="${1:-data/voicebank}"
mkdir -p "$DEST"
cd "$DEST"

BASE="https://datashare.ed.ac.uk/bitstream/handle/10283/2791"
ZIPS=(
  "clean_trainset_28spk_wav.zip"
  "noisy_trainset_28spk_wav.zip"
  "clean_testset_wav.zip"
  "noisy_testset_wav.zip"
)

for f in "${ZIPS[@]}"; do
  if [ ! -f "$f" ]; then
    echo "[download] $f"
    curl -L --fail -o "$f" "$BASE/$f"
  else
    echo "[skip download] $f already present"
  fi
done

for f in "${ZIPS[@]}"; do
  target="${f%.zip}"
  if [ ! -d "$target" ]; then
    echo "[extract] $f"
    unzip -q -n "$f"
  else
    echo "[skip extract] $target already extracted"
  fi
done

echo
echo "Done. VoiceBank-DEMAND ready at: $(pwd)"
ls -1 | head -20
