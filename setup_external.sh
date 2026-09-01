#!/usr/bin/env bash
# Clone the official QuDDPM implementation used as the noise-initialized
# quantum baseline. Kept out-of-tree so it retains its own history/licence.
set -euo pipefail
mkdir -p external
if [ -d external/QuantGenMdl ]; then
  echo "external/QuantGenMdl already present -- skipping."
else
  git clone --depth 1 https://github.com/Francis-Hsu/QuantGenMdl external/QuantGenMdl
fi
echo "Done. quddpm_baseline.py expects external/QuantGenMdl/src on the path."
