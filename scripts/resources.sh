#!/bin/bash
# Print per-kernel VGPR/LDS usage for moe-lds.cu
set -eu
B=/home/lide/Projects/qwen4-gfx1151-engine/llama.cpp/build-hip
python3 - "$B" <<'PY' > /tmp/res_cmd.sh
import json,sys
d=json.load(open(sys.argv[1]+"/compile_commands.json"))
for e in d:
    if "moe-lds" in e["file"]:
        cmd=e["command"]
        cmd=cmd.replace("-o CMakeFiles/ggml-hip.dir/__/ggml-cuda/moe-lds.cu.o","-o /tmp/res_moe-lds.o")
        cmd=cmd.replace("-c ", "-Rpass-analysis=kernel-resource-usage -c ",1)
        print("cd "+sys.argv[1]+"/ggml/src/ggml-hip && "+cmd)
        break
PY
bash /tmp/res_cmd.sh 2>&1 | grep -E "uses|Function properties|remark" | sed 's/.*remark: //'
