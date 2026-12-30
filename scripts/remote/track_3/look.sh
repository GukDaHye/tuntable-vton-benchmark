#!/usr/bin/env bash
# CPU look development, several views in parallel. look.sh <build dir> <garment dir or -> <samples> "<angle[:zoom[:mag]]> ..."  -> tmp/t3/look/*.png
set -uo pipefail
cd /home/higgs/turntable-vton-bench; set -a; . ./.env; set +a
T=worktrees/track_3; H=$T/scripts/remote/track_3; O=tmp/t3/look; D=$1; G=$2; S=$3; rm -rf "$O"; mkdir -p $O; i=0
g=(); [[ $G != - ]] && g=(--garment "$G")
for v in $4; do
  IFS=: read -r ang zoom mag <<< "$v"; z=(); [[ -n ${zoom:-} ]] && z=(--zoom "$zoom" --mag "${mag:-2}")
  T3_THREADS=9 timeout 110 tools/bin/render-python $H/scene.py --dir "$D" "${g[@]}" --out $O/v$i --plate $T/outputs/track_3/build/plate.png --angles "$ang" --samples "$S" --device CPU "${z[@]}" > $O/v$i.log 2>&1 &
  i=$((i+1))
done; wait
grep -h -i -E "error|Traceback" -A4 $O/*.log | head -20
for k in $(seq 0 $((i-1))); do mv $O/v$k/frame_*.png $O/$k.png 2>/dev/null; done
envs/preprocess/bin/python - $O $i <<'P'
import sys; from PIL import Image
o,n=sys.argv[1],int(sys.argv[2]); I=[Image.open(f"{o}/{k}.png") for k in range(n)]
h=max(i.height for i in I); s=Image.new("RGB",(sum(i.width for i in I),h)); x=0
for i in I: s.paste(i,(x,0)); x+=i.width
s.save(f"{o}/sheet.jpg",quality=92); print(s.size)
P
