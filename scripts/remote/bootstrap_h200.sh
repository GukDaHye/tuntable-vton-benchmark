#!/usr/bin/env bash
# Bootstrap isolated H200 workspace for turntable-vton-benchmark.
# Idempotent. Zero sudo, zero apt, strictly contained under /home/higgs/turntable-vton-bench.
set -euo pipefail
umask 022

TB=/home/higgs/turntable-vton-bench
MICROMAMBA_VERSION=2.10.0-1
UV_VERSION=0.14.0
BPY_VERSION=5.2.6
REAL_HOME=/home/higgs

mkdir -p "$TB"/{tools/bin,envs,cache,tmp/inputs,repo,outputs,home,deliverables}

# --- 1. Baseline snapshot (never overwritten) ---
if [[ ! -s "$TB/outputs/preflight_baseline.json" ]]; then
  REAL_HOME="$REAL_HOME" python3 -I - "$TB/outputs/preflight_baseline.json" <<'PY'
import hashlib, json, os, subprocess, sys, time
home = os.environ["REAL_HOME"]
run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
json.dump({
    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "df_root": run("df", "-h", "/"),
    "gpu_memory_used_mib": int(run("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").split()[0]),
    "home_entries": sorted(os.listdir(home)),
    "sha256": {f: sha(os.path.join(home, f)) for f in (".bashrc", ".profile", ".bash_logout")},
}, open(sys.argv[1], "w"), indent=2)
PY
  echo "[bootstrap] baseline recorded"
fi

# --- 2. .env: preserve user HF_TOKEN, replace only our managed block ---
ENV_FILE="$TB/.env"
[[ -e "$ENV_FILE" ]] || (umask 077; : > "$ENV_FILE")
NEW="$(umask 077; mktemp "$TB/tmp/env.XXXXXX")"
sed '/^# >>> turntable-vton-bench >>>$/,/^# <<< turntable-vton-bench <<<$/d' "$ENV_FILE" > "$NEW"
[[ ! -s "$NEW" || -z "$(tail -c1 "$NEW")" ]] || echo >> "$NEW"
cat >> "$NEW" <<ENV
# >>> turntable-vton-bench >>>
export TB=$TB
export HOME=$TB/home
export HF_HOME=$TB/cache/hf
export TORCH_HOME=$TB/cache/torch
export PIP_CACHE_DIR=$TB/cache/pip
export UV_CACHE_DIR=$TB/cache/uv
export UV_PYTHON_INSTALL_DIR=$TB/tools/python
export UV_TOOL_DIR=$TB/tools/uv-tools
export CONDA_PKGS_DIRS=$TB/cache/conda-pkgs
export MAMBA_ROOT_PREFIX=$TB/tools/micromamba
export XDG_CACHE_HOME=$TB/cache/xdg
export XDG_CONFIG_HOME=$TB/home/.config
export XDG_DATA_HOME=$TB/home/.local/share
export XDG_STATE_HOME=$TB/home/.local/state
export TMPDIR=$TB/tmp
export TRITON_CACHE_DIR=$TB/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$TB/cache/torchinductor
export MPLCONFIGDIR=$TB/cache/matplotlib
export CUDA_CACHE_PATH=$TB/cache/nv
export CUDA_CACHE_MAXSIZE=4294967296
export OPTIX_CACHE_PATH=$TB/cache/optix
export BLENDER_USER_RESOURCES=$TB/home/blender
export NUMBA_CACHE_DIR=$TB/cache/numba
export PLAYWRIGHT_BROWSERS_PATH=$TB/cache/playwright
export npm_config_cache=$TB/cache/npm
export npm_config_userconfig=$TB/home/.npmrc
export npm_config_update_notifier=false
export TORCH_CUDA_ARCH_LIST="9.0"
export PATH=$TB/tools/bin:$TB/tools/build/bin:/usr/local/bin:/usr/bin:/bin
# <<< turntable-vton-bench <<<
ENV
chmod 600 "$NEW"
mv "$NEW" "$ENV_FILE"
set -a; . "$ENV_FILE"; set +a

mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$CONDA_PKGS_DIRS" "$XDG_CACHE_HOME" \
  "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH" "$BLENDER_USER_RESOURCES"

# --- 3. micromamba & uv ---
if [[ "$(micromamba --version 2>/dev/null || true)" != "${MICROMAMBA_VERSION%-*}" ]]; then
  d="$(mktemp -d)"
  u=https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64
  curl -fsSL -o "$d/micromamba" "$u"; curl -fsSL -o "$d/sum" "$u.sha256"
  echo "$(awk '{print $1}' "$d/sum")  $d/micromamba" | sha256sum -c -
  install -m 755 "$d/micromamba" "$TB/tools/bin/micromamba"; rm -rf "$d"
fi
if [[ "$(uv --version 2>/dev/null | awk '{print $2}' || true)" != "$UV_VERSION" ]]; then
  d="$(mktemp -d)"; t=uv-x86_64-unknown-linux-gnu.tar.gz
  u=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$t
  curl -fsSL -o "$d/$t" "$u"; curl -fsSL -o "$d/$t.sha256" "$u.sha256"
  (cd "$d" && sha256sum -c "$t.sha256")
  tar -xzf "$d/$t" -C "$d"; install -m 755 "$d"/uv-*/uv "$d"/uv-*/uvx "$TB/tools/bin/"; rm -rf "$d"
fi

# --- 4. Build tools (ffmpeg, cmake, ninja, git-lfs, nodejs) + Render env (bpy + X11/GL) ---
mm() { micromamba --no-rc -y "$@" -c conda-forge --override-channels --strict-channel-priority; }
act() { [[ -x "$1/bin/$2" ]] && echo install || echo create; }

BUILD_PKGS=(git-lfs cmake ninja ffmpeg nodejs=24)
mm "$(act "$TB/tools/build" ffmpeg)" -p "$TB/tools/build" "${BUILD_PKGS[@]}"

RENDER_PKGS=(python=3.13 numpy scipy pillow
  libglvnd libegl libgl libopengl libxkbcommon libxcb mesalib fonts-conda-forge
  xorg-libx11 xorg-libxi xorg-libxrender xorg-libxxf86vm xorg-libxfixes xorg-libxext xorg-libsm xorg-libice
  xorg-libxrandr xorg-libxinerama xorg-libxcursor)
mm "$(act "$TB/envs/render" python)" -p "$TB/envs/render" "${RENDER_PKGS[@]}"
uv pip install --python "$TB/envs/render/bin/python" "bpy==$BPY_VERSION" huggingface_hub opencv-python-headless trimesh scikit-image imageio imageio-ffmpeg

cat > "$TB/tools/bin/render-python" <<'RP'
#!/usr/bin/env bash
R=/home/higgs/turntable-vton-bench/envs/render
export LD_LIBRARY_PATH="$R/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "$R/bin/python" "$@"
RP
chmod 755 "$TB/tools/bin/render-python"

# --- 5. Common Phase 0 Preprocess / SAM 2.1 env ---
if [[ ! -x "$TB/envs/preprocess/bin/python" ]]; then
  mm create -p "$TB/envs/preprocess" python=3.12
  uv pip install --python "$TB/envs/preprocess/bin/python" \
    --index-url https://download.pytorch.org/whl/cu128 torch torchvision
  uv pip install --python "$TB/envs/preprocess/bin/python" \
    transformers>=4.49.0 accelerate huggingface_hub pillow opencv-python-headless numpy scipy scikit-image sam-2 || \
  uv pip install --python "$TB/envs/preprocess/bin/python" \
    transformers accelerate huggingface_hub pillow opencv-python-headless numpy scipy scikit-image
fi

# --- 6. Verify bootstrap ---
render-python - "$TB/outputs/bootstrap_report.json" <<'PY'
import json, subprocess, sys
import bpy
ffmpeg_v = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "CUDA"
p.get_devices()
cuda_devs = [d.name for d in p.devices if d.type == "CUDA"]
rep = {"bpy_version": bpy.app.version_string, "ffmpeg": ffmpeg_v, "cuda_devices": cuda_devs}
json.dump(rep, open(sys.argv[1], "w"), indent=2)
print(json.dumps(rep))
PY
echo "[bootstrap] DONE"
