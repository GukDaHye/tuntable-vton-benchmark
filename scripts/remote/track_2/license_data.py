"""License audit for Track 2. Licences were read at the listed source on 2026-12-30.

commercial_ok refers to the component as used here, not legal advice.
"""


def c(name, role, code, weights, ok, src, replace=None, note=None, loaded=True):
    d = {"component": name, "role": role, "code_license": code, "weights_and_prior_license": weights,
         "commercial_ok": ok, "loaded_at_runtime": loaded, "source": src}
    if replace:
        d["commercial_replacement"] = replace
    if note:
        d["note"] = note
    return d


SMPLX_ALT = ("Buy the Meshcapade/MPI commercial SMPL-X licence (covers the template, not LHM's non-commercial training inputs), or "
             "retrain LHM's query points and skinning on an Apache-2.0 body (GNM, MHR or Naver Anny).")

LICENSE_AUDIT = {
    "summary": {
        "commercial_ready": False,
        "blocking_components": ["SMPL-X (code + model)", "FLAME 2019", "Multi-HMR 896-L", "Sapiens-1B", "VGGHeads",
                                "FASHN Human Parser (NVIDIA SegFormer licence)", "GFPGAN StyleGAN2/DFDNet portions",
                                "ArcFace ResNet18 (no licence stated)"],
        "note": "'Apache-2.0' is true for the LHM repository licence file and the FASHN VTON code/weights, but not for the full "
                "runtime of either stage."},
    "components": [
        c("fashn-AI/fashn-vton-1.5", "2D upper-garment swap", "Apache-2.0", "Apache-2.0", True,
          "github LICENSE; huggingface.co/fashn-ai/fashn-vton-1.5"),
        c("fashn-ai/fashn-human-parser", "clothing/body segmentation inside FASHN VTON",
          "NVIDIA Source Code License for SegFormer (inherited)",
          "NVIDIA Source Code License for SegFormer: research or evaluation only (sec. 3.3)", False,
          "huggingface.co/fashn-ai/fashn-human-parser; github NVlabs/SegFormer LICENSE",
          "Skip it: the garments already have SAM 2.1 masks and segmentation-free mode does not mask the person; or train a parser "
          "on a permissive backbone. FASHN's paid licence is another route.",
          "Pulled in automatically by the pipeline; FASHN's README links to it as a third-party licence."),
        c("DWPose / YOLOX (ONNX)", "person keypoints inside FASHN VTON", "Apache-2.0", "Apache-2.0", True,
          "huggingface.co/fashn-ai/DWPose"),
        c("aigc3d/LHM", "single-image 3DGS avatar", "Apache-2.0 (repo LICENSE), but it vendors MPI smplx code",
          "CC-BY-4.0 for 3DAIGC/LHM-1B model card", False,
          "github aigc3d/LHM LICENSE; huggingface.co/3DAIGC/LHM-1B README",
          "Retrain without SMPL-X/Sapiens conditioning, or use a licensed avatar vendor.",
          "The checkpoint licence is permissive with attribution, but the model cannot run without the non-commercial priors below."),
        c("LHM/models/rendering/smplx (vendored) and pip smplx", "body model layers",
          "MPI non-commercial scientific research licence", None, False, "LICENSE file inside the LHM repo folder; github vchoutas/smplx",
          SMPLX_ALT),
        c("SMPL-X body model (SMPLX_NEUTRAL/MALE/FEMALE.npz)", "query points, skinning, pose", None,
          "MPI non-commercial scientific research licence", False, "smplx LICENSE", SMPLX_ALT),
        c("MANO_SMPLX_vertex_ids.pkl", "hand vertex index lookup", None, "MPI non-commercial scientific research licence",
          False, "smplx LICENSE", "Goes away with SMPL-X."),
        c("FLAME (2019/generic_model.pkl, FLAME_NEUTRAL.pkl)", "expression basis for the head", None,
          "MPI non-commercial scientific research licence", False, "flame.is.tue.mpg.de/modellicense.html",
          "GNM Head (Apache-2.0)."),
        c("Multi-HMR 896-L", "body shape and pose from the photo", "NAVER non-commercial licence",
          "NAVER non-commercial licence", False, "github naver/multi-hmr LICENSE.txt",
          "Fit an Apache-2.0 body (GNM/MHR/Anny) to DWPose keypoints; this track needs one static pose and shape only.",
          "NAVER publishes an Anny-based checkpoint under a separate licence that was not reviewed here."),
        c("Sapiens-1B", "body image encoder", "CC-BY-NC-4.0", "CC-BY-NC-4.0", False,
          "github facebookresearch/sapiens LICENSE; huggingface.co/facebook/sapiens-pretrain-1b",
          "DINOv2 (Apache-2.0) at high resolution, with LHM retrained."),
        c("DINOv2 ViT-L/14 reg", "head image encoder", "Apache-2.0", "Apache-2.0", True, "github facebookresearch/dinov2 LICENSE"),
        c("SAM 2.1 Hiera-L", "person mask", "Apache-2.0", "Apache-2.0", True, "github hitsz-zuoqi/sam2 LICENSE"),
        c("BiRefNet", "box prior for SAM 2.1", "MIT", "MIT", True, "github ZhengPeng7/BiRefNet LICENSE"),
        c("VGGHeads-L (via GAGAvatar_track files)", "head crop", "MIT", "CC-BY-NC-4.0", False,
          "github KupynOrest/head_detector LICENSE; huggingface.co/okupyn/vgg_heads",
          "YOLOX/DWPose face keypoints (Apache-2.0) are enough to crop the head."),
        c("GFPGAN v1.3", "face super-resolution on LHM's head input",
          "Apache-2.0 except StyleGAN2 (NVIDIA non-commercial) and DFDNet (CC BY-NC-SA 4.0) portions",
          "Same repository licence; no separate weights licence", False, "github TencentARC/GFPGAN LICENSE",
          "Disable face enhancement (Real-ESRGAN only, BSD-3-Clause)."),
        c("Real-ESRGAN / BasicSR / facexlib", "super-resolution, face alignment", "BSD-3-Clause / Apache-2.0 / MIT",
          "Same as code; facexlib detector weights have no separate licence", True, "github LICENSE files"),
        c("ArcFace ResNet18", "identity loss network, built by the model constructor but unused in inference",
          "No licence stated (ronghuaiyang/arcface-pytorch)", "No licence stated", False, "GitHub API: license null",
          "Remove: it is training-only."),
        c("gsplat 1.4.0", "Gaussian rasteriser actually used", "Apache-2.0", None, True, "github nerfstudio-project/gsplat LICENSE"),
        c("diff-gaussian-rasterization (Inria)", "LHM's default rasteriser", "Inria/MPII non-commercial research licence", None, False,
          "github graphdeco-inria/gaussian-splatting LICENSE.md", "Already replaced by gsplat in this track.",
          "NOT installed: LHM's import is satisfied by a stub that raises if called.", loaded=False),
        c("PyTorch3D 0.7.6", "KNN, mesh subdivision, transforms", "BSD-3-Clause", None, True, "github facebookresearch/pytorch3d"),
        c("FFmpeg + libx264", "MP4 encoding", "GPL-2.0-or-later when built with libx264", None, True, "contract.json asks for libx264",
          "Use an LGPL build with NVENC if FFmpeg is redistributed.",
          "Called as a separate program; GPL terms matter only when distributing the binary."),
    ],
}
