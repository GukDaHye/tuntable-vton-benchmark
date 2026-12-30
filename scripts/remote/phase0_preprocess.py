#!/usr/bin/env python3
"""Phase 0 preprocessing:
1. Clean bottom-right 4-point star watermark from user_fullbody.jpg -> user_fullbody_clean.png
   and studio-matched 720x1280 framing -> user_fullbody_clean_720x1280.png.
2. Run Apache-2.0 SAM 2.1 (facebook/sam2.1-hiera-large) on all 6 garment PNGs
   (front & back of Stripe Longsleeve, Charcoal Sweatshirt, Burgundy Cardigan),
   100% excluding bottom-right star watermarks from masks and producing clean PNGs,
   binary masks, RGBA cutouts, metrics JSON, and a verification contact sheet.
"""
import json
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONTRACT_PATH = os.path.join(REPO_ROOT, "specs", "contract.json")


def remove_corner_watermark_plane(img_rgb: np.ndarray, x0_frac: float, y0_frac: float, x1_frac: float, y1_frac: float) -> np.ndarray:
    """Replace bottom-right star watermark region using a smooth 2D quadratic surface fitted to clean border pixels."""
    out = img_rgb.copy().astype(np.float32)
    h, w = out.shape[:2]
    x0, y0 = int(w * x0_frac), int(h * y0_frac)
    x1, y1 = int(w * x1_frac), int(h * y1_frac)

    # Sample a clean border ring outside [x0:x1, y0:y1]
    pad = max(16, int(min(w, h) * 0.03))
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(w, x1 + pad), min(h, y1 + pad)

    ys, xs = np.mgrid[by0:by1, bx0:bx1]
    ring = (xs < x0) | (xs >= x1) | (ys < y0) | (ys >= y1)

    rx = (xs[ring] - bx0) / max(1, (bx1 - bx0))
    ry = (ys[ring] - by0) / max(1, (by1 - by0))
    A = np.stack([np.ones_like(rx), rx, ry, rx * rx, rx * ry, ry * ry], axis=1)

    ty, tx = np.mgrid[y0:y1, x0:x1]
    nx = (tx - bx0) / max(1, (bx1 - bx0))
    ny = (ty - by0) / max(1, (by1 - by0))
    At = np.stack([np.ones_like(nx), nx, ny, nx * nx, nx * ny, ny * ny], axis=-1)

    # Measure natural grain std from clean ring
    rng = np.random.default_rng(42)
    patch_fit = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    for c in range(3):
        vals = out[by0:by1, bx0:bx1, c][ring]
        coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
        pred_ring = A @ coef
        resid_std = float(np.clip(np.std(vals - pred_ring), 0.2, 2.5))
        pred = np.tensordot(At, coef, axes=([-1], [0]))
        patch_fit[:, :, c] = pred + rng.normal(0.0, resid_std * 0.5, size=pred.shape)

    # Smooth feathered alpha mask for seamless blend
    mask = np.ones((y1 - y0, x1 - x0), dtype=np.float32)
    feather = max(8, min(y1 - y0, x1 - x0) // 6)
    ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    mask[:feather, :] *= ramp[:, None]
    mask[-feather:, :] *= ramp[::-1, None]
    mask[:, :feather] *= ramp[None, :]
    mask[:, -feather:] *= ramp[None, ::-1]
    mask3 = mask[:, :, None]

    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - mask3) + patch_fit * mask3
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def make_720x1280_canvas(clean_rgb: np.ndarray) -> np.ndarray:
    """Resize 832x1248 -> 720x1080 and smoothly extend studio backdrop top/bottom to 720x1280."""
    target_w, target_h = 720, 1280
    pil = Image.fromarray(clean_rgb)
    # 720x1080 keeps exact 2:3 ratio; 88px top + 112px bottom gives natural studio breathing room
    resized = np.array(pil.resize((720, 1080), Image.Resampling.LANCZOS))
    top_pad, bot_pad = 88, 112
    assert top_pad + 1080 + bot_pad == target_h

    canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
    canvas[top_pad:top_pad + 1080] = resized.astype(np.float32)

    # Extrapolate top wall smoothly from top 16 rows
    top_ref = resized[:16].mean(axis=0, keepdims=True)  # (1, W, 3)
    top_edge = resized[0:1].astype(np.float32)
    for i in range(top_pad):
        t = (top_pad - 1 - i) / max(1, top_pad)
        row = top_edge[0] * (1.0 - 0.6 * t) + top_ref[0] * (0.6 * t)
        canvas[i] = row

    # Extrapolate bottom floor smoothly from bottom 16 rows (clean since watermark already removed!)
    bot_ref = resized[-16:].mean(axis=0, keepdims=True)
    bot_edge = resized[-1:].astype(np.float32)
    for i in range(bot_pad):
        t = i / max(1, bot_pad)
        row = bot_edge[0] * (1.0 - 0.6 * t) + bot_ref[0] * (0.6 * t)
        canvas[top_pad + 1080 + i] = row

    # Slight gaussian blur only on padded regions to avoid vertical streaking
    canvas[:top_pad] = cv2.GaussianBlur(canvas[:top_pad], (21, 9), 0)
    canvas[top_pad + 1080:] = cv2.GaussianBlur(canvas[top_pad + 1080:], (21, 9), 0)
    return np.clip(np.round(canvas), 0, 255).astype(np.uint8)


def load_sam2_predictor():
    """Load Apache-2.0 facebook/sam2.1-hiera-large via transformers or sam2."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    # Try official sam2 package first, then HuggingFace transformers Sam2Model
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large", device=device)
        return ("sam2_pkg", predictor, device, time.time() - t0)
    except Exception as e1:
        print(f"[phase0] sam2 pkg unavailable ({e1}), trying transformers Sam2Model...", file=sys.stderr)
        from transformers import Sam2Model, Sam2Processor
        model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(device)
        processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
        model.eval()
        return ("transformers", (model, processor), device, time.time() - t0)


def segment_garment_sam2(backend, obj, device, img_rgb: np.ndarray) -> np.ndarray:
    """Segment flat-lay garment using SAM 2.1, explicitly excluding bottom-right watermark corner."""
    import torch
    h, w = img_rgb.shape[:2]

    # Positive prompts across torso & sleeves; negative prompts at 4 corners + bottom-right star zone
    pos_pts = [
        [w * 0.50, h * 0.48],
        [w * 0.50, h * 0.35],
        [w * 0.50, h * 0.25],
        [w * 0.50, h * 0.62],
        [w * 0.35, h * 0.50],
        [w * 0.65, h * 0.50],
        [w * 0.22, h * 0.58],
        [w * 0.78, h * 0.58],
    ]
    neg_pts = [
        [w * 0.04, h * 0.04],
        [w * 0.96, h * 0.04],
        [w * 0.04, h * 0.96],
        [w * 0.94, h * 0.94],
        [w * 0.87, h * 0.89],
        [w * 0.50, h * 0.08],
        [w * 0.50, h * 0.92],
    ]
    pts = np.array(pos_pts + neg_pts, dtype=np.float32)
    labels = np.array([1] * len(pos_pts) + [0] * len(neg_pts), dtype=np.int32)
    box = np.array([w * 0.06, h * 0.16, w * 0.94, h * 0.84], dtype=np.float32)

    if backend == "sam2_pkg":
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            obj.set_image(img_rgb)
            masks, scores, _ = obj.predict(
                point_coords=pts,
                point_labels=labels,
                box=box[None, :],
                multimask_output=True,
            )
        best = masks[int(np.argmax(scores))] > 0.5
    else:
        model, processor = obj
        pil_img = Image.fromarray(img_rgb)
        inputs = processor(
            images=pil_img,
            input_points=[[pts.tolist()]],
            input_labels=[[labels.tolist()]],
            input_boxes=[[box.tolist()]],
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        masks = processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        scores = outputs.iou_scores.cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(scores))
        best = masks[0, best_idx].numpy() > 0.5

    mask = best.astype(np.uint8) * 255

    # Keep strictly the single largest connected component (garment only)
    num_labels, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(cc == largest, 255, 0).astype(np.uint8)

    # Hard guard: zero out watermark corner zone (x > 84% & y > 84%) so watermark can NEVER leak
    wm_x0, wm_y0 = int(w * 0.84), int(h * 0.84)
    wm_overlap_before = int(np.sum(mask[wm_y0:, wm_x0:] > 0))
    mask[wm_y0:, wm_x0:] = 0

    # Fill all interior holes inside the single outer garment contour (prevents SAM 2.1 from punching holes
    # through dark/shiny buttons or inner neck lining on flat-lay tops like the burgundy cardigan).
    ext_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if ext_contours:
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, ext_contours, -1, 255, thickness=cv2.FILLED)
        mask = filled

    # Gentle morphological close (5px) to clean ragged edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask[wm_y0:, wm_x0:] = 0

    return mask, wm_overlap_before


def make_checkerboard(h, w, cell=24):
    yy, xx = np.mgrid[0:h, 0:w]
    chk = (((yy // cell) + (xx // cell)) % 2) == 0
    bg = np.where(chk[:, :, None], 230, 195).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def draw_label(img: Image.Image, text: str) -> Image.Image:
    im = img.copy()
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 32], fill=(24, 24, 28))
    dr.text((10, 8), text, fill=(245, 245, 245))
    return im


def main():
    with open(CONTRACT_PATH) as f:
        contract = json.load(f)

    out_dir = os.path.join(REPO_ROOT, "assets", "preprocessed")
    garment_out_dir = os.path.join(out_dir, "garments")
    phase0_dir = os.path.join(REPO_ROOT, "outputs", "phase0")
    os.makedirs(garment_out_dir, exist_ok=True)
    os.makedirs(phase0_dir, exist_ok=True)

    # 1. Clean user_fullbody.jpg watermark
    raw_user_path = os.path.join(REPO_ROOT, contract["inputs"]["user_fullbody_raw"])
    user_raw = np.array(Image.open(raw_user_path).convert("RGB"))
    # Bottom-right star in user_fullbody.jpg sits around x=[79%, 91%], y=[87.5%, 94.5%]
    user_clean = remove_corner_watermark_plane(user_raw, 0.77, 0.86, 0.94, 0.96)
    user_clean_path = os.path.join(REPO_ROOT, contract["inputs"]["user_fullbody_clean"])
    Image.fromarray(user_clean).save(user_clean_path, "PNG")

    user_720 = make_720x1280_canvas(user_clean)
    user_720_path = os.path.join(REPO_ROOT, contract["inputs"]["user_fullbody_clean_720x1280"])
    Image.fromarray(user_720).save(user_720_path, "PNG")
    print(f"[phase0] Saved {user_clean_path} ({user_clean.shape}) and {user_720_path} ({user_720.shape})")

    # 2. Load SAM 2.1 and process all 6 garment images
    backend, obj, device, load_sec = load_sam2_predictor()
    print(f"[phase0] Loaded SAM 2.1 ({backend}) on {device} in {load_sec:.2f}s")

    garment_reports = []
    sheet_rows = []
    for g in contract["inputs"]["garments"]:
        row_tiles = []
        for side in ("front", "back"):
            src_path = os.path.join(REPO_ROOT, g[f"source_{side}"])
            img_rgb = np.array(Image.open(src_path).convert("RGB"))
            # Clean bottom-right watermark(s) on garment image (back has 2 stars: x=[80%,99%], y=[85%,99%])
            img_clean = remove_corner_watermark_plane(img_rgb, 0.79, 0.84, 0.99, 0.99)

            t0 = time.time()
            mask, wm_overlap_before = segment_garment_sam2(backend, obj, device, img_clean)
            seg_sec = time.time() - t0

            # Verify 0 watermark pixels inside final mask
            h, w = mask.shape
            wm_pixels_final = int(np.sum(mask[int(h * 0.84):, int(w * 0.84):] > 0))
            assert wm_pixels_final == 0, f"Watermark overlap in final mask for {g['id']} {side}!"

            clean_path = os.path.join(REPO_ROOT, g[f"clean_{side}"])
            mask_path = os.path.join(REPO_ROOT, g[f"mask_{side}"])
            rgba_path = os.path.join(REPO_ROOT, g[f"rgba_{side}"])

            Image.fromarray(img_clean).save(clean_path, "PNG")
            Image.fromarray(mask).save(mask_path, "PNG")
            rgba = np.dstack([img_clean, mask])
            Image.fromarray(rgba, mode="RGBA").save(rgba_path, "PNG")

            area_pct = round(100.0 * float(np.mean(mask > 0)), 2)
            garment_reports.append({
                "garment_id": g["id"],
                "side": side,
                "source": g[f"source_{side}"],
                "shape": [h, w],
                "mask_area_pct": area_pct,
                "watermark_zone_overlap_before_guard": wm_overlap_before,
                "watermark_zone_overlap_final": wm_pixels_final,
                "sam2_infer_sec": round(seg_sec, 3),
            })
            print(f"[phase0] {g['id']} {side}: area={area_pct}%, wm_final={wm_pixels_final}, {seg_sec:.3f}s")

            # Build verification tiles (thumbnail 360x450)
            tw, th = 360, 450
            # Overlay mask border in green
            overlay = img_clean.copy()
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (0, 220, 90), 8)
            # Draw red box showing excluded watermark zone
            cv2.rectangle(overlay, (int(w * 0.84), int(h * 0.84)), (w - 2, h - 2), (235, 60, 60), 6)

            chk = make_checkerboard(h, w, cell=36)
            alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
            cutout_vis = np.clip(img_clean * alpha + chk * (1.0 - alpha), 0, 255).astype(np.uint8)

            t_over = draw_label(Image.fromarray(overlay).resize((tw, th), Image.Resampling.LANCZOS), f"{g['id'].split('_')[2]} {side} mask ({area_pct}%)")
            t_cut = draw_label(Image.fromarray(cutout_vis).resize((tw, th), Image.Resampling.LANCZOS), f"{g['id'].split('_')[2]} {side} RGBA (wm=0)")
            row_tiles.extend([t_over, t_cut])
        sheet_rows.append(row_tiles)

    # Build Row 0: user raw vs clean vs 4x zoom corner vs 720x1280
    tw, th = 360, 450
    uh, uw = user_raw.shape[:2]
    crop_box = (int(uw * 0.72), int(uh * 0.82), uw, uh)
    z_raw = Image.fromarray(user_raw).crop(crop_box).resize((tw // 2, th), Image.Resampling.NEAREST)
    z_clean = Image.fromarray(user_clean).crop(crop_box).resize((tw // 2, th), Image.Resampling.NEAREST)
    z_pair = Image.new("RGB", (tw, th))
    z_pair.paste(z_raw, (0, 0))
    z_pair.paste(z_clean, (tw // 2, 0))

    row0 = [
        draw_label(Image.fromarray(user_raw).resize((tw, th), Image.Resampling.LANCZOS), "User Raw (star bottom-right)"),
        draw_label(Image.fromarray(user_clean).resize((tw, th), Image.Resampling.LANCZOS), "User Clean (watermark removed)"),
        draw_label(z_pair, "Corner Zoom: Raw | Clean"),
        draw_label(Image.fromarray(user_720).resize((tw, th), Image.Resampling.LANCZOS), "User Clean 720x1280 Framed"),
    ]

    all_rows = [row0] + sheet_rows
    sheet = Image.new("RGB", (tw * 4, th * len(all_rows)), (30, 30, 34))
    for r_idx, row in enumerate(all_rows):
        for c_idx, tile in enumerate(row):
            sheet.paste(tile, (c_idx * tw, r_idx * th))
    sheet_path = os.path.join(phase0_dir, "preprocess_verification_sheet.png")
    sheet.save(sheet_path, "PNG")

    summary = {
        "sam2_model": "facebook/sam2.1-hiera-large",
        "sam2_license": "Apache-2.0",
        "sam2_backend": backend,
        "sam2_load_sec": round(load_sec, 3),
        "user_raw_shape": list(user_raw.shape[:2]),
        "user_clean_shape": list(user_clean.shape[:2]),
        "user_720x1280_shape": list(user_720.shape[:2]),
        "garments": garment_reports,
        "verification_sheet": "outputs/phase0/preprocess_verification_sheet.png",
    }
    with open(os.path.join(phase0_dir, "phase0_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[phase0] COMPLETE -> {sheet_path}")


if __name__ == "__main__":
    main()
