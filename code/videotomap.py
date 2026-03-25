"""
videotomap.py
Converteste un video RGB in video depth map folosind SimpleDepthUNet (best_model.pth).

Utilizare:
    python videotomap.py --input <cale_video> [--output <cale_output>] [--colormap] [--side-by-side]

Argumente:
    --input          Calea catre videoul de intrare (obligatoriu)
    --output         Calea catre videoul de iesire (implicit: results/depth_videos/<input>_depth.mp4)
    --model          Calea catre checkpoint (implicit: ../models/best_model.pth)
    --colormap       Aplica colormap 'magma' pe depth (implicit: gri)
    --side-by-side   Afiseaza RGB si depth unul langa altul in output
    --fit-mode       Potrivire imagine pentru model: crop (implicit) sau stretch
    --vis-mode       fixed sau auto pentru scalarea depth-ului
    --smooth-alpha   Smoothing temporal pentru reducerea flicker-ului
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT      = Path(__file__).parent.parent
OUTPUT_DEPTH_DIR  = PROJECT_ROOT / 'results' / 'depth_videos'

# ── Constante (aceleasi ca in notebook) ───────────────────────────────────────
IMAGE_H   = 192
IMAGE_W   = 640
DEPTH_MIN = 1e-3
DEPTH_MAX = 80.0

RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Arhitectura (identica cu notebook-ul) ─────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class SimpleDepthUNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=32, dropout=0.0):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.enc1 = ConvBlock(in_ch, c1, dropout=dropout)
        self.enc2 = ConvBlock(c1, c2, dropout=dropout)
        self.enc3 = ConvBlock(c2, c3, dropout=dropout)
        self.enc4 = ConvBlock(c3, c4, dropout=dropout)

        self.pool = nn.MaxPool2d(2)

        self.up3  = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 + c3, c3, dropout=dropout)

        self.up2  = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 + c2, c2, dropout=dropout)

        self.up1  = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 + c1, c1, dropout=dropout)

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        d3 = self.up3(e4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        pred = F.softplus(self.out_conv(d1)) + DEPTH_MIN
        return torch.clamp(pred, DEPTH_MIN, DEPTH_MAX)


# ── Preprocesare frame BGR (OpenCV) → tensor normalizat ───────────────────────
def fit_frame_for_model(frame_bgr: np.ndarray, fit_mode: str) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    target_ratio = IMAGE_W / IMAGE_H
    input_ratio = w / max(h, 1)

    if fit_mode == 'stretch':
        return cv2.resize(frame_bgr, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_LINEAR)

    if input_ratio > target_ratio:
        new_w = int(h * target_ratio)
        x0 = max((w - new_w) // 2, 0)
        cropped = frame_bgr[:, x0:x0 + new_w]
    else:
        new_h = int(w / target_ratio)
        y0 = max((h - new_h) // 2, 0)
        cropped = frame_bgr[y0:y0 + new_h, :]

    return cv2.resize(cropped, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_LINEAR)


def preprocess(frame_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0
    rgb = (rgb - RGB_MEAN) / RGB_STD           # ImageNet normalizare
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return tensor


# ── Depth tensor (1,1,H,W) → imagine BGR 8-bit ────────────────────────────────
def depth_to_image(depth_map: np.ndarray, use_colormap: bool, vis_mode: str,
                   vis_max_depth: float, auto_pmin: float, auto_pmax: float,
                   sky_cutoff: float = None) -> np.ndarray:
    d = np.clip(depth_map, DEPTH_MIN, DEPTH_MAX)

    # Daca se cere, ascunde cerul setand la negru orice peste cutoff
    if sky_cutoff is not None and sky_cutoff > 0:
        d = np.where(d > sky_cutoff, DEPTH_MAX, d)

    if vis_mode == 'auto':
        lo = np.percentile(d, auto_pmin)
        hi = np.percentile(d, auto_pmax)
        if hi - lo < 1e-6:
            lo, hi = DEPTH_MIN, vis_max_depth
        d = np.clip(d, lo, hi)
        d_norm = (d - lo) / max(hi - lo, 1e-6)
    else:
        d = np.clip(d, DEPTH_MIN, vis_max_depth)
        d_norm = (d - DEPTH_MIN) / max(vis_max_depth - DEPTH_MIN, 1e-6)

    # Obiectele apropiate raman luminoase pentru a iesi in evidenta.
    d_norm  = np.clip(1.0 - d_norm, 0.0, 1.0)
    d_uint8 = (d_norm * 255).astype(np.uint8)
    if use_colormap:
        img = cv2.applyColorMap(d_uint8, cv2.COLORMAP_MAGMA)
    else:
        img = cv2.cvtColor(d_uint8, cv2.COLOR_GRAY2BGR)
    return img


def main():
    parser = argparse.ArgumentParser(description='Video → Depth Map cu SimpleDepthUNet')
    parser.add_argument('--input',        required=True,       help='Cale video intrare')
    parser.add_argument('--output',       default=None,        help='Cale video iesire')
    parser.add_argument('--model',        default=None,        help='Cale checkpoint .pth')
    parser.add_argument('--colormap',     action='store_true', help='Colormap magma')
    parser.add_argument('--fit-mode',     choices=['crop', 'stretch'], default='crop',
                        help='Potrivire imagine pentru model: crop (implicit) sau stretch')
    parser.add_argument('--vis-mode',     choices=['fixed', 'auto'], default='fixed',
                        help='fixed: scala fixa, auto: scala adaptiva per cadru')
    parser.add_argument('--vis-max-depth', type=float, default=DEPTH_MAX,
                        help='Distanta maxima afisata in metri pentru vis-mode fixed')
    parser.add_argument('--auto-pmin',    type=float, default=5.0,
                        help='Percentila minima pentru vis-mode auto')
    parser.add_argument('--auto-pmax',    type=float, default=95.0,
                        help='Percentila maxima pentru vis-mode auto')
    parser.add_argument('--smooth-alpha', type=float, default=0.7,
                        help='Smoothing temporal [0..0.99]. 0 = fara smoothing')
    parser.add_argument('--sky-cutoff', type=float, default=None,
                        help='Orice mai departe de X metri devine negru (pentru ascunderea cerului)')
    parser.add_argument('--side-by-side', action='store_true', dest='side_by_side',
                        help='RGB + depth unul langa altul')
    args = parser.parse_args()

    if args.vis_max_depth <= DEPTH_MIN:
        sys.exit(f'Eroare: --vis-max-depth trebuie sa fie > {DEPTH_MIN}')
    if not (0.0 <= args.smooth_alpha < 1.0):
        sys.exit('Eroare: --smooth-alpha trebuie sa fie in intervalul [0.0, 1.0).')
    if not (0.0 <= args.auto_pmin < args.auto_pmax <= 100.0):
        sys.exit('Eroare: percentilele pentru auto-range sunt invalide.')

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f'Eroare: videoul {input_path} nu exista.')

    # Cauta modelul: argument > langa script > radacina proiectului
    if args.model:
        model_path = Path(args.model)
    else:
        candidates = [
            Path(__file__).parent.parent / 'models' / 'best_model.pth',
            Path('models') / 'best_model.pth',
            Path('best_model.pth'),
        ]
        model_path = next((p for p in candidates if p.exists()), None)
        if model_path is None:
            sys.exit('Eroare: nu gasesc best_model.pth. Specifica --model <cale>.')

    output_path = Path(args.output) if args.output else OUTPUT_DEPTH_DIR / f'{input_path.stem}_depth.mp4'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Input:  {input_path}')
    print(f'Output: {output_path}')
    print(f'Model:  {model_path}')
    print(f'Preprocesare input: {args.fit_mode} -> {IMAGE_W}x{IMAGE_H}')
    print(f'Viz mode: {args.vis_mode} | smooth alpha: {args.smooth_alpha:.2f}')

    # ── Incarca modelul ───────────────────────────────────────────────────────
    model = SimpleDepthUNet(base_ch=32, dropout=0.0).to(device)
    ckpt  = torch.load(model_path, map_location=device, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)  # suporta ambele formate de salvare
    model.load_state_dict(state)
    model.eval()
    print(f'Model incarcat ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parametri)')

    # ── Deschide videoul ──────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        sys.exit(f'Eroare: nu pot deschide {input_path}')

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_w = IMAGE_W * 2 if args.side_by_side else IMAGE_W
    out_h = IMAGE_H

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

    frame_idx = 0
    prev_depth_map = None
    print(f'Procesare {total_frames} frame-uri...')

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_fitted = fit_frame_for_model(frame, args.fit_mode)
            inp = preprocess(frame_fitted, device)
            depth_map = model(inp)[0, 0].detach().cpu().numpy()

            if prev_depth_map is None or args.smooth_alpha <= 0.0:
                depth_vis = depth_map
                prev_depth_map = depth_map
            else:
                prev_depth_map = args.smooth_alpha * prev_depth_map + (1.0 - args.smooth_alpha) * depth_map
                depth_vis = prev_depth_map

            depth_img = depth_to_image(
                depth_vis,
                args.colormap,
                args.vis_mode,
                args.vis_max_depth,
                args.auto_pmin,
                args.auto_pmax,
                args.sky_cutoff,
            )

            if args.side_by_side:
                out_frame = np.concatenate([frame_fitted, depth_img], axis=1)
            else:
                out_frame = depth_img

            writer.write(out_frame)
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f'  {frame_idx}/{total_frames}', end='\r')

    cap.release()
    writer.release()
    print(f'\nGata! {frame_idx} frame-uri salvate in: {output_path}')


if __name__ == '__main__':
    main()
