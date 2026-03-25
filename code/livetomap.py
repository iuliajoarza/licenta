"""
livetomap.py
Afiseaza depth map in timp real din camera telefonului (sau webcam local).

Exemple:
	python livetomap.py --source 0
	python livetomap.py --source http://192.168.1.120:8080/video --side-by-side --colormap
	python livetomap.py --source http://192.168.1.120:8080/video --save

Note:
	- Pentru Android, poti folosi aplicatia IP Webcam.
	- Telefonul si laptopul trebuie sa fie in aceeasi retea Wi-Fi.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from videotomap import (
	DEPTH_MAX,
	DEPTH_MIN,
	IMAGE_H,
	IMAGE_W,
	OUTPUT_DEPTH_DIR,
	RGB_MEAN,
	RGB_STD,
	SimpleDepthUNet,
)


def resolve_model_path(model_arg: str | None) -> Path:
	if model_arg:
		model_path = Path(model_arg)
		if not model_path.exists():
			sys.exit(f'Eroare: modelul {model_path} nu exista.')
		return model_path

	candidates = [
		Path(__file__).parent.parent / 'models' / 'best_model.pth',
		Path('models') / 'best_model.pth',
		Path('best_model.pth'),
	]
	model_path = next((path for path in candidates if path.exists()), None)
	if model_path is None:
		sys.exit('Eroare: nu gasesc best_model.pth. Specifica --model <cale>.')
	return model_path


def parse_source(source: str):
	if source.isdigit():
		return int(source)
	return source


def sanitize_name(value: str) -> str:
	safe = re.sub(r'[^a-zA-Z0-9._-]+', '_', value)
	return safe.strip('_') or 'stream'


def build_default_output(source: str) -> Path:
	stamp = time.strftime('%Y%m%d_%H%M%S')
	return OUTPUT_DEPTH_DIR / f'live_{sanitize_name(source)}_{stamp}.mp4'


def load_model(device: torch.device, model_path: Path) -> SimpleDepthUNet:
	model = SimpleDepthUNet(base_ch=32, dropout=0.0).to(device)
	ckpt = torch.load(model_path, map_location=device, weights_only=False)
	state = ckpt.get('model_state_dict', ckpt)
	model.load_state_dict(state)
	model.eval()
	return model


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


def preprocess_model_input(frame_bgr_fitted: np.ndarray, device: torch.device) -> torch.Tensor:
	rgb = cv2.cvtColor(frame_bgr_fitted, cv2.COLOR_BGR2RGB)
	rgb = rgb.astype(np.float32) / 255.0
	rgb = (rgb - RGB_MEAN) / RGB_STD
	tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
	return tensor


def depth_to_image(depth_map: np.ndarray, use_colormap: bool, vis_mode: str,
				   vis_max_depth: float, auto_pmin: float, auto_pmax: float) -> np.ndarray:
	d = np.clip(depth_map, DEPTH_MIN, DEPTH_MAX)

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

	d_norm = np.clip(1.0 - d_norm, 0.0, 1.0)
	d_uint8 = (d_norm * 255).astype(np.uint8)
	if use_colormap:
		return cv2.applyColorMap(d_uint8, cv2.COLORMAP_MAGMA)
	return cv2.cvtColor(d_uint8, cv2.COLOR_GRAY2BGR)


def main():
	parser = argparse.ArgumentParser(description='Live camera/telefon → depth map')
	parser.add_argument(
		'--source',
		default='0',
		help='Sursa video: index camera (0,1,2) sau URL stream (ex: http://ip:8080/video)',
	)
	parser.add_argument('--model', default=None, help='Cale checkpoint .pth')
	parser.add_argument('--colormap', action='store_true', help='Colormap magma pe depth')
	parser.add_argument('--side-by-side', action='store_true', dest='side_by_side',
						help='Afiseaza RGB + depth unul langa altul')
	parser.add_argument('--save', action='store_true', help='Salveaza stream-ul procesat in MP4')
	parser.add_argument('--output', default=None, help='Cale output MP4 (folosit cu --save)')
	parser.add_argument(
		'--fit-mode',
		choices=['crop', 'stretch'],
		default='crop',
		help='Potrivire imagine pentru model: crop (recomandat) sau stretch.',
	)
	parser.add_argument(
		'--vis-max-depth',
		type=float,
		default=DEPTH_MAX,
		help='Distanta maxima afisata (metri). Exemplu: 4.0 pentru focus pe proximitate.',
	)
	parser.add_argument(
		'--vis-mode',
		choices=['fixed', 'auto'],
		default='fixed',
		help='fixed: scala fixa [DEPTH_MIN, vis-max-depth], auto: scala pe percentile per cadru.',
	)
	parser.add_argument('--auto-pmin', type=float, default=5.0,
						help='Percentila minima pentru --vis-mode auto (implicit 5).')
	parser.add_argument('--auto-pmax', type=float, default=95.0,
						help='Percentila maxima pentru --vis-mode auto (implicit 95).')
	parser.add_argument('--smooth-alpha', type=float, default=0.7,
						help='Smoothing temporal [0..0.99]. 0 = fara smoothing.')
	args = parser.parse_args()
	if args.vis_max_depth <= DEPTH_MIN:
		sys.exit(f'Eroare: --vis-max-depth trebuie sa fie > {DEPTH_MIN}')
	if not (0.0 <= args.smooth_alpha < 1.0):
		sys.exit('Eroare: --smooth-alpha trebuie sa fie in intervalul [0.0, 1.0).')
	if not (0.0 <= args.auto_pmin < args.auto_pmax <= 100.0):
		sys.exit('Eroare: percentilele pentru auto-range sunt invalide.')

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	model_path = resolve_model_path(args.model)
	model = load_model(device, model_path)

	source = parse_source(args.source)
	cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		sys.exit(f'Eroare: nu pot deschide sursa video: {args.source}')

	output_path = None
	writer = None
	if args.save:
		output_path = Path(args.output) if args.output else build_default_output(args.source)
		output_path.parent.mkdir(parents=True, exist_ok=True)
		fps = cap.get(cv2.CAP_PROP_FPS)
		if not fps or fps <= 1.0:
			fps = 20.0
		out_w = IMAGE_W * 2 if args.side_by_side else IMAGE_W
		out_h = IMAGE_H
		fourcc = cv2.VideoWriter_fourcc(*'mp4v')
		writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

	print(f'Device: {device}')
	print(f'Sursa: {args.source}')
	print(f'Model: {model_path}')
	print(f'Preprocesare input: {args.fit_mode} -> {IMAGE_W}x{IMAGE_H}')
	print(f'Viz mode: {args.vis_mode} | smooth alpha: {args.smooth_alpha:.2f}')
	print(f'Vizualizare depth: {DEPTH_MIN:.3f}m .. {args.vis_max_depth:.1f}m')
	if output_path:
		print(f'Salvare: {output_path}')
	print("Apasa 'q' pentru iesire.")

	prev_time = time.time()
	prev_depth_map = None
	with torch.no_grad():
		while True:
			ret, frame = cap.read()
			if not ret:
				print('Stream intrerupt sau frame invalid.')
				break

			frame_fitted = fit_frame_for_model(frame, args.fit_mode)
			inp = preprocess_model_input(frame_fitted, device)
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
			)

			if args.side_by_side:
				out_frame = np.concatenate([frame_fitted, depth_img], axis=1)
			else:
				out_frame = depth_img

			now = time.time()
			fps_live = 1.0 / max(now - prev_time, 1e-6)
			prev_time = now
			cv2.putText(
				out_frame,
				f'FPS: {fps_live:.1f}',
				(10, 24),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.7,
				(0, 255, 0),
				2,
				cv2.LINE_AA,
			)
			cv2.putText(
				out_frame,
				f'Range: {DEPTH_MIN:.1f}-{args.vis_max_depth:.1f}m',
				(10, 50),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.6,
				(0, 255, 255),
				2,
				cv2.LINE_AA,
			)

			if writer is not None:
				writer.write(out_frame)

			cv2.imshow('Live Depth Map', out_frame)
			if cv2.waitKey(1) & 0xFF == ord('q'):
				break

	cap.release()
	if writer is not None:
		writer.release()
	cv2.destroyAllWindows()

	if output_path:
		print(f'Video salvat in: {output_path}')


if __name__ == '__main__':
	main()
