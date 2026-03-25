"""
createvideo.py
Creeaza un video MP4 dintr-o secventa de cadre KITTI (image_02/data/*.png).
Videoul rezultat poate fi dat direct la videotomap.py pentru a genera depth map.

Utilizare:
    python createvideo.py                          # listeaza secventele disponibile
    python createvideo.py --drive 0001             # drive-ul 0001 din prima zi disponibila
    python createvideo.py --drive 0001 --date 2011_09_26
    python createvideo.py --drive 0001 --output myvideo.mp4 --fps 10

Argumente:
    --drive     Numarul drive-ului (ex: 0001). Daca lipseste, listeaza toate optiunile.
    --date      Data (ex: 2011_09_26). Implicit: prima data gasita.
    --output    Cale fisier MP4 output. Implicit: results/rgb_videos/<date>_<drive>.mp4
    --fps       Frame-rate pentru video output (implicit: 10).
    --max       Numarul maxim de cadre de folosit (implicit: toate).
"""

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT    = Path(__file__).parent.parent
DATASET_ROOT    = PROJECT_ROOT / 'dataset'
OUTPUT_VIDEO_DIR = PROJECT_ROOT / 'results' / 'rgb_videos'
CAMERA          = 'image_02'


def find_all_sequences():
    """Returneaza o lista de (date_str, drive_str, frames_dir) pentru toate secventele."""
    seqs = []
    for date_dir in sorted(DATASET_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith('201'):
            continue
        for drive_dir in sorted(date_dir.iterdir()):
            if 'sync' not in drive_dir.name:
                continue
            frames_dir = drive_dir / CAMERA / 'data'
            if frames_dir.exists():
                seqs.append((date_dir.name, drive_dir.name, frames_dir))
    return seqs


def list_sequences(seqs):
    print(f"\n{'DATA':<15}  {'DRIVE':<40}  {'CADRE':>6}")
    print('-' * 65)
    for date, drive, frames_dir in seqs:
        n = len(list(frames_dir.glob('*.png')))
        print(f"{date:<15}  {drive:<40}  {n:>6}")
    print(f"\nTotal secvente: {len(seqs)}")
    print("\nExemplu utilizare:")
    print(f"  python createvideo.py --drive {seqs[0][1].split('_drive_')[1].split('_')[0]} --date {seqs[0][0]}")


def make_video(frames_dir: Path, output_path: Path, fps: float, max_frames: int):
    frames = sorted(frames_dir.glob('*.png'))
    if not frames:
        sys.exit(f'Eroare: nu am gasit frame-uri PNG in {frames_dir}')

    if max_frames:
        frames = frames[:max_frames]

    # Citeste primul frame ca sa aflam rezolutia
    first = cv2.imread(str(frames[0]))
    if first is None:
        sys.exit(f'Eroare: nu pot citi {frames[0]}')
    h, w = first.shape[:2]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    print(f'Rezolutie cadre: {w}x{h}')
    print(f'Cadre de procesat: {len(frames)}')
    print(f'FPS: {fps}')
    print(f'Output: {output_path}')
    print('Scriere video...')

    for i, frame_path in enumerate(frames):
        img = cv2.imread(str(frame_path))
        if img is None:
            print(f'  Atentie: nu pot citi {frame_path.name}, sar peste.')
            continue
        writer.write(img)
        if (i + 1) % 50 == 0:
            print(f'  {i + 1}/{len(frames)}', end='\r')

    writer.release()
    duration = len(frames) / fps
    print(f'\nGata! {len(frames)} cadre → {output_path}  ({duration:.1f}s la {fps}fps)')
    print(f'\nPentru depth map, ruleaza:')
    print(f'  python videotomap.py --input {output_path} --colormap --side-by-side')


def main():
    parser = argparse.ArgumentParser(
        description='Creeaza un video MP4 dintr-o secventa KITTI image_02'
    )
    parser.add_argument('--drive',  default=None, help='Numarul drive-ului (ex: 0001)')
    parser.add_argument('--date',   default=None, help='Data (ex: 2011_09_26)')
    parser.add_argument('--output', default=None, help='Cale fisier .mp4 output')
    parser.add_argument('--fps',    type=float, default=10.0, help='Frame rate (implicit: 10)')
    parser.add_argument('--max',    type=int,   default=None, help='Max cadre de folosit')
    args = parser.parse_args()

    seqs = find_all_sequences()
    if not seqs:
        sys.exit(f'Eroare: nu am gasit nicio secventa in {DATASET_ROOT}')

    if args.drive is None:
        list_sequences(seqs)
        return

    # Filtreaza dupa data si drive
    matches = []
    for date, drive, frames_dir in seqs:
        drive_num = drive.split('_drive_')[1].split('_')[0]
        if drive_num == args.drive or drive.endswith(f'_drive_{args.drive}_sync'):
            if args.date is None or date == args.date:
                matches.append((date, drive, frames_dir))

    if not matches:
        print(f'Eroare: nu am gasit drive-ul {args.drive}', end='')
        if args.date:
            print(f' pentru data {args.date}')
        else:
            print()
        print('\nSecvente disponibile:')
        list_sequences(seqs)
        sys.exit(1)

    if len(matches) > 1:
        print(f'Gasit {len(matches)} secvente pentru drive {args.drive}. Folosesc prima:')
        for m in matches:
            print(f'  {m[0]} / {m[1]}')
        print()

    date, drive, frames_dir = matches[0]

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = OUTPUT_VIDEO_DIR / f'{date}_{drive}.mp4'

    make_video(frames_dir, output_path, args.fps, args.max)


if __name__ == '__main__':
    main()
