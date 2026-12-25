#!/usr/bin/env python3
"""Check Moguli pose exports and create full-image and individual corner sheets."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.validate_pose_dataset import validate_file
from video_obb_pipeline.moguli_side import valid_quad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--expected-counts', type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    expected = json.loads(args.expected_counts.read_text()) if args.expected_counts else {}
    manifest = json.loads((out/'sample_manifest.json').read_text())
    records = [json.loads((out/'audit'/(Path(p).stem+'.json')).read_text()) for p in manifest['images']]
    errors, crops = [], []
    references={r['name']:r for r in json.loads((Path(__file__).resolve().parents[1]/'assets/moguli/references.json').read_text())}
    from video_obb_pipeline.haoliyou_side import mask_coverage
    for r in records:
        p = Path(r['image'])
        issues, poses, points = validate_file(out/'dataset'/p.with_suffix('.json'))
        errors.extend(issues)
        annotation = json.loads((out/'dataset'/p.with_suffix('.json')).read_text())
        lines = (out/'yolo_pose/labels'/p.with_suffix('.txt')).read_text().splitlines()
        if len(lines) != poses or poses != len(r['objects']) or points != 4*poses:
            errors.append(f'{p.name}: inconsistent export counts')
        if r['review_reasons']:
            errors.append(f'{p.name}: {r["review_reasons"]}')
        if p.name in expected and poses != expected[p.name]:
            errors.append(f'{p.name}: {poses} sides != visual count {expected[p.name]}')
        evidence=json.loads((out/'cache/instances'/p.with_suffix('.json')).read_text())
        with np.load(out/'cache/instances'/p.with_suffix('.npz')) as archive:
            sam_masks=[archive[f'm{i}'].astype(bool) for i in range(len(evidence['masks']))]
        image = cv2.imread(str(out/'dataset'/p.name))
        for obj, line in zip(r['objects'], lines):
            q = np.float32(obj['quad'])
            if references[obj['reference']]['source']==p.name:
                errors.append(f'{p.name}: same-source reference used')
            if not any(not row.get('exclude') and mask_coverage(q,m)>=.90 for m,row in zip(sam_masks,evidence['masks'])):
                errors.append(f'{p.name}: cached SAM evidence does not support face')
            if not valid_quad(q, image.shape):
                errors.append(f'{p.name}/{obj["group_id"]}: invalid quadrilateral')
            pts = [s for s in annotation['shapes'] if s['shape_type'] == 'point' and s['group_id'] == obj['group_id']]
            actual = np.float32([s['points'][0] for s in pts])
            if not np.allclose(actual, q[[0, 3, 1, 2]], atol=1e-5):
                errors.append(f'{p.name}: JSON corner order/coordinates changed')
            if any(s['label'].split()[0] != 'moguli' for s in pts):
                errors.append(f'{p.name}: unexpected SKU')
            values = np.float32(line.split())
            dims = np.float32([r['width'], r['height']])
            if len(values) != 17 or not np.allclose(values[5:].reshape(4, 3)[:, :2]*dims, actual, atol=1e-3):
                errors.append(f'{p.name}: YOLO coordinates disagree')
            if not obj['locate_verified'] or obj['sam_side_coverage'] < .90:
                errors.append(f'{p.name}: missing detector/SAM evidence')
            # Thin borders and unshaded interiors make true corners visible.
            im = image.copy()
            cv2.polylines(im, [np.int32(np.rint(q))], True, (20, 240, 240), 1, cv2.LINE_AA)
            for i, pt in enumerate(q):
                xy = tuple(np.rint(pt).astype(int))
                cv2.circle(im, xy, 3, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(im, ['TL', 'TR', 'BR', 'BL'][i], (xy[0]+5, xy[1]-5),
                            cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 255), 1, cv2.LINE_AA)
            lo = np.maximum(0, np.floor(q.min(axis=0)).astype(int)-30)
            hi = np.minimum([r['width'], r['height']], np.ceil(q.max(axis=0)).astype(int)+30)
            crop = Image.fromarray(cv2.cvtColor(im[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_BGR2RGB))
            factor=min(3.,355/crop.width,555/crop.height)
            crop=crop.resize((round(crop.width*factor),round(crop.height*factor)))
            crops.append((crop, f'{len(crops)+1:02d} {p.stem} #{obj["group_id"]}',
                f'texture={obj["texture_score"]:.2f} inliers={obj["inliers"]} SAM={obj["sam_side_coverage"]:.3f}'))
    if set(expected) != {r['image'] for r in records} and expected:
        errors.append('Expected image set differs from manifest')
    review = out/'review'
    review.mkdir(exist_ok=True)
    for start in range(0, len(records), 10):
        canvas = Image.new('RGB', (1280, 1950), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for i, r in enumerate(records[start:start+10]):
            im = Image.open(out/'preview'/Path(r['image']).with_suffix('.jpg'))
            im.thumbnail((634, 357))
            x, y = (i % 2)*640, (i//2)*390
            canvas.paste(im, (x, y+26))
            draw.text((x+4, y+5), f'{start+i+1:02d} {r["image"]} sides={len(r["objects"])}', fill='black')
        canvas.save(review/f'contact_{start//10+1:02d}.jpg', quality=95)
    for start in range(0, len(crops), 12):
        canvas = Image.new('RGB', (1440, 1800), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for i, (im, title, detail) in enumerate(crops[start:start+12]):
            x, y = (i % 4)*360, (i//4)*600
            draw.text((x+3, y+4), title, fill='black')
            draw.text((x+3, y+20), detail, fill='black')
            canvas.paste(im, (x+(360-im.width)//2, y+40))
        canvas.save(review/f'corners_{start//12+1:02d}.jpg', quality=97)
    summary = dict(images=len(records), instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records), errors=errors,
        expected_counts_checked=len(expected), automatic_checks_are_not_corner_ground_truth=True)
    (out/'validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
