#!/usr/bin/env python3
"""Validate side-plane exports and build indexed visual contact sheets."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.validate_pose_dataset import validate_file
from video_obb_pipeline.oreo_side import valid_quad, polygon_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--expected-counts', type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    expected = json.loads(args.expected_counts.read_text()) if args.expected_counts else {}
    records = [json.loads(p.read_text()) for p in sorted((out/'audit').glob('*.json'))]
    errors, low_confidence = [], []
    for record in records:
        name = record['image']
        path = out/'dataset'/(Path(name).stem+'.json')
        issues, poses, points = validate_file(path)
        errors.extend(issues)
        annotation = json.loads(path.read_text())
        mask = cv2.imread(str(out/'masks'/(Path(name).stem+'.png')), cv2.IMREAD_UNCHANGED)
        yolo = (out/'yolo_pose/labels'/(Path(name).stem+'.txt')).read_text().splitlines()
        if len(yolo) != poses or poses != len(record['objects']) or points != 4*poses:
            errors.append(f'{name}: export instance counts disagree')
        if record['review_reasons']:
            errors.append(f'{name}: {record["review_reasons"]}')
        if name in expected and poses != expected[name]:
            errors.append(f'{name}: {poses} instances != visual count {expected[name]}')
        for obj in record['objects']:
            q = np.float32(obj['quad'])
            if not valid_quad(q, (record['height'], record['width'])):
                errors.append(f'{name}: invalid perspective quad')
            group = [s for s in annotation['shapes'] if s['group_id'] == obj['group_id']]
            actual = np.asarray([s['points'][0] for s in group if s['shape_type'] == 'point'])
            if not np.allclose(actual, q[[0, 3, 1, 2]], atol=1e-5):
                errors.append(f'{name}: JSON corner coordinates/order changed')
            if any(s['label'].split()[0] != 'oreo_box' for s in group):
                errors.append(f'{name}: unexpected SKU label')
            near = cv2.dilate((mask == obj['group_id']).astype(np.uint8), np.ones((3, 3), np.uint8))
            xy = np.rint(q).astype(int)
            if not near[xy[:, 1], xy[:, 0]].all():
                errors.append(f'{name}: corner not on the exported side mask')
            if not obj['locate_verified'] or obj['sam_side_coverage'] < .82:
                errors.append(f'{name}: missing detector/SAM evidence')
            if obj['texture_score'] < .8 or obj['inliers'] < 20 or obj['reprojection_error'] > 1.5:
                low_confidence.append(dict(image=name, group_id=obj['group_id'],
                    texture_score=obj['texture_score'], inliers=obj['inliers'],
                    reprojection_error=obj['reprojection_error']))
    if set(expected)-{r['image'] for r in records}:
        errors.append('Expected images are missing')
    review = out/'review'
    review.mkdir(exist_ok=True)
    for start in range(0, len(records), 10):
        canvas = Image.new('RGB', (1280, 1950), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for i, record in enumerate(records[start:start+10]):
            p = out/'preview'/(Path(record['image']).stem+'.jpg')
            im = Image.open(p)
            im.thumbnail((634, 357))
            x, y = (i % 2)*640, (i//2)*390
            canvas.paste(im, (x, y+26))
            draw.text((x+4, y+5), f'{start+i+1:03d} {record["image"]}  sides={len(record["objects"])}', fill='black')
        canvas.save(review/f'contact_{start//10+1:02d}.jpg', quality=93)
    summary = dict(images=len(records), instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records), errors=errors,
        expected_counts_checked=len(expected), low_confidence_instances=low_confidence)
    (out/'validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
