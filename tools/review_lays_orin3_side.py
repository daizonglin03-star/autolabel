#!/usr/bin/env python3
"""Validate side-pose exports, model evidence, and optional visual counts."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.validate_pose_dataset import validate_file
from video_obb_pipeline.lays_green_side import valid_side_quad


def make_corner_sheets(out,records,review_dir):
    cells=[]
    for index,record in enumerate(records,1):
        frame=cv2.imread(str(out/'dataset'/record['image']))
        for obj in record['objects']:
            draw=frame.copy();q=np.rint(obj['quad']).astype(np.int32)
            cv2.polylines(draw,[q],True,(0,235,255),2,cv2.LINE_AA)
            for label,pt in zip(('TL','TR','BR','BL'),q):
                cv2.circle(draw,tuple(pt),3,(255,255,255),-1,cv2.LINE_AA)
                cv2.putText(draw,label,tuple(pt+[4,-4]),0,.36,(0,235,255),1,cv2.LINE_AA)
            box=obj['box'];lo=np.maximum([box['x1']-12,box['y1']-12],[0,0])
            hi=np.minimum([box['x2']+12,box['y2']+12],[frame.shape[1],frame.shape[0]])
            crop=Image.fromarray(cv2.cvtColor(draw[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2RGB))
            crop.thumbnail((316,482))
            cell=Image.new('RGB',(320,520),'#eeeeee');d=ImageDraw.Draw(cell)
            d.text((3,3),f'{index:02d} / bag {obj["group_id"]}: {Path(record["image"]).stem}',fill='black')
            cell.paste(crop,((320-crop.width)//2,27))
            cells.append(cell)
    for start in range(0,len(cells),16):
        sheet=Image.new('RGB',(1280,2080),'#eeeeee')
        for k,cell in enumerate(cells[start:start+16]):
            sheet.paste(cell,(k%4*320,k//4*520))
        sheet.save(review_dir/f'corners_{start//16+1:02}.jpg',quality=96)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir',type=Path)
    parser.add_argument('--expected-counts',type=Path)
    args=parser.parse_args()
    out=args.output_dir.resolve()
    manifest=json.loads((out/'sample_manifest.json').read_text())
    records=[json.loads((out/'audit'/(Path(p).stem+'.json')).read_text()) for p in manifest['images']]
    expected=json.loads(args.expected_counts.read_text()) if args.expected_counts else {}
    errors,review=[],[]
    for record in records:
        name=record['image'];stem=Path(name).stem
        issues,poses,points=validate_file(out/'dataset'/(stem+'.json'))
        errors.extend(issues)
        annotation=json.loads((out/'dataset'/(stem+'.json')).read_text())
        yolo=(out/'yolo_pose/labels'/(stem+'.txt')).read_text().splitlines()
        if poses!=len(record['objects']) or points!=poses*4 or len(yolo)!=poses:
            errors.append(f'{name}: JSON/audit/YOLO counts differ')
        if name in expected and poses!=expected[name]:
            review.append(dict(image=name,reason='visual_count_mismatch',actual=poses,expected=expected[name]))
        if record['review_reasons']:
            review.append(dict(image=name,reasons=record['review_reasons']))
        sam_ids=cv2.imread(str(out/'sam_masks'/(stem+'.png')),-1)
        used=set()
        for obj,line in zip(record['objects'],yolo):
            q=np.float32(obj['quad'])
            if obj.get('visible_extent',{}).get('status')=='finite_texture_side_folds':
                seed=np.float32(obj['panel_seed_quad'])
                if any(cv2.pointPolygonTest(seed,tuple(map(float,pt)),True)<-1.
                       for pt in q):
                    errors.append(f'{name}: v2 side expanded outside finite fold endpoints')
                if obj['visible_extent'].get('top_or_bottom_extrapolated') is not False:
                    errors.append(f'{name}: v2 extrapolated into a sealed end')
            if not valid_side_quad(q,(record['height'],record['width'])):
                errors.append(f'{name}: invalid side quadrilateral')
            if not obj['locate_verified'] or obj['sam_score']<.45 or obj['sam_side_coverage']<.84:
                errors.append(f'{name}: missing LocateAnything/SAM evidence')
            if obj['instance_index'] in used:
                errors.append(f'{name}: multiple annotations for one physical instance')
            used.add(obj['instance_index'])
            evidence=sam_ids==obj['group_id']
            distance=cv2.distanceTransform((~evidence).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            pixels=np.rint(q).astype(int)
            if distance[pixels[:,1],pixels[:,0]].max()>5:
                errors.append(f'{name}: side corner lies outside SAM instance by more than five pixels')
            if manifest.get('seed') is not None and obj['reference_source']==name:
                errors.append(f'{name}: self-reference leaked into review')
            shapes=[s for s in annotation['shapes'] if s['group_id']==obj['group_id']]
            actual=[s['points'][0] for s in shapes if s['shape_type']=='point']
            if not np.allclose(actual,q[[0,3,1,2]],atol=1e-5):
                errors.append(f'{name}: JSON corner order differs')
            values=np.asarray(list(map(float,line.split())))
            dims=[record['width'],record['height']]
            if len(values)!=17 or not np.allclose(values[5:].reshape(4,3)[:,:2],q[[0,3,1,2]]/dims,atol=1e-6):
                errors.append(f'{name}: YOLO corner order differs')
    review_dir=out/'review';review_dir.mkdir(exist_ok=True)
    for start in range(0,len(records),10):
        canvas=Image.new('RGB',(1600,2450),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(records[start:start+10]):
            path=out/'preview'/(Path(r['image']).stem+'.jpg')
            if not path.exists():continue
            im=Image.open(path);im.thumbnail((796,448));x=i%2*800;y=i//2*490
            canvas.paste(im,(x,y+28))
            draw.text((x+4,y+4),f'{start+i+1:02d} {r["image"]} sides={len(r["objects"])} review={bool(r["review_reasons"])}',fill='black')
        canvas.save(review_dir/f'contact_{start//10+1:02}.jpg',quality=95)
    make_corner_sheets(out,records,review_dir)
    result=dict(images=len(records),instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records),structural_errors=errors,
        needs_visual_review=review,visual_counts_checked=len(expected),
        corner_accuracy_certified=False,
        note='Counts/order/model evidence only. Empty automatic findings do not certify visible face boundaries or corner accuracy.')
    (out/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    count_mismatch=any(r.get('reason')=='visual_count_mismatch' for r in review)
    raise SystemExit(bool(errors or count_mismatch))


if __name__=='__main__':
    main()
