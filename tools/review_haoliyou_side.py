#!/usr/bin/env python3
"""Check haoliyou pose exports and generate full-image and enlarged corner review sheets."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.validate_pose_dataset import validate_file
from video_obb_pipeline.haoliyou_side import valid_quad,mask_coverage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir',type=Path)
    parser.add_argument('--expected-counts',type=Path)
    args=parser.parse_args();out=args.output_dir.resolve()
    manifest=json.loads((out/'sample_manifest.json').read_text())
    records=[json.loads((out/'audit'/(Path(p).stem+'.json')).read_text()) for p in manifest['images']]
    expected=json.loads(args.expected_counts.read_text()) if args.expected_counts else {}
    errors=[];review=[];cells=[]
    dest=out/'review';dest.mkdir(exist_ok=True)
    for index,r in enumerate(records,1):
        name=r['image'];stem=Path(name).stem
        issues,poses,points=validate_file(out/'dataset'/(stem+'.json'));errors.extend(issues)
        annotation=json.loads((out/'dataset'/(stem+'.json')).read_text())
        yolo=(out/'yolo_pose/labels'/(stem+'.txt')).read_text().splitlines()
        if poses!=len(r['objects']) or points!=poses*4 or len(yolo)!=poses:
            errors.append(f'{name}: JSON/audit/YOLO counts differ')
        if name in expected and poses!=expected[name]:
            errors.append(f'{name}: expected {expected[name]} visible faces; exported {poses}')
        if r['review_reasons']:review.append(dict(image=name,reasons=r['review_reasons']))
        frame=cv2.imread(str(out/'dataset'/name));used=set()
        sam_ids=cv2.imread(str(out/'sam_masks'/(stem+'.png')),-1)
        for obj,line in zip(r['objects'],yolo):
            q=np.float32(obj['quad'])
            if not valid_quad(q,frame.shape):errors.append(f'{name}: invalid panel quad')
            if not obj['locate_verified'] or obj['sam_side_coverage']<.84 or obj['sam_score']<.65:
                errors.append(f'{name}: missing model evidence')
            if mask_coverage(q,sam_ids==obj['group_id'])<.84:
                errors.append(f'{name}: saved SAM evidence does not cover the selected face')
            if obj['instance_index'] in used:errors.append(f'{name}: duplicated physical instance')
            used.add(obj['instance_index'])
            if obj['reference_source']==name:errors.append(f'{name}: calibration source leaked into inference')
            shapes=[s for s in annotation['shapes'] if s['group_id']==obj['group_id']]
            actual=[s['points'][0] for s in shapes if s['shape_type']=='point']
            if not np.allclose(actual,q[[0,3,1,2]],atol=1e-5):errors.append(f'{name}: JSON point order mismatch')
            values=np.asarray(list(map(float,line.split())))
            if len(values)!=17 or not np.allclose(values[5:].reshape(4,3)[:,:2],q[[0,3,1,2]]/[r['width'],r['height']],atol=1e-6):
                errors.append(f'{name}: YOLO point order mismatch')
            box=obj['box'];lo=np.maximum([box['x1']-12,box['y1']-12],[0,0])
            hi=np.minimum([box['x2']+12,box['y2']+12],[r['width'],r['height']])
            crop=Image.fromarray(cv2.cvtColor(frame[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2RGB))
            scale=min(376/crop.width,270/crop.height)
            crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
            cell=Image.new('RGB',(400,325),'#eee');d=ImageDraw.Draw(cell)
            d.text((4,3),f'{index:02d}/{obj["group_id"]} {stem}',fill='black')
            d.text((4,18),f'{obj["method"]}  texture={obj["texture_score"]:.2f}',fill='black')
            offset=np.array([(400-crop.width)//2,48]);cell.paste(crop,tuple(offset))
            coords=(q-lo)*scale+offset
            d.line([tuple(pt) for pt in coords]+[tuple(coords[0])],fill='#ffda00',width=2)
            for label,pt in zip(('TL','TR','BR','BL'),coords):
                x,y=pt;d.line((x-4,y,x+4,y),fill='#00ffff',width=1);d.line((x,y-4,x,y+4),fill='#00ffff',width=1)
                d.text((x+4,y-12),label,fill='#00ffff',stroke_width=1,stroke_fill='black')
            cells.append(cell)
    for start in range(0,len(cells),16):
        canvas=Image.new('RGB',(1600,1300),'#eee')
        for k,cell in enumerate(cells[start:start+16]):canvas.paste(cell,(k%4*400,k//4*325))
        canvas.save(dest/f'corners_{start//16+1:02d}.jpg',quality=98)
    for start in range(0,len(records),10):
        canvas=Image.new('RGB',(1600,2400),'#eee');draw=ImageDraw.Draw(canvas)
        for k,r in enumerate(records[start:start+10]):
            im=Image.open(out/'preview'/(Path(r['image']).stem+'.jpg'));im.thumbnail((800,440))
            x=k%2*800;y=k//2*480;canvas.paste(im,(x,y+28))
            draw.text((x+4,y+3),f'{start+k+1:02d} {r["image"]} faces={len(r["objects"])}',fill='black')
        canvas.save(dest/f'contact_{start//10+1:02d}.jpg',quality=96)
    result=dict(images=len(records),instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records),structural_errors=errors,
        needs_review=review,visual_counts_checked=len(expected),
        note='Geometry and evidence checks are complemented by inspecting the enlarged corner sheets.')
    (out/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(bool(errors or review))


if __name__=='__main__':main()
