"""Validate export geometry, optionally against a fixed20 visual inventory."""
from pathlib import Path
from collections import Counter
import json, hashlib, sys
import cv2
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tools.validate_pose_dataset import validate_file
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('output',type=Path)
parser.add_argument('--review-base',type=Path)
parser.add_argument('--render',action='store_true')
args=parser.parse_args()
out=args.output.resolve();base=args.review_base
expected={r['image']:r['counts'] for r in json.loads((base/'manual_inventory.json').read_text())['images']} if base else {}
manifest=json.loads((out/'sample_manifest.json').read_text())
fixed=json.loads((base/'sample_manifest.json').read_text()) if base else manifest
errors=[];counts=Counter();checked=0;max_distance=0.;rows=[]
if set(manifest['images'])!=set(fixed['images']):errors.append('Sample changed')
if base and len(manifest['images'])!=20:errors.append('Must select exactly 20 source images')
if len(list((out/'dataset').glob('*.json')))!=len(manifest['images']):errors.append('Annotation/manifest count mismatch')
for source in manifest['images']:
 p=Path(source);ann=out/'dataset'/(p.stem+'.json')
 issues,pose_instances,point_count=validate_file(ann);errors.extend(issues)
 audit=json.loads((out/'audit'/(p.stem+'.json')).read_text())
 actual=Counter(o['label'] for o in audit['objects'])
 if pose_instances!=len(audit['objects']) or point_count!=4*len(audit['objects']):errors.append(f'{p.name}: JSON/audit pose count mismatch')
 if p.name in expected and any(actual[label]!=n for label,n in expected[p.name].items()):errors.append(f'{p.name}: wrong inventory: {actual}')
 if set(actual)-{'lays_classic','ya_tudou_red_bag','oreo_box'}:errors.append(f'{p.name}: unexpected class')
 if hashlib.sha256(p.read_bytes()).digest()!=hashlib.sha256((out/'dataset'/p.name).read_bytes()).digest():errors.append(f'{p.name}: copied image changed')
 ids=cv2.imread(str(out/'masks'/(p.stem+'.png')),cv2.IMREAD_UNCHANGED);h,w=ids.shape
 for obj in audit['objects']:
  counts[obj['label']]+=1
  pts=np.asarray(list(obj['keypoints'].values()),dtype=np.float32)
  if pts.shape!=(4,2) or not np.isfinite(pts).all():errors.append(f'{p.name}: nonfinite/invalid points');continue
  if len(set(map(tuple,pts)))!=4:errors.append(f'{p.name}: repeated points')
  if (pts<0).any() or (pts[:,0]>=w).any() or (pts[:,1]>=h).any():errors.append(f'{p.name}: out of bounds');continue
  quad=pts[[0,2,3,1]]
  if not cv2.isContourConvex(quad.reshape(-1,1,2)) or cv2.contourArea(quad)<5:errors.append(f'{p.name}: degenerate quad')
  if pts[[0,1],0].mean()>=pts[[2,3],0].mean() or pts[[0,2],1].mean()>=pts[[1,3],1].mean():errors.append(f'{p.name}: left/right or top/bottom order')
  mask=(ids==obj['group_id']).astype(np.uint8)
  cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
  boundary=np.zeros_like(mask);cv2.drawContours(boundary,cs,-1,1,1)
  distance=cv2.distanceTransform(1-boundary,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  for x,y in np.rint(pts).astype(int):
   d=float(distance[y,x]);max_distance=max(max_distance,d);checked+=1
   if d>2:errors.append(f'{p.name}: point {(x,y)} is {d:.2f}px from mask contour')
 rows.append(dict(image=p.name,counts=dict(actual),passed=not any(p.name in e for e in errors)))
report=dict(images=len(rows),class_counts=dict(counts),instances=sum(counts.values()),pose_points_checked=checked,
            maximum_contour_distance_pixels=max_distance,errors=errors,per_image=rows,
            checks=['fixed 20-image sample','manual visible-instance inventory','only configured SKUs','unchanged image copies','JSON/group/keypoint labels','four distinct finite in-bounds points','convex quad','image left/right and top/bottom order','SAM external contour within 2px'])
report['manual_inventory_checked']=bool(base)
report['checks']=[x for x in report['checks'] if base or x not in ['fixed 20-image sample','manual visible-instance inventory']]
(out/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
# Render only the fixed review sample on request.
if args.render:
 paths=sorted((out/'preview').glob('*.png'));thumbs=[]
 for i in range((len(paths)+1)//2):
  cv2.imwrite(str(out/f'review_pair_{i+1}.jpg'),np.concatenate([cv2.imread(str(p)) for p in paths[2*i:2*i+2]],axis=0))
 for i,p in enumerate(paths,1):
  canvas=np.full((390,640,3),255,np.uint8);canvas[30:]=cv2.resize(cv2.imread(str(p)),(640,360))
  cv2.putText(canvas,f'{i:02}  {p.name}',(10,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1,cv2.LINE_AA);thumbs.append(canvas)
 for k in range(0,len(thumbs),10):
  pairs=[]
  for i in range(k,min(k+10,len(thumbs)),2):
   row=thumbs[i:i+2]
   if len(row)==1:row.append(np.full_like(row[0],255))
   pairs.append(np.concatenate(row,axis=1))
  cv2.imwrite(str(out/f'contact_{k//10+1}.jpg'),np.concatenate(pairs,axis=0))
print(json.dumps({k:v for k,v in report.items() if k!='per_image'},ensure_ascii=False,indent=2))
raise SystemExit(bool(errors))
