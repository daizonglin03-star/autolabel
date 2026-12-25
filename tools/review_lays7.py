#!/usr/bin/env python3
"""Validate mixed export and render only the fixed 20 review images."""
import sys,json,hashlib,argparse
from pathlib import Path
from collections import Counter
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.validate_pose_dataset import validate_file
p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--render',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1];plan=json.loads((root/'configs/sku/lays7/plan.json').read_text());samples=json.loads(Path(plan['test_manifest']).read_text());sample_sources={r['source']:i+1 for i,r in enumerate(samples)}
counts=Counter();errors=[];npnt=0;maxdist=0.;images=0;qa=[]
expected={r['source']:r['counts'] for r in json.loads((root/'data/lays7_review20/manual_inventory.json').read_text())['images']}
inventory_checked=0
for audit in sorted(a.output.glob('*/audit/*.json')):
 r=json.loads(audit.read_text());source=Path(r['source']);folder=audit.parents[1];ann=folder/'dataset'/f'{source.stem}.json'
 er,pi,pc=validate_file(ann);errors+=er;npnt+=pc;images+=1
 actual=dict(Counter(o['label'] for o in r['objects']))
 if str(source) in expected:
  inventory_checked+=1
  if actual!=expected[str(source)]:errors.append(f'{source.name}: visible inventory {actual} != {expected[str(source)]}')
 if hashlib.sha256(source.read_bytes()).digest()!=hashlib.sha256((folder/'dataset'/source.name).read_bytes()).digest():errors.append(f'{source.name}: source copy changed')
 masks=np.load(folder/'instances'/f'{source.stem}.npz')['masks'];shapes=json.loads(ann.read_text())['shapes'];h,w=masks.shape[-2:]
 if len(masks)!=len(r['objects']):errors.append(f'{source.name}: instance count mismatch')
 for o,mask in zip(r['objects'],masks):
  label=o['label'];counts[label]+=1;points=[s for s in shapes if s['shape_type']=='point' and s['group_id']==o['group_id']]
  want=4 if plan['classes'][label]['annotation']=='pose' else 0
  if len(points)!=want:errors.append(f'{source.name}: wrong SKU pose mode {label}')
  b=o['box']
  if b['x1']<=1 or b['y1']<=1 or b['x2']>=w-1 or b['y2']>=h-1:errors.append(f'{source.name}: clipped SKU exported')
  if not points:continue
  pts=np.array([s['points'][0] for s in points],dtype=np.float32);q=pts[[0,2,3,1]]
  if not np.isfinite(pts).all() or len(set(map(tuple,pts)))!=4 or not cv2.isContourConvex(q.reshape(-1,1,2)) or cv2.contourArea(q)<5:errors.append(f'{source.name}: invalid four-corner pose')
  if pts[[0,1],0].mean()>=pts[[2,3],0].mean() or pts[[0,2],1].mean()>=pts[[1,3],1].mean():errors.append(f'{source.name}: wrong point order')
  if (pts<0).any() or (pts[:,0]>=w).any() or (pts[:,1]>=h).any():errors.append(f'{source.name}: out of bounds');continue
  cs,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);boundary=np.zeros_like(mask,dtype='uint8');cv2.drawContours(boundary,cs,-1,1,1);dist=cv2.distanceTransform(1-boundary,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  for x,y in np.rint(pts).astype(int):
   d=float(dist[y,x]);maxdist=max(maxdist,d)
   if d>2:errors.append(f'{source.name}: point {d:.1f}px away from SAM contour')
 qa.append(dict(source=str(source),objects=len(r['objects']),counts=dict(Counter(o['label'] for o in r['objects']))))
 if a.render and str(source) in sample_sources:
  n=sample_sources[str(source)];canvas=np.full((510,1280,3),30,np.uint8);canvas[30:,:640]=cv2.imread(str(source));canvas[30:,640:]=cv2.imread(str(folder/'preview'/source.name));cv2.putText(canvas,f'{n:02d} {source.name}',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);cv2.putText(canvas,'Annotation: '+str(len(r['objects']))+' instances',(660,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);cv2.imwrite(str(a.output/f'review_{n:02d}.jpg'),canvas)
report=dict(images=images,instances=sum(counts.values()),class_counts=dict(counts),pose_points=npnt,maximum_point_to_sam_contour_distance=maxdist,fixed20_manual_inventory_checked=inventory_checked,errors=errors,checks=['unchanged source copies','all JSON shape groups','8 SKU whitelist','per-class pose/obb mode','4 distinct finite in-frame contour points','convex quadrilateral','image corner order','no frame-clipped instances','fixed20 manually reviewed visible inventory'],per_image=qa)
(a.output/'validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps({k:v for k,v in report.items() if k!='per_image'},indent=2,ensure_ascii=False));raise SystemExit(bool(errors))
