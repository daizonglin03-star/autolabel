#!/usr/bin/env python3
"""Finalize task delivery after all images pass mixed pose/OBB validation."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,shutil
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
PLAN=json.loads((ROOT/'configs/sku/lays7/plan.json').read_text());OUT=Path(PLAN['output'])
s=json.loads((OUT/'summary.json').read_text());v=json.loads((OUT/'validation.json').read_text());t=json.loads((OUT/'timing_all.json').read_text());manifest=json.loads((OUT/'source_manifest.json').read_text());fixed=json.loads((OUT/'fixed20_validation.json').read_text())
errors=list(v['errors']);expected=len(manifest['files']);stats=defaultdict(lambda:dict(images=0,pose_instances=0,obb_instances=0,pose_points=0,class_counts=Counter()))
if s['images']!=expected or v['images']!=expected:errors.append('image inventory does not match source manifest')
if fixed['images']!=20 or fixed['fixed20_manual_inventory_checked']!=20 or fixed['errors']:errors.append('fixed20 validation failed')
for row in manifest['files']:
 source=Path(row['source']);copy=OUT/source.parent.name/'dataset'/source.name
 if hashlib.sha256(source.read_bytes()).hexdigest()!=row['sha256']:errors.append(f'Original source changed: {source}')
 if hashlib.sha256(copy.read_bytes()).hexdigest()!=row['sha256']:errors.append(f'Image copy mismatch: {copy}')
 ann=json.loads(copy.with_suffix('.json').read_text());height,width=ann['imageHeight'],ann['imageWidth']
 for shape in ann['shapes']:
  if shape['shape_type']!='rotation':continue
  points=np.asarray(shape['points'],dtype=np.float32)
  if points.shape!=(4,2) or not np.isfinite(points).all():errors.append(f'{copy.name}: invalid OBB points');continue
  if not cv2.isContourConvex(points.reshape(-1,1,2)) or cv2.contourArea(points)<4:errors.append(f'{copy.name}: invalid OBB quadrilateral')
  if (points<0).any() or (points[:,0]>=width).any() or (points[:,1]>=height).any():errors.append(f'{copy.name}: OBB outside frame')
for r in s['per_image']:
 st=stats[r['folder']];st['images']+=1;st['class_counts'].update(r['counts']);st['pose_points']+=r['pose_points']
 for label,n in r['counts'].items():st['pose_instances' if PLAN['classes'][label]['annotation']=='pose' else 'obb_instances']+=n
for folder,st in stats.items():
 for sub,ext in [('dataset','json'),('preview','png'),('masks','png'),('instances','npz'),('audit','json')]:
  actual=len(list((OUT/folder/sub).glob(f'*.{ext}')))
  if actual!=st['images']:errors.append(f'{folder}/{sub}: {actual} != {st["images"]}')
 st['class_counts']=dict(st['class_counts'])
report=dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),source=PLAN['source'],output=str(OUT),images=expected,folders=len(stats),instances=s['objects'],pose_instances=s['pose_points']//4,obb_instances=s['objects']-s['pose_points']//4,pose_points=s['pose_points'],class_counts=s['class_counts'],timing=t,original_sources_unchanged=not any(e.startswith('Original source changed') for e in errors),fixed20=dict(images=20,instances=fixed['instances'],pose_points=fixed['pose_points'],passed=not fixed['errors']),validation_errors=errors,per_folder=dict(stats),policy=s['policy'],visual_review_scope='exactly the same stratified random 20 source images',annotation_format='X-AnyLabeling mixed rotation + grouped four-corner point JSON')
(OUT/'full_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));(ROOT/'data/lays7_full_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
if errors:raise SystemExit(json.dumps(errors,ensure_ascii=False))
rows='''\n\n## 本次全量结果\n\n'''
rows+=f'已完成{expected}张、{len(stats)}个子目录，共{s["objects"]}个实例（pose {report["pose_instances"]}个、OBB {report["obb_instances"]}个），{s["pose_points"]}个关键点。全量导出/几何/原图副本检查错误0；固定20张的可见实例清单仍全部匹配，原始文件哈希全部保持一致。\n\n'
rows+=f'全量本次耗时{t["seconds"]:.2f}秒（{t["seconds"]/60:.2f}分钟），复用已通过检查的20张缓存。阶段耗时：Locate {t["stages"]["locate"]}秒、SAM {t["stages"]["segment"]}秒、类别复核 {t["stages"]["verify"]}秒、导出 {t["stages"]["export"]}秒。\n\n'
rows+='| 子目录 | 图片 | Pose实例 | OBB实例 | 关键点 |\n|---|---:|---:|---:|---:|\n'
for f,st in sorted(stats.items()):rows+=f'| {f} | {st["images"]} | {st["pose_instances"]} | {st["obb_instances"]} | {st["pose_points"]} |\n'
rows+='\n| SKU | 实例 |\n|---|---:|\n'
for label,n in s['class_counts'].items():rows+=f'| {PLAN["classes"][label]["name"]} | {n} |\n'
rows+='\n完整汇总见输出根目录 `full_report.json`，全量校验见 `validation.json`。视觉对照范围保持为固定20张；全量统计不表示已对其余图片逐张建立人工真值。\n'
readme=ROOT/'README_lays7_frontrow.md';body=readme.read_text().split('\n\n## 本次全量结果')[0];readme.write_text(body+rows);shutil.copy2(readme,OUT/'README.md')
for p in (ROOT/'configs/sku/lays7').glob('*.yaml'):
 dst=OUT/'configs';dst.mkdir(exist_ok=True);shutil.copy2(p,dst/p.name)
print(json.dumps({k:report[k] for k in ['images','folders','instances','pose_instances','obb_instances','pose_points','original_sources_unchanged','validation_errors']},ensure_ascii=False,indent=2))
