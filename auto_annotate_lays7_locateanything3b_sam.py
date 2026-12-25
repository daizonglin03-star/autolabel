#!/usr/bin/env python3
"""Front-row complete SKU annotation, using the project's LocateAnything/SAM3 adapters.

One model is resident at a time. Signed image/config caches make fixed20 tuning
and full export resumable. SKU identity is always verified by LocateAnything;
SAM3 supplies instance silhouettes, never rectangular fallback masks.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]=os.environ.get('PIPELINE_THREADS','32')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse, gc, hashlib, json, shutil, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from PIL import Image
import auto_annotate_3sku_locateanything3b_sam as shared
from auto_annotate_3sku_pose_add_locateanything3b_sam import atomic_json, package_keypoints, segment_proposal, merge_proposals
from video_obb_pipeline.annotation import POSE_KEYPOINT_NAMES,mask_to_rotation_box,make_xany_rotation_shape,make_xany_point_shape,write_xanylabeling_json
from video_obb_pipeline.config import DEFAULT_PROJECT_ROOT,DEFAULT_XANY_SERVER_ROOT,DEFAULT_LOCATE_CONFIG,DEFAULT_LOCATE_CHECKPOINT,DEFAULT_SAM_CHECKPOINT
from video_obb_pipeline.locate import load_locate_worker
from video_obb_pipeline.runtime import release_locate_worker,resolve_sam_checkpoint
from video_obb_pipeline.sam3 import load_sam_image_tools,_to_numpy
from video_obb_pipeline.sku_config import load_sku_config
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'configs/sku/lays7/plan.json').read_text())


def bbox(mask):
    y,x=np.where(mask)
    return dict(x1=int(x.min()),y1=int(y.min()),x2=int(x.max()+1),y2=int(y.max()+1))


def infer_kind(label,classes):
    return next(c['metadata']['package_type'] for c in classes if c['label']==label)


def mask_iou(a,b):
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


def mask_box_iou(mask,box):
    b=shared.rectangle_mask(*mask.shape,box)
    return mask_iou(mask,b)


def appearance_label(frame,mask,row,verified,classes):
    """Resolve model label ambiguity with the project's mask appearance logic.

    Colour may correct a verified bag/bottle family, but cannot manufacture an
    instance. Geometry is exclusively a SAM mask, with Locate category evidence.
    """
    labels=set(verified.get('candidate_labels') or ([verified['label']] if verified.get('label') else []))
    if not labels:return None,{}
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV);h,s,v=[hsv[:,:,i][mask] for i in range(3)]
    feat={
        'yellow':float(np.mean((h>=15)&(h<35)&(s>65)&(v>55))),
        'blue':float(np.mean((h>=85)&(h<135)&(s>55)&(v>40))),
        'green':float(np.mean((h>=35)&(h<85)&(s>55)&(v>40))),
        'red':float(np.mean(((h<12)|(h>170))&(s>65)&(v>40))),
        'orange':float(np.mean((h>=8)&(h<30)&(s>65)&(v>60))),
    }
    kind=row['kind'];label=verified.get('label')
    kinds={c['label']:c['metadata']['package_type'] for c in classes}
    if row['source']=='text_sam3':labels={l for l in labels if kinds[l]==kind}
    if not labels:return None,feat
    bag={'lays_classic','lays_blue','lays_green'};bottles={'coca_cola_classic','sprite_green','wuyishan_mineral_water'}
    if labels&bag and (kind=='bag' or kinds.get(label)=='bag'):
        color=max(('yellow','blue','green'),key=feat.get)
        if feat[color]<.10:return None,feat
        return dict(yellow='lays_classic',blue='lays_blue',green='lays_green')[color],feat
    if labels&bottles and (kind=='bottle' or kinds.get(label)=='bottle'):
        if feat['green']>.17:return 'sprite_green',feat
        if feat['red']>.035:return 'coca_cola_classic',feat
        if feat['blue']>.04 and feat['green']<.13:return 'wuyishan_mineral_water',feat
        return None,feat
    if 'oreo_box' in labels and kind=='box' and feat['blue']>.12:return 'oreo_box',feat
    if 'arctic_ocean_orange_soda' in labels and kind=='can' and feat['orange']>.16:return 'arctic_ocean_orange_soda',feat
    return None,feat


def dedup_masks(rows):
    # Discard a merged row only when several independent semantic instances
    # explain it. A high-score merged hypothesis must not suppress all bags.
    merged=set()
    for i,row in enumerate(rows):
        contained=[r for k,r in enumerate(rows) if k!=i and r['mask'].sum()<row['mask'].sum()*.65
            and np.count_nonzero(r['mask']&row['mask'])/max(1,r['mask'].sum())>.85]
        if len(contained)>=2:
            union=np.logical_or.reduce([r['mask'] for r in contained])
            if np.count_nonzero(union&row['mask'])/max(1,row['mask'].sum())>.65:merged.add(i)
    rows=[r for i,r in enumerate(rows) if i not in merged]
    kept=[]
    for row in sorted(rows,key=lambda r:(r['source']=='text_sam3',r['score']),reverse=True):
        mask=row['mask']; duplicate=False
        for old in kept:
            inter=np.count_nonzero(mask&old['mask'])
            if inter/max(1,min(mask.sum(),old['mask'].sum()))>.80:
                duplicate=True;break
        if not duplicate:kept.append(row)
    return kept


def sources(args):
    if args.mode=='review':
        paths=[Path(r['source']) for r in json.loads(Path(PLAN['test_manifest']).read_text())]
        if len(paths)!=20 or len(set(paths))!=20:raise ValueError('Fixed test set must contain exactly 20 distinct source images')
    else:
        paths=sorted(p for p in Path(args.input_root).glob('*/*') if p.suffix.lower() in shared.IMAGE_EXTS)
    folder_group={f:g for g,fs in PLAN['groups'].items() for f in fs}
    if args.group:paths=[p for p in paths if folder_group[p.parent.name]==args.group]
    if args.folder:paths=[p for p in paths if p.parent.name==args.folder]
    configs={g:yaml.safe_load((ROOT/f'configs/sku/lays7/{g}.yaml').read_text()) for g in PLAN['groups']}
    classes=load_sku_config(ROOT/'configs/sku/lays7/mixed.yaml')['classes']
    jobs=[]
    for p in paths:
        g=folder_group[p.parent.name]; out=Path(args.output_root)/p.parent.name
        for d in ('dataset','preview','masks','instances','audit','cache'):(out/d).mkdir(parents=True,exist_ok=True)
        sig=hashlib.sha256(json.dumps({'source':str(p),'stat':[p.stat().st_size,p.stat().st_mtime_ns],
            'classes':configs[g]['classes'],'image_pipeline':configs[g]['image_pipeline'],'model':DEFAULT_LOCATE_CHECKPOINT,'version':1},sort_keys=True).encode()).hexdigest()
        jobs.append(dict(path=p,out=out,raw=configs[g],group=g,signature=sig,stem=p.stem))
    return jobs,classes


def cache_read(job,stage):
    p=job['out']/'cache'/f'{job["stem"]}_{stage}.json'
    if p.exists():
        r=json.loads(p.read_text())
        if r.get('signature')==stage_signature(job,stage):return r
    return None


def cache_write(job,stage,**values):
    atomic_json(job['out']/'cache'/f'{job["stem"]}_{stage}.json',dict(signature=stage_signature(job,stage),**values))


def stage_signature(job,stage):
    if stage=='locate':return job['signature']
    return hashlib.sha256(json.dumps([job['signature'],job['raw']['pipeline'],stage,
        [8,job['raw']['visibility']] if stage=='verify' else 4],sort_keys=True).encode()).hexdigest()


def worker(args,tokens):
    cls=load_locate_worker(DEFAULT_XANY_SERVER_ROOT,DEFAULT_LOCATE_CONFIG)
    return cls(DEFAULT_LOCATE_CHECKPOINT,device='cuda',dtype='bfloat16',attn='sdpa',vision_attn='sdpa',scheduler='pipeline',group_size=0,max_new_tokens=tokens,temperature=0)


def locate(args,jobs,classes):
    todo=[j for j in jobs if not cache_read(j,'locate')]
    if not todo:return
    w=worker(args,1536); requests=[]; metas=[]; results={str(j['path']):[] for j in todo}
    for j in todo:
        f=cv2.imread(str(j['path']));h,wi=f.shape[:2]
        # The same closed vocabulary on full image and overlapping shelf crops.
        windows=[(0,0,wi,h)]
        if j['raw']['image_pipeline'].get('primary_tiles',False):windows.extend([(0,0,wi,300),(0,h-300,wi,h)])
        for crop in windows:
            x1,y1,x2,y2=crop;fr=f[y1:y2,x1:x2]
            requests.append((Image.fromarray(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB)),[c['prompt'] for c in classes]))
            metas.append((j,crop,fr))
    try:
        for start in range(0,len(requests),args.batch_size):
            part=requests[start:start+args.batch_size]
            outputs=w.detect_batch(part,verbose=False,generation_mode='hybrid')
            for (j,win,fr),r in zip(metas[start:start+args.batch_size],outputs):
                dets=shared.parse_multiclass_result(r,fr,classes)
                x,y,x2,y2=win
                for d in dets:
                    d.update(x1=d['x1']+x,x2=d['x2']+x,y1=d['y1']+y,y2=d['y2']+y,locate_source='full' if fr.shape[:2]==(480,640) else 'shelf_tile')
                results[str(j['path'])].extend(dets)
            print(f'[LOCATE] {min(start+len(part),len(requests))}/{len(requests)} requests',flush=True)
        for j in todo:cache_write(j,'locate',detections=merge_proposals(results[str(j['path'])]))
    finally:
        release_locate_worker(w);del w;gc.collect();torch.cuda.empty_cache()


def segment(args,jobs,classes):
    todo=[j for j in jobs if not cache_read(j,'sam')]
    if not todo:return
    build,Processor=load_sam_image_tools(DEFAULT_PROJECT_ROOT)
    model=build(checkpoint_path=resolve_sam_checkpoint(DEFAULT_SAM_CHECKPOINT),load_from_HF=False,device='cuda',enable_segmentation=True,enable_inst_interactivity=False,compile=False)
    proc=Processor(model,resolution=1008,device='cuda',confidence_threshold=.18)
    try:
      for ix,j in enumerate(todo,1):
        f=cv2.imread(str(j['path']));h,wi=f.shape[:2];rows=[]
        dets=cache_read(j,'locate')['detections'];cfg=j['raw']['pipeline']['locate_driven_sam']
        present={infer_kind(d['label'],classes) for d in dets}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            state=proc.set_image(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)))
            for kind,prompt in cfg['text_queries'].items():
                kind=kind.split('_')[0]
                proc.reset_all_prompts(state);output=proc.set_text_prompt(prompt,state=state)
                for mask,score in zip(_to_numpy(output['masks'])[:,0],_to_numpy(output['scores'])):
                    mask=mask.astype(bool)
                    if score>=cfg['min_accept_score'] and mask.sum()>=100:
                        rows.append(dict(mask=mask,score=float(score),kind=kind,source='text_sam3',box=bbox(mask)))
            # Recover a Locate proposal only if semantic SAM has no matching instance.
            for d in dets:
                if d['x1']<=1 or d['y1']<=1 or d['x2']>=wi-1 or d['y2']>=h-1:continue
                if d['y2']-d['y1']<h*.125 or d['x2']-d['x1']<12:continue
                kind=infer_kind(d['label'],classes)
                if any(mask_box_iou(r['mask'],d)>.30 or
                    np.count_nonzero(r['mask']&shared.rectangle_mask(h,wi,d))/max(1,r['mask'].sum())>.8 for r in rows):continue
                mask,score,_=segment_proposal(proc,f,d,cfg)
                if mask is not None and float(score or 0)>=cfg['min_accept_score']:
                    rows.append(dict(mask=mask,score=float(score),kind=kind,source='locate_box_sam3',box=bbox(mask)))
        rows=dedup_masks(rows);meta=[];masks=[]
        for row in rows:
            masks.append(row.pop('mask'));meta.append(row)
        np.savez_compressed(j['out']/'cache'/f'{j["stem"]}_sam.npz',masks=np.asarray(masks,dtype=bool) if masks else np.zeros((0,h,wi),bool))
        cache_write(j,'sam',candidates=meta)
        print(f'[SAM] {ix}/{len(todo)} {j["path"].name}: candidates={len(meta)}',flush=True)
    finally:
        del proc,model;gc.collect();torch.cuda.empty_cache()


def verify(args,jobs,classes):
    todo=[j for j in jobs if not cache_read(j,'verify')]
    if not todo:return
    # Mask-isolated SKU semantic recheck, as in the existing project.
    w=worker(args,256);requests=[];metas=[];answers={str(j['path']):[] for j in todo}
    for j in todo:
        f=cv2.imread(str(j['path']));rows=cache_read(j,'sam')['candidates']
        masks=np.load(j['out']/'cache'/f'{j["stem"]}_sam.npz')['masks']
        for i,(row,mask) in enumerate(zip(rows,masks)):
            if visibility(row,mask,rows,masks,j['raw']['visibility']):continue
            b=shared.expand_xyxy(row['box'],f.shape[1],f.shape[0],.12);x1,y1,x2,y2=[b[k] for k in ('x1','y1','x2','y2')]
            crop=f[y1:y2,x1:x2]
            # Separate packaging-family recognition from flavour colours.
            # Short, competing category phrases are more reliable on the small
            # product crops than eight long brand/flavour descriptions.
            prompts={'lays_classic':'potato chips bag','oreo_box':'Oreo cookie box',
                'arctic_ocean_orange_soda':'soda can','wuyishan_mineral_water':'plastic bottle'}
            choices=[dict(c,prompt=prompts[c['label']],aliases=c['aliases']+[c['prompt']]) for c in classes if c['label'] in prompts]
            requests.append((Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),[c['prompt'] for c in choices]))
            metas.append((j,i,choices,crop))
    recovery=[]
    try:
        for start in range(0,len(requests),args.batch_size):
            part=requests[start:start+args.batch_size];outputs=w.detect_batch(part,verbose=False,generation_mode='hybrid')
            for (j,i,choices,crop),output in zip(metas[start:start+args.batch_size],outputs):
                dets=shared.parse_multiclass_result(output,crop,choices)
                dets.sort(key=lambda d:(d['x2']-d['x1'])*(d['y2']-d['y1']),reverse=True)
                answers[str(j['path'])].append(dict(candidate=i,label=dets[0]['label'] if dets else None,candidate_labels=list(dict.fromkeys(d['label'] for d in dets)),answer=output.get('answer','')))
                kind=cache_read(j,'sam')['candidates'][i]['kind']
                expected={'bag':'lays_classic','box':'oreo_box','can':'arctic_ocean_orange_soda','bottle':'wuyishan_mineral_water'}[kind]
                if not any(d['label']==expected for d in dets):
                    target=next(c for c in choices if c['label']==expected)
                    recovery.append((j,i,crop,target))
            print(f'[VERIFY] {min(start+len(part),len(requests))}/{len(requests)} isolated instances',flush=True)
        for start in range(0,len(recovery),args.batch_size):
            part=recovery[start:start+args.batch_size]
            outputs=w.detect_batch([(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),[target['prompt'],'unrelated object']) for j,i,crop,target in part],verbose=False,generation_mode='hybrid')
            for (j,i,crop,target),output in zip(part,outputs):
                dets=shared.parse_multiclass_result(output,crop,[target])
                row=next(r for r in answers[str(j['path'])] if r['candidate']==i)
                row['recovery_answer']=output.get('answer','')
                if dets:
                    row['candidate_labels'].append(target['label']);row['label']=target['label']
            print(f'[VERIFY-RECOVERY] {min(start+len(part),len(recovery))}/{len(recovery)}',flush=True)
        # A second view retains the isolated object's appearance when context
        # around an edge-on carton dominates the first crop.
        retry=[]
        for j,i,crop,target in recovery:
            row=next(r for r in answers[str(j['path'])] if r['candidate']==i)
            if target['label'] in row['candidate_labels']:continue
            frame=cv2.imread(str(j['path']));mask=np.load(j['out']/'cache'/f'{j["stem"]}_sam.npz')['masks'][i]
            b=bbox(mask);r=shared.expand_xyxy(b,frame.shape[1],frame.shape[0],.08)
            isolated=np.full_like(frame,180);isolated[mask]=frame[mask]
            im=isolated[r['y1']:r['y2'],r['x1']:r['x2']]
            retry.append((j,i,im,target))
        for start in range(0,len(retry),args.batch_size):
            part=retry[start:start+args.batch_size]
            outputs=w.detect_batch([(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),[target['prompt']]) for j,i,im,target in part],verbose=False,generation_mode='hybrid')
            for (j,i,im,target),output in zip(part,outputs):
                row=next(r for r in answers[str(j['path'])] if r['candidate']==i)
                row['isolated_recovery_answer']=output.get('answer','')
                if shared.parse_multiclass_result(output,im,[target]):row['candidate_labels'].append(target['label']);row['label']=target['label']
        for j in todo:cache_write(j,'verify',results=sorted(answers[str(j['path'])],key=lambda r:r['candidate']))
    finally:
        release_locate_worker(w);del w;gc.collect();torch.cuda.empty_cache()


def visibility(row,mask,allrows,allmasks,cfg):
    b=row['box'];h,w=mask.shape;y,x=np.where(mask);bw=b['x2']-b['x1'];bh=b['y2']-b['y1']
    if x.min()<=cfg['edge_margin_pixels'] or y.min()<=cfg['edge_margin_pixels'] or x.max()>=w-1-cfg['edge_margin_pixels'] or y.max()>=h-1-cfg['edge_margin_pixels']:return 'frame_clipped'
    if mask.sum()<max(400,cfg['min_area_pixels']) or min(bw,bh)<max(12,cfg['min_short_side']):return 'too_small'
    if bh<h*(.16 if row['kind']=='bag' else .125):return 'incomplete_small_package'
    cs,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contour=max(cs,key=cv2.contourArea);hull=cv2.convexHull(contour)
    solidity=float(cv2.contourArea(contour)/max(1,cv2.contourArea(hull)))
    if solidity<cfg['min_solidity']:return 'occluded_concave_silhouette'
    if row['kind'] in ('can','bottle','box'):
        if bh/bw<1.6 and row['kind'] in ('can','bottle'):return 'short_or_merged_container'
        if row['kind']=='can' and bh/bw>4.6:return 'rear_can_visible_sliver'
        if row['kind']=='box' and bh/bw<1.4:return 'occluded_short_carton'
        widths=np.count_nonzero(mask[b['y1']:b['y2'],b['x1']:b['x2']],axis=1)
        lower=widths[int(.72*bh):int(.94*bh)]
        if lower.size and np.quantile(lower,.5)<max(3,np.quantile(widths,.8)*.62):return 'occluded_base'
        if row['kind']=='bottle':
            cap=np.quantile(widths[:max(2,int(.1*bh))],.9)
            body=np.quantile(widths[int(.4*bh):int(.85*bh)],.5)
            if cap/max(1,body)>.78:return 'rear_bottle_body_occluded'
        if row['kind']=='can':
            cap=np.quantile(widths[:max(2,int(.1*bh))],.9)
            body=np.quantile(widths[int(.4*bh):int(.85*bh)],.5)
            if cap/max(1,body)>1.18:return 'rear_can_body_occluded'
    hull_region=np.zeros_like(mask,dtype=np.uint8);cv2.fillConvexPoly(hull_region,hull,1)
    lower_hull=hull_region.astype(bool);lower_hull[:int(b['y1']+bh*.45)]=False
    missing=lower_hull&~mask
    for other,om in zip(allrows,allmasks):
        if other is row:continue
        ob=other['box'];occ=np.count_nonzero(missing&om)/max(1,lower_hull.sum())
        if row['kind']=='bag' and other['kind']!='bag' and occ>.08:return 'bag_occluded_by_container'
        if row['kind'] in ('can','bottle','box') and ob['y2']>b['y2']+bh*.05 and occ>.028:return 'lower_contour_occluded'
    for other,om in zip(allrows,allmasks):
        if other is row or other['kind']!=row['kind']:continue
        ob=other['box'];ow=ob['x2']-ob['x1'];oh=ob['y2']-ob['y1']
        xo=max(0,min(b['x2'],ob['x2'])-max(b['x1'],ob['x1']))/max(1,min(bw,ow))
        # A rear bottle/can top ends above the base of the overlapping front item.
        if row['kind'] in ('can','bottle') and xo>.25 and bh<oh*cfg['rear_height_ratio'] and b['y1']<ob['y1']+oh*.35 and ob['y1']<b['y2']<ob['y2']-oh*.15:return 'rear_row_occluded'
        if row['kind']=='can' and xo>.10 and bh<oh*.98 and abs(b['y1']-ob['y1'])<max(bh,oh)*.30 and b['y2']<ob['y2']-bh*.10:return 'rear_can_overlap'
        if row['kind']=='bag' and xo>.18 and bh<oh*.68 and b['y1']<ob['y1']+oh*.35 and ob['y1']<b['y2']<ob['y2']-oh*.2:return 'rear_bag_occluded'
    return None


def render(frame,objects):
    im=frame.copy()
    short={'lays_classic':'yellow','lays_blue':'blue','lays_green':'green','oreo_box':'oreo',
        'arctic_ocean_orange_soda':'arctic','coca_cola_classic':'cola','sprite_green':'sprite','wuyishan_mineral_water':'water'}
    for obj in objects:
        color=tuple(obj['color_bgr']);mask=obj['mask'];im[mask]=(im[mask]*.83+np.array(color)*.17).astype(np.uint8)
        if obj['keypoints']:
            pts=np.array(list(obj['keypoints'].values()))[[0,2,3,1]]
        else:pts=np.array(obj['rotation']['points'])
        p=np.rint(pts).astype(np.int32);cv2.polylines(im,[p],True,color,1,cv2.LINE_AA)
        if obj['keypoints']:
            for pt in p:cv2.circle(im,tuple(pt),3,(255,255,255),-1);cv2.circle(im,tuple(pt),3,color,1)
        b=bbox(mask);cv2.putText(im,f"{obj['group_id']}:{short[obj['label']]}",(max(0,b['x1']-4),max(13,b['y1']-5)),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1,cv2.LINE_AA)
    return im


def export(args,jobs,classes):
    cm={c['label']:c for c in classes};totals=Counter();rejects=Counter();stats=[];errors=[]
    from tools.validate_pose_dataset import validate_file
    for ix,j in enumerate(jobs,1):
        rows=cache_read(j,'sam')['candidates'];masks=np.load(j['out']/'cache'/f'{j["stem"]}_sam.npz')['masks']
        verified={r['candidate']:r for r in cache_read(j,'verify')['results']};f=cv2.imread(str(j['path']));h,w=f.shape[:2]
        objects=[];shapes=[];rejected=[];idmask=np.zeros((h,w),np.uint16)
        for i,(row,mask) in enumerate(zip(rows,masks)):
            label,features=appearance_label(f,mask,row,verified.get(i,{}),classes)
            reason=visibility(row,mask,rows,masks,j['raw']['visibility'])
            if not label:reason=reason or 'locate_semantic_recheck_failed'
            if reason:rejected.append(dict(candidate=i,label=label,reason=reason,box=row['box']));rejects[reason]+=1;continue
            if any(np.count_nonzero(mask&o['mask'])/max(1,min(mask.sum(),o['mask'].sum()))>.72 for o in objects):
                rejected.append(dict(candidate=i,label=label,reason='duplicate'));continue
            rotation=mask_to_rotation_box(mask)
            if rotation is None:raise RuntimeError('No OBB for accepted mask')
            # Keep the original minimum-area rectangle; permit its corners to
            # extend slightly around a complete silhouette while clipping to frame.
            rotation['points']=[[float(np.clip(x,0,w-1)),float(np.clip(y,0,h-1))] for x,y in rotation['points']]
            kp=package_keypoints(mask,rotation,label,corner_order='image_cycle') if cm[label]['pose_enabled'] else {}
            gid=len(objects)+1;shapes.append(make_xany_rotation_shape(label,rotation,gid,score=row['score']))
            for ki,name in enumerate(POSE_KEYPOINT_NAMES):
                if kp:shapes.append(make_xany_point_shape(f'{label} {name}',kp[f'{label} {name}'],gid,score=row['score'],keypoint_name=name,keypoint_index=ki,pose_enabled=True,keypoint_source='single_image_sam3_visible_package_contour'))
            idmask[mask]=gid
            objects.append(dict(group_id=gid,label=label,mask=mask,keypoints=kp,rotation=rotation,color_bgr=cm[label]['color_bgr'],sam_score=row['score'],candidate=i,box=row['box'],mask_source=row['source'],appearance=features))
            totals[label]+=1
        ann=j['out']/'dataset'/f'{j["stem"]}.json';shutil.copy2(j['path'],ann.with_name(j['path'].name))
        write_xanylabeling_json(str(ann),j['path'].name,w,h,shapes,'lays7_'+j['group'],annotation_mode='mixed_pose_obb')
        cv2.imwrite(str(j['out']/'preview'/j['path'].name),render(f,objects));cv2.imwrite(str(j['out']/'masks'/f'{j["stem"]}.png'),idmask)
        np.savez_compressed(j['out']/'instances'/f'{j["stem"]}.npz',masks=np.asarray([o['mask'] for o in objects],dtype=bool) if objects else np.zeros((0,h,w),bool))
        records=[{k:v for k,v in o.items() if k not in ('mask','color_bgr')} for o in objects]
        atomic_json(j['out']/'audit'/f'{j["stem"]}.json',dict(source=str(j['path']),objects=records,rejected=rejected,policy=j['raw']['annotation_policy']))
        er,pi,pc=validate_file(ann);errors.extend(er)
        for o in objects:
            if bool(o['keypoints'])!=cm[o['label']]['pose_enabled']:errors.append(f'{ann.name}: wrong annotation mode')
        stats.append(dict(source=str(j['path']),folder=j['path'].parent.name,counts=dict(Counter(o['label'] for o in objects)),pose_points=sum(4 for o in objects if o['keypoints']),rejected=len(rejected)))
        print(f'[EXPORT] {ix}/{len(jobs)} {j["path"].name}: {stats[-1]["counts"]}',flush=True)
    report=dict(images=len(jobs),objects=sum(totals.values()),class_counts=dict(totals),pose_points=sum(r['pose_points'] for r in stats),rejection_reasons=dict(rejects),errors=errors,per_image=stats,policy='only complete visible front-row instances; clipped and occluded rear instances excluded',visual_review_scope='fixed 20 source images only')
    atomic_json(Path(args.output_root)/'summary.json',report)
    for folder in {j['path'].parent.name for j in jobs}:
        g=next(j['group'] for j in jobs if j['path'].parent.name==folder);shutil.copy2(ROOT/f'configs/sku/lays7/{g}.yaml',Path(args.output_root)/folder/'sku_config.yaml')
    print('[SUMMARY] '+json.dumps({k:v for k,v in report.items() if k!='per_image'},ensure_ascii=False),flush=True)
    if errors:raise RuntimeError(f'{len(errors)} export validation errors')


def main(default_group=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['review','full'],default='review');p.add_argument('--stage',choices=['all','locate','segment','verify','export'],default='all')
    p.add_argument('--input-root',default=PLAN['source']);p.add_argument('--output-root');p.add_argument('--group',choices=list(PLAN['groups']),default=default_group);p.add_argument('--folder')
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--threads',type=int,default=32)
    args=p.parse_args();args.output_root=args.output_root or str(ROOT/'data/lays7_review20/final' if args.mode=='review' else PLAN['output'])
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(4);cv2.setNumThreads(4)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
    jobs,classes=sources(args);start=time.perf_counter()
    if not jobs:raise ValueError('No source images selected')
    print(f'[START] mode={args.mode} images={len(jobs)} batch={args.batch_size} threads={args.threads}',flush=True)
    timings={}
    for name,fn in [('locate',locate),('segment',segment),('verify',verify),('export',export)]:
        if args.stage in ('all',name):
            ts=time.perf_counter();fn(args,jobs,classes);timings[name]=round(time.perf_counter()-ts,2)
    atomic_json(Path(args.output_root)/f'timing_{args.stage}.json',dict(seconds=round(time.perf_counter()-start,2),stages=timings,threads=args.threads,batch_size=args.batch_size,images=len(jobs),gpu=torch.cuda.get_device_name(0)))
    print(f'[DONE] {time.perf_counter()-start:.2f} seconds',flush=True)
if __name__=='__main__':main()
