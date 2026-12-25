#!/usr/bin/env python3
"""LocateAnything-3B + SAM3: only the 好丽友·好朋友 small face, four perspective corners."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import random
import shutil
import time

import auto_annotate_3sku_pose_add_locateanything3b_sam as base

cv2, np, torch = base.cv2, base.np, base.torch
ROOT = Path(__file__).resolve().parent
LABEL = 'haoliyou'


def dedupe_detections(rows):
    """A cropped fragment must never suppress a complete carton detection."""
    kept=[]
    for row in sorted(rows,key=lambda d:(d['x2']-d['x1'])*(d['y2']-d['y1']),reverse=True):
        if not any(base.bbox_iou(row,old)>.82 for old in kept):kept.append(row)
    return kept


def red_regions(frame):
    """Colour proposes model queries, never labels or corners."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = ((hsv[:,:,0] < 12) | (hsv[:,:,0] > 170)) & (hsv[:,:,1] > 85) & (hsv[:,:,2] > 40)
    binary = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary,8)
    rows = []
    for x,y,bw,bh,area in stats[1:]:
        if area < 350 or min(bw,bh) < 18 or area/(bw*bh) < .28 or bh/bw > 3:
            continue
        rows.append(dict(label=LABEL,x1=int(x),y1=int(y),x2=int(x+bw),y2=int(y+bh)))
    return sorted(rows,key=lambda d:(d['x2']-d['x1'])*(d['y2']-d['y1']),reverse=True)[:8]


def recognize(args, paths, frames, sku, raw, out):
    cfg = raw['pipeline']['locate_driven_sam']
    checkpoint = Path(base.resolve_sam_checkpoint(args.sam_checkpoint))
    signature = hashlib.sha256(json.dumps([raw['classes'], cfg, args.sam_resolution,
        str(checkpoint),checkpoint.stat().st_mtime_ns,args.locate_checkpoint,
        Path(args.locate_config).read_text(), args.locate_max_new_tokens,
        raw['pipeline'].get('locate_roi'),raw['side_face'],
        hashlib.sha256((ROOT/raw['side_face']['references']).read_bytes()).hexdigest(),'haoliyou-model-v4'],
        sort_keys=True).encode()).hexdigest()
    cache = out/'cache/instances'; cache.mkdir(parents=True,exist_ok=True)
    result, todo = {}, []
    stamps = {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
    for p in paths:
        meta = cache/(p.stem+'.json')
        if args.reuse_locate_cache and meta.exists() and meta.with_suffix('.npz').exists():
            r=json.loads(meta.read_text())
            if r.get('signature')==signature and r.get('stat')==stamps[str(p)]:
                with np.load(meta.with_suffix('.npz')) as data:
                    result[str(p)] = dict(detections=r['detections'],masks=[
                        (data[f'm{i}'].astype(bool),row) for i,row in enumerate(r['masks'])])
                continue
        todo.append(p)
    args.model_evidence_cache_hits=len(result)
    if not todo:
        print('[MODELS] all LocateAnything + SAM evidence reused',flush=True)
        return result
    regions={str(p):red_regions(frames[str(p)]) for p in todo}
    if raw['pipeline'].get('locate_roi',{}).get('use_panel_texture',False):
        from video_obb_pipeline.haoliyou_side import FriendsPanelMatcher,box_coverage
        matcher=FriendsPanelMatcher(ROOT/raw['side_face']['references'],raw['side_face'])
        def texture_job(p):
            return matcher.detect(frames[str(p)],hashlib.sha256(p.read_bytes()).hexdigest())
        with ThreadPoolExecutor(max_workers=min(args.threads,raw['performance']['cpu_workers'])) as pool:
            proposals=list(pool.map(texture_job,todo))
        args.panel_proposals=dict(zip(map(str,todo),proposals))
        for p,rows in zip(todo,proposals):
            # Keep all regions when texture is insufficient. Global model queries
            # and the complete SAM image pass always remain enabled.
            if rows:
                regions[str(p)]=[d for d in regions[str(p)] if any(box_coverage(r['quad'],d)>.5 for r in rows)]
        print(f'[ROI] {sum(map(len,regions.values()))} texture-supported component queries',flush=True)
    locate_cache=out/'cache/locate_queries.json'
    saved=json.loads(locate_cache.read_text()) if args.reuse_locate_cache and locate_cache.exists() else {}
    saved=saved if saved.get('signature')==signature else dict(signature=signature,queries={})
    detections={str(p):[] for p in todo}
    jobs=[]
    for p in todo:
        frame=frames[str(p)]
        crops=[dict(x1=0,y1=0,x2=frame.shape[1],y2=frame.shape[0])]
        crops += [base.shared.expand_xyxy(d,frame.shape[1],frame.shape[0],.45) for d in regions[str(p)]]
        for crop in crops:
            key=hashlib.sha256(json.dumps([str(p),stamps[str(p)],crop],sort_keys=True).encode()).hexdigest()
            if key in saved['queries']:
                detections[str(p)].extend(saved['queries'][key])
            else:
                jobs.append((key,str(p),crop,frame[crop['y1']:crop['y2'],crop['x1']:crop['x2']]))
    if jobs:
        worker_type=base.load_locate_worker(args.xany_server_root,args.locate_config)
        worker=worker_type(args.locate_checkpoint,device='cuda',dtype='bfloat16',attn='sdpa',
            vision_attn='sdpa',scheduler='pipeline',group_size=0,
            max_new_tokens=args.locate_max_new_tokens,temperature=0)
        try:
            with torch.inference_mode():
                for start in range(0,len(jobs),args.batch_size):
                    batch=jobs[start:start+args.batch_size]
                    outputs=base.shared.locate_multiclass_batch(worker,[j[3] for j in batch],sku['classes'])
                    for (key,name,crop,_),rows in zip(batch,outputs):
                        for d in rows:
                            for axis in ('x','y'):
                                for end in ('1','2'):
                                    d[axis+end]+=crop[axis+'1']
                            d['query_crop']=crop
                        rows=dedupe_detections(rows)
                        saved['queries'][key]=rows
                        detections[name].extend(rows)
                    base.atomic_json(locate_cache,saved)
                    print(f'[LOCATE] {min(start+args.batch_size,len(jobs))}/{len(jobs)} queries saved',flush=True)
        finally:
            runner=getattr(worker,'cuda_batch',None)
            args.locate_oom_retries=getattr(runner,'oom_retries',0)
            args.locate_effective_batch_limit=getattr(runner,'limit',None) or args.batch_size
            base.release_locate_worker(worker)
            del worker
            gc.collect();torch.cuda.empty_cache()
    build,Processor=base.load_sam_image_tools(args.project_root)
    model=build(checkpoint_path=str(checkpoint),load_from_HF=False,device='cuda',
        enable_segmentation=True,enable_inst_interactivity=False,compile=False)
    processor=Processor(model,resolution=args.sam_resolution or cfg['resolution'],device='cuda',
        confidence_threshold=cfg['confidence_threshold'])
    try:
        for index,p in enumerate(todo,1):
            name=str(p);frame=frames[name]
            semantic=base.semantic_package_masks(processor,frame,cfg)
            masks=[(m,dict(sam_score=s,source='whole_image_text',exclude=key.startswith('_exclude_')))
                   for key,rows in semantic.items() for m,s in rows]
            # Re-encode small components at the native SAM input resolution.
            # This resolves neighbouring distant cartons without reducing the full-frame resolution.
            for d in regions[name]:
                if d['y2']-d['y1'] > 180:
                    continue
                crop=base.shared.expand_xyxy(d,frame.shape[1],frame.shape[0],.35)
                roi=frame[crop['y1']:crop['y2'],crop['x1']:crop['x2']]
                local=dict(cfg,whole_package=dict(cfg['whole_package'],exclude_prompts=[]))
                semantic=base.semantic_package_masks(processor,roi,local)
                for m,s in semantic.get(LABEL,[]):
                    full=np.zeros(frame.shape[:2],bool)
                    full[crop['y1']:crop['y2'],crop['x1']:crop['x2']]=m
                    masks.append((full,dict(sam_score=s,source='red_roi_text',query_crop=crop,exclude=False)))
            detections[name]=dedupe_detections(detections[name])
            result[name]=dict(detections=detections[name],masks=masks)
            meta=cache/(p.stem+'.json');temp=meta.with_suffix('.npz.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream,**{f'm{i}':m for i,(m,row) in enumerate(masks)})
            meta.unlink(missing_ok=True);temp.replace(meta.with_suffix('.npz'))
            base.atomic_json(meta,dict(signature=signature,stat=stamps[name],detections=detections[name],
                masks=[row for m,row in masks]))
            print(f'[SAM] {index}/{len(todo)} {p.name} detections={len(detections[name])} masks={len(masks)}',flush=True)
    finally:
        del processor,model
        gc.collect();torch.cuda.empty_cache()
    # Inspect independently segmented physical cartons before applying the
    # identity gate, so an absent Locate box cannot silently remove an instance.
    from video_obb_pipeline.haoliyou_side import FriendsPanelMatcher
    matcher=FriendsPanelMatcher(ROOT/raw['side_face']['references'],raw['side_face'])
    repairs=[]
    for p in todo:
        name=str(p);frame=frames[name];ev=result[name]
        for mask,row in matcher.physical_instances(frame,ev,require_locate=False):
            if any(mask[d['y1']:d['y2'],d['x1']:d['x2']].sum()/mask.sum()>.65 for d in ev['detections']):continue
            props=matcher.mask_proposals(frame,mask,hashlib.sha256(p.read_bytes()).hexdigest())
            if not props:continue
            crop=base.shared.expand_xyxy(row['box'],frame.shape[1],frame.shape[0],.55)
            repairs.append((name,crop,frame[crop['y1']:crop['y2'],crop['x1']:crop['x2']]))
    if repairs:
        print(f'[LOCATE-REPAIR] {len(repairs)} unsupported SAM instances; extended queries',flush=True)
        worker_type=base.load_locate_worker(args.xany_server_root,args.locate_config)
        worker=worker_type(args.locate_checkpoint,device='cuda',dtype='bfloat16',attn='sdpa',
            vision_attn='sdpa',scheduler='pipeline',group_size=0,max_new_tokens=512,temperature=0)
        try:
            with torch.inference_mode():
                for start in range(0,len(repairs),args.batch_size):
                    batch=repairs[start:start+args.batch_size]
                    outputs=base.shared.locate_multiclass_batch(worker,[j[2] for j in batch],sku['classes'])
                    for (name,crop,_),rows in zip(batch,outputs):
                        for d in rows:
                            for axis in ('x','y'):
                                for end in ('1','2'):d[axis+end]+=crop[axis+'1']
                            d['query_crop']=crop;d['locate_source']='unsupported_sam_roi_recheck'
                        result[name]['detections']=dedupe_detections(result[name]['detections']+rows)
                        meta=cache/(Path(name).stem+'.json');saved_meta=json.loads(meta.read_text())
                        saved_meta['detections']=result[name]['detections'];base.atomic_json(meta,saved_meta)
        finally:
            base.release_locate_worker(worker);del worker
            gc.collect();torch.cuda.empty_cache()
    args.locate_repair_queries=len(repairs)
    return result


def main():
    args=base.parse_args(default_input_dir='/home/yhn/Desktop/data_sku/image/haoliyou',
        default_output_dir='/home/yhn/Desktop/data_sku/haoliyou_side_pose_auto',
        default_config=ROOT/'configs/sku/haoliyou/side_pose.yaml',default_batch_size=2,description=__doc__)
    started=time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    raw=base.shared.load_raw_yaml(args.sku_config);sku=base.load_sku_config(args.sku_config)
    if [c['label'] for c in sku['classes']] != [LABEL]:
        raise ValueError('Only haoliyou is supported by this entry')
    torch.set_num_threads(min(args.threads,raw['performance']['torch_threads']))
    torch.set_num_interop_threads(min(4,args.threads));cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(raw['performance']['max_vram_gib']*1024**3/total)
    paths=base.shared.list_images(args.input_dir,args.recursive)
    if args.sample_size:
        paths=sorted(random.Random(args.seed).sample(paths,args.sample_size))
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError('No images or duplicate image stems')
    source=Path(args.input_dir).resolve();out=Path(args.output_dir).resolve()
    if out==source or source in out.parents or out in source.parents:
        raise ValueError('Output must be separate from input')
    manifest=out/'sample_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['images'] != [str(p.resolve()) for p in paths]:
        raise ValueError('Output belongs to another image selection')
    for sub in ('dataset','preview','masks','sam_masks','audit','cache','locate_debug'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    base.atomic_json(manifest,dict(seed=args.seed if args.sample_size else None,image_count=len(paths),
        images=[str(p.resolve()) for p in paths]))
    args.pending_images=[p for p in paths if args.force or not (
        (out/'dataset'/(p.stem+'.json')).exists() and (out/'audit'/(p.stem+'.json')).exists())]
    if not args.pending_images:
        print(f'[DONE] {len(paths)} existing annotations preserved; use --force to re-export.',flush=True)
        return
    shutil.copy2(args.sku_config,out/'sku_config.yaml')
    with ThreadPoolExecutor(max_workers=min(args.threads,16)) as pool:
        decoded=list(pool.map(lambda p:cv2.imread(str(p)),paths))
    if any(im is None for im in decoded):
        raise ValueError('Unreadable input image')
    frames=dict(zip(map(str,paths),decoded))
    print(f'[START] {len(args.pending_images)}/{len(paths)} pending images | {torch.cuda.get_device_name(0)} | '
        f'allocator cap={raw["performance"]["max_vram_gib"]:.1f} GiB',flush=True)
    evidence=recognize(args,args.pending_images,frames,sku,raw,out)
    model_seconds=time.perf_counter()-started
    from video_obb_pipeline.haoliyou_side import export_dataset
    export_dataset(args,paths,frames,evidence,sku,raw,out,started)
    summary=json.loads((out/'summary.json').read_text())
    summary.update(model_stage_seconds=round(model_seconds,2),
        geometry_export_seconds=round(time.perf_counter()-started-model_seconds,2),
        peak_gpu_reserved_gib=round(torch.cuda.max_memory_reserved()/1024**3,2),
        peak_gpu_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3,2),
        model_evidence_cache_hits=args.model_evidence_cache_hits,
        locate_oom_retries=getattr(args,'locate_oom_retries',0),threads=args.threads,
        locate_repair_queries=getattr(args,'locate_repair_queries',0),
        locate_batch_size=args.batch_size,allocator_cap_gib=raw['performance']['max_vram_gib'])
    base.atomic_json(out/'summary.json',summary)
    if not args.model_evidence_cache_hits:
        base.atomic_json(out/'runtime_benchmark.json',dict(summary,fresh_model_images=len(args.pending_images)))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
