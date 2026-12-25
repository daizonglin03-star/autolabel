#!/usr/bin/env python3
"""Green Lays: LocateAnything-3B + SAM3, perspective narrow side pose."""
from pathlib import Path
from collections import Counter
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
LABEL = 'lays_green'


def box_of(mask):
    y, x = np.where(mask)
    return dict(label=LABEL, x1=int(x.min()), y1=int(y.min()),
                x2=int(x.max())+1, y2=int(y.max())+1)


def clean_instance_mask(mask):
    """The photographed upright bags are contiguous; discard stray SAM islands."""
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if count<2:
        return mask
    main=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    result=(labels==main).astype(np.uint8)
    contours,_=cv2.findContours(result,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result,contours,-1,1,cv2.FILLED)
    return result.astype(bool)


def mask_box_overlap(mask, det):
    return np.count_nonzero(mask[max(0,det['y1']):det['y2'], max(0,det['x1']):det['x2']])/max(1,mask.sum())


def recognize(args, paths, frames, sku, raw, out):
    """Cache actual model evidence; geometry changes never trigger GPU reruns."""
    sam_cfg = raw['pipeline']['locate_driven_sam']
    cache_dir = out/'cache/instances'
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_stamp = lambda p: [str(p), Path(p).stat().st_size, Path(p).stat().st_mtime_ns]
    sam_checkpoint = base.resolve_sam_checkpoint(args.sam_checkpoint)
    sam_signature={key:value for key,value in sam_cfg.items() if key!='enabled'}
    signature = hashlib.sha256(json.dumps([sam_signature, checkpoint_stamp(sam_checkpoint),
        args.sam_resolution, args.locate_checkpoint, raw['classes'],
        args.locate_max_new_tokens, 'green-v1'], sort_keys=True).encode()).hexdigest()
    stamps = {str(p): [p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
    result, todo = {}, []
    for p in paths:
        meta_path = cache_dir/(p.stem+'.json')
        if args.reuse_locate_cache and meta_path.exists() and meta_path.with_suffix('.npz').exists():
            meta = json.loads(meta_path.read_text())
            if meta.get('signature') == signature and meta.get('stat') == stamps[str(p)]:
                with np.load(cache_dir/(p.stem+'.npz')) as arrays:
                    result[str(p)] = []
                    for i,row in enumerate(meta['objects']):
                        mask=clean_instance_mask(arrays[f'm{i}'].astype(bool))
                        result[str(p)].append((mask,dict(row,box=box_of(mask))))
                continue
        todo.append(p)
    args.model_evidence_cache_hits=len(result)
    if not todo:
        print('[MODELS] matching LocateAnything + SAM evidence cache reused',flush=True)
        return result

    def save_evidence(name):
        p=Path(name)
        rows=result[str(p)]
        array_path=cache_dir/(p.stem+'.npz')
        meta_path=cache_dir/(p.stem+'.json')
        temp=array_path.with_suffix('.npz.tmp')
        with temp.open('wb') as stream:
            np.savez_compressed(stream,**{f'm{i}':m for i,(m,r) in enumerate(rows)})
        # Metadata is the commit marker; never reuse an incomplete pair.
        meta_path.unlink(missing_ok=True)
        temp.replace(array_path)
        base.atomic_json(meta_path,dict(signature=signature,stat=stamps[str(p)],
            objects=[row for mask,row in rows]))

    with torch.inference_mode():
        detections = base.run_locate(args,todo,frames,sku['classes'],raw,out)
    build, Processor = base.load_sam_image_tools(args.project_root)
    model = build(checkpoint_path=sam_checkpoint,load_from_HF=False,device='cuda',
                  enable_segmentation=True,enable_inst_interactivity=False,compile=False)
    processor = Processor(model,resolution=args.sam_resolution or sam_cfg['resolution'],
                          device='cuda',confidence_threshold=sam_cfg['confidence_threshold'])
    verification = []
    for index,p in enumerate(todo,1):
        frame = frames[str(p)]
        semantic = base.semantic_package_masks(processor,frame,sam_cfg)
        exclude = [m for key,rows in semantic.items() if key.startswith('_exclude_') for m,_ in rows]
        hypotheses = [(clean_instance_mask(m),s,'whole_image_text') for m,s in semantic.get(LABEL,[])]
        for det in detections[str(p)]:
            area=max(1,(det['x2']-det['x1'])*(det['y2']-det['y1']))
            if any(mask_box_overlap(m,det)*m.sum()/max(1,min(area,m.sum()))>.65 for m,_,_ in hypotheses):
                continue
            m,s,_ = base.segment_proposal(processor,frame,det,sam_cfg)
            if m is not None and float(s or 0)>=sam_cfg['min_accept_score']:
                hypotheses.append((clean_instance_mask(m),s,'locate_box_crop'))
        kept = []
        for mask,score,origin in sorted(hypotheses,key=lambda r:r[0].sum(),reverse=True):
            det = box_of(mask)
            bw,bh=det['x2']-det['x1'],det['y2']-det['y1']
            if mask.sum()<1800 or bh<140 or bh/bw<1.15:
                continue
            hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            green=(hsv[:,:,0]>=32)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>65)&(hsv[:,:,2]>35)
            if green[mask].mean()<.30:
                continue
            if any(np.count_nonzero(mask & m)/max(1,mask.sum())>.65 for m in exclude):
                continue
            if any(np.count_nonzero(mask & m)/max(1,min(mask.sum(),m.sum()))>.75 for m,_ in kept):
                continue
            verified = any(mask_box_overlap(mask,d)>.68 for d in detections[str(p)])
            row=dict(sam_score=float(score),sam_source=origin,box=det,locate_verified=verified)
            kept.append((mask,row))
            if not verified:
                crop=base.shared.expand_xyxy(det,frame.shape[1],frame.shape[0],.2)
                verification.append((str(p),mask,row,crop,frame[crop['y1']:crop['y2'],crop['x1']:crop['x2']]))
        result[str(p)] = sorted(kept,key=lambda r:r[1]['box']['x1'])
        if all(row['locate_verified'] for mask,row in kept):
            save_evidence(str(p))
        print(f'[SAM] {index}/{len(todo)} {p.name} physical bags={len(kept)}',flush=True)
    del processor,model
    gc.collect()
    torch.cuda.empty_cache()
    if verification:
        pending=Counter(job[0] for job in verification)
        worker_type=base.load_locate_worker(args.xany_server_root,args.locate_config)
        worker=worker_type(args.locate_checkpoint,device='cuda',dtype='bfloat16',attn='sdpa',
            vision_attn='sdpa',scheduler='pipeline',group_size=0,
            max_new_tokens=args.locate_max_new_tokens,temperature=0)
        try:
            for start in range(0,len(verification),args.batch_size):
                jobs=verification[start:start+args.batch_size]
                outputs=base.shared.locate_multiclass_batch(worker,[j[4] for j in jobs],sku['classes'])
                for (name,mask,row,crop,_),ds in zip(jobs,outputs):
                    for d in ds:
                        for axis in ('x','y'):
                            for end in ('1','2'):
                                d[axis+end]+=crop[axis+'1']
                    row['locate_verified']=any(mask_box_overlap(mask,d)>.6 for d in ds)
                    row['locate_crop_recheck']=True
                    pending[name]-=1
                    if not pending[name]:
                        save_evidence(name)
                print(f'[LOCATE-RECHECK] {min(start+args.batch_size,len(verification))}/'
                      f'{len(verification)} saved',flush=True)
        finally:
            runner=getattr(worker,'cuda_batch',None)
            args.locate_oom_retries=getattr(args,'locate_oom_retries',0)+getattr(runner,'oom_retries',0)
            args.locate_effective_batch_limit=min(
                getattr(args,'locate_effective_batch_limit',args.batch_size),
                getattr(runner,'limit',None) or args.batch_size)
            base.release_locate_worker(worker)
            del worker
            gc.collect()
    return result


def setup(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for LocateAnything-3B + SAM3')
    torch.set_num_threads(min(16,args.threads))
    torch.set_num_interop_threads(min(4,args.threads))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    raw=base.shared.load_raw_yaml(args.sku_config)
    budget=float(raw['performance']['max_vram_gib'])*1024**3
    free,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.,budget/total))
    args.allocator_cap_gib=budget/1024**3
    print(f'[GPU] allocator cap={args.allocator_cap_gib:.1f} GiB; free={free/1024**3:.1f} GiB',flush=True)
    paths=base.shared.list_images(args.input_dir,args.recursive)
    if args.sample_size:
        if args.sample_size>len(paths):
            raise ValueError('sample-size exceeds available images')
        paths=sorted(random.Random(args.seed).sample(paths,args.sample_size))
    if not paths or len({p.stem for p in paths})!=len(paths):
        raise ValueError('No images or duplicate image stems')
    out=Path(args.output_dir).resolve()
    source=Path(args.input_dir).resolve()
    if out==source or source in out.parents or out in source.parents:
        raise ValueError('Output must be separate from the original source directory')
    manifest=out/'sample_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['images']!=[str(p.resolve()) for p in paths]:
        raise ValueError('Output belongs to a different image selection')
    for sub in ('dataset','preview','masks','sam_masks','audit','cache','locate_debug'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    sku=base.load_sku_config(args.sku_config)
    raw=base.shared.load_raw_yaml(args.sku_config)
    if len(sku['classes'])!=1 or sku['classes'][0]['label']!=LABEL:
        raise ValueError('This entry requires only lays_green')
    base.atomic_json(out/'sample_manifest.json',dict(seed=args.seed if args.sample_size else None,
        image_count=len(paths),images=[str(p.resolve()) for p in paths]))
    shutil.copy2(args.sku_config,out/'sku_config.yaml')
    with ThreadPoolExecutor(max_workers=min(16,args.threads)) as pool:
        decoded=list(pool.map(lambda p:cv2.imread(str(p)),paths))
    if any(im is None for im in decoded):
        raise ValueError('Unreadable image')
    return paths,dict(zip(map(str,paths),decoded)),sku,raw,out


def main():
    args=base.parse_args(default_input_dir='/home/yhn/Desktop/data_sku/image/lays_orin3',
        default_output_dir='/home/yhn/Desktop/data_sku/lays_orin3_side_pose_auto',
        default_config=ROOT/'configs/sku/lays_orin3/side_pose.yaml',default_batch_size=2,
        description=__doc__)
    started=time.perf_counter()
    paths,frames,sku,raw,out=setup(args)
    instances=recognize(args,paths,frames,sku,raw,out)
    model_seconds=time.perf_counter()-started
    from video_obb_pipeline.lays_green_side import export_side_dataset
    export_side_dataset(args,paths,frames,instances,sku,raw,out,started)
    summary=json.loads((out/'summary.json').read_text())
    summary.update(model_stage_seconds=round(model_seconds,2),
        geometry_export_seconds=round(time.perf_counter()-started-model_seconds,2),
        input_dir=str(Path(args.input_dir).resolve()),output_dir=str(out),
        threads=args.threads,locate_batch_size=args.batch_size,
        locate_effective_batch_limit=getattr(args,'locate_effective_batch_limit',None),
        locate_oom_retries=getattr(args,'locate_oom_retries',0),
        model_evidence_cache_hits=args.model_evidence_cache_hits,
        allocator_cap_gib=args.allocator_cap_gib,
        peak_gpu_reserved_gib=round(torch.cuda.max_memory_reserved()/1024**3,2),
        peak_gpu_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3,2))
    base.atomic_json(out/'summary.json',summary)


if __name__=='__main__':
    main()
