#!/usr/bin/env python3
"""Qdi small-side pose, using the project's LocateAnything-3B and SAM3 adapters."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
import random
import shutil
import time

import auto_annotate_3sku_pose_add_locateanything3b_sam as base
from video_obb_pipeline.qdi_side import QdiSideMatcher, image_hash, all_candidates, snap_observed_boundary
from video_obb_pipeline.oreo_side import polygon_mask

cv2, np, torch = base.cv2, base.np, base.torch
ROOT = Path(__file__).resolve().parent
LABEL = 'qdi'


def close_screen_border_notches(mask):
    """Fill depicted-object notches on a screen clipped by an image border.

    Require screen pixels on that same border both above and below a gap.
    Preserve interior occlusions made by real cartons in front of the screen.
    """
    filled = mask.copy()
    for reverse in (False, True):
        view = filled[:, ::-1] if reverse else filled
        ys = np.where(view[:, -1])[0]
        if len(ys) < 20:
            continue
        for y in range(int(ys.min()), int(ys.max()) + 1):
            xs = np.where(view[y])[0]
            if len(xs):
                view[y, xs[-1]:] = True
    return filled


def screen_hulls(masks):
    hulls=[]
    for mask,row in masks:
        if not row.get('exclude'):
            continue
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull=np.zeros(mask.shape,np.uint8)
            cv2.fillConvexPoly(hull,cv2.convexHull(np.concatenate(contours)),1)
            hulls.append(hull.astype(bool))
    return hulls


def quad_box(q, shape):
    q = np.asarray(q)
    lo, hi = np.floor(q.min(axis=0)).astype(int), np.ceil(q.max(axis=0)).astype(int)+1
    return dict(label=LABEL, x1=max(0, int(lo[0])), y1=max(0, int(lo[1])),
                x2=min(shape[1], int(hi[0])), y2=min(shape[0], int(hi[1])))


def side_box_coverage(q, det):
    q = np.float32(q)
    box = np.float32([[det['x1'], det['y1']], [det['x2'], det['y1']],
                      [det['x2'], det['y2']], [det['x1'], det['y2']]])
    area, _ = cv2.intersectConvexConvex(q, box)
    return float(area) / max(1., cv2.contourArea(q))


def side_mask_coverage(q, mask):
    # A one-pixel tolerance accounts for the rasterized silhouette boundary.
    support = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    pm = polygon_mask(mask.shape, q)
    return float(np.count_nonzero(pm & support)) / max(1, pm.sum())


def carton_appearance(frame, det, raw):
    crop = frame[max(0,det['y1']):det['y2'], max(0,det['x1']):det['x2']]
    if not crop.size:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    brown = (hsv[:,:,0] < 35) & (hsv[:,:,1] > 40) & (hsv[:,:,2] > 20)
    inner=hsv[max(0,int(len(hsv)*.15)):max(1,int(len(hsv)*.85)),max(0,int(hsv.shape[1]*.12)):max(1,int(hsv.shape[1]*.88))]
    cream=(inner[:,:,2]>120)&(inner[:,:,1]<155)
    return float(cream.mean())>.015 and float(brown.mean()) >= raw['appearance']['min_brown_fraction'] and float((hsv[:,:,2]<110).mean())>.25 and crop.size/3/(frame.shape[0]*frame.shape[1]) < .45


def mask_box_fraction(mask, det):
    return float(mask[det['y1']:det['y2'], det['x1']:det['x2']].sum()) / max(
        1, (det['x2']-det['x1'])*(det['y2']-det['y1']))


def is_short_fragment(mask, det):
    y, x = np.where(mask)
    if not len(y):
        return False
    return (mask_box_fraction(mask, det) > .4 and
            det['y2']-det['y1'] < .70*(y.max()-y.min()+1) and
            det['x2']-det['x1'] < 1.35*(x.max()-x.min()+1))


def model_signature(args, raw):
    checkpoint = Path(base.resolve_sam_checkpoint(args.sam_checkpoint))
    return hashlib.sha256(json.dumps(dict(classes=raw['classes'],
        sam=raw['pipeline']['locate_driven_sam'], sam_resolution=args.sam_resolution,
        sam_checkpoint=[str(checkpoint), checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns],
        locate_checkpoint=args.locate_checkpoint, tokens=args.locate_max_new_tokens,
        locate_config=Path(args.locate_config).read_text(), version=1), sort_keys=True).encode()).hexdigest()


def recognize(args, paths, frames, candidates, sku, raw, out):
    """Load models in sequence; commit each completed image's actual model evidence."""
    cfg = raw['pipeline']['locate_driven_sam']
    cache = out/'cache/instances'
    cache.mkdir(parents=True, exist_ok=True)
    signature = model_signature(args, raw)
    stamps = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    evidence, todo = {}, []
    threshold = raw['side_face']['min_sam_coverage']
    for p in paths:
        name = str(p)
        meta = cache/(p.stem+'.json')
        if args.reuse_locate_cache and meta.exists() and meta.with_suffix('.npz').exists():
            row = json.loads(meta.read_text())
            if row.get('signature') == signature and row.get('stat') == stamps[name]:
                with np.load(meta.with_suffix('.npz')) as data:
                    masks = [(data[f'm{i}'].astype(bool), r) for i, r in enumerate(row['masks'])]
                evidence[name] = dict(detections=row['detections'], masks=masks)
                continue
        todo.append(p)
    args.evidence_cache_hits = len(evidence)
    if not todo:
        print('[MODELS] all LocateAnything + SAM evidence reused', flush=True)
        return evidence

    # The native runtime already halves batches on OOM, within the process cap.
    with torch.inference_mode():
        detections = base.run_locate(args, todo, frames, sku['classes'], raw, out)
    build, Processor = base.load_sam_image_tools(args.project_root)
    model = build(checkpoint_path=base.resolve_sam_checkpoint(args.sam_checkpoint), load_from_HF=False,
        device='cuda', enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    processor = Processor(model, resolution=args.sam_resolution or cfg['resolution'],
                          device='cuda', confidence_threshold=cfg['confidence_threshold'])
    try:
        for index, p in enumerate(todo, 1):
            name = str(p)
            frame = frames[name]
            semantic = base.semantic_package_masks(processor, frame, cfg)
            masks = [(m, dict(sam_score=s, source='whole_image_text')) for m, s in semantic.get(LABEL, [])]
            masks += [(m, dict(sam_score=s, source=key, exclude=True)) for key, rows in semantic.items()
                      if key.startswith('_exclude_') for m, s in rows]
            # A localized query is paid only where the shared encoder pass left a gap.
            requests = [dict(quad_box(c['quad'], frame.shape), quad=c['quad']) for c in candidates[name]]
            requests += [d for d in detections[name] if carton_appearance(frame, d, raw) and d['y2']-d['y1'] > 35 and (d['x2']-d['x1'])/(d['y2']-d['y1']) < 2.0]
            for d in requests:
                q = d.get('quad', [[d['x1'], d['y1']], [d['x2'], d['y1']],
                                    [d['x2'], d['y2']], [d['x1'], d['y2']]])
                if any(side_mask_coverage(q, m) >= threshold for m, r in masks if not r.get('exclude')):
                    continue
                mask, score, attempts = base.segment_proposal(processor, frame, d, cfg)
                if mask is not None and float(score or 0) >= cfg['min_accept_score']:
                    masks.append((mask, dict(sam_score=float(score), source='locate_or_side_box_crop', attempts=attempts)))
            evidence[name] = dict(detections=detections[name], masks=masks)
            temp = cache/(p.stem+'.npz.tmp')
            with temp.open('wb') as f:
                np.savez_compressed(f, **{f'm{i}': m for i, (m, _) in enumerate(masks)})
            meta_path = cache/(p.stem+'.json')
            meta_path.unlink(missing_ok=True)
            temp.replace(meta_path.with_suffix('.npz'))
            base.atomic_json(meta_path, dict(signature=signature, stat=stamps[name],
                detections=detections[name], masks=[r for _, r in masks]))
            print(f'[SAM] {index}/{len(todo)} {p.name}: proposals={len(candidates[name])} masks={len(masks)}', flush=True)
    finally:
        del processor, model
        gc.collect()
        torch.cuda.empty_cache()
    return evidence


def confirm_candidates(args, paths, frames, candidates, evidence, sku, raw, out):
    jobs=[]
    for p in paths:
        name=str(p);frame=frames[name]
        excluded=[m for m,r in evidence[name]['masks'] if r.get('exclude')]
        for c in candidates[name]:
            q=c['quad']
            if any(side_mask_coverage(q,m)>.55 for m in excluded):continue
            if any(side_box_coverage(q,d)>.72 and carton_appearance(frame,d,raw) for d in evidence[name]['detections']):continue
            # More context above/below, little horizontal room for adjacent boxes.
            crop=base.shared.expand_xyxy(quad_box(q,frame.shape),frame.shape[1],frame.shape[0],.20)
            jobs.append((name,crop,frame[crop['y1']:crop['y2'],crop['x1']:crop['x2']]))
    if not jobs:return
    print(f'[LOCATE-ROI] {len(jobs)} missing identity checks',flush=True)
    worker_type=base.load_locate_worker(args.xany_server_root,args.locate_config)
    worker=worker_type(args.locate_checkpoint,device='cuda',dtype='bfloat16',attn='sdpa',
        vision_attn='sdpa',scheduler='pipeline',group_size=0,max_new_tokens=192,temperature=0)
    try:
        with torch.inference_mode():
            for start in range(0,len(jobs),args.batch_size):
                batch=jobs[start:start+args.batch_size]
                outputs=base.shared.locate_multiclass_batch(worker,[j[2] for j in batch],sku['classes'])
                for (name,crop,_),rows in zip(batch,outputs):
                    for d in rows:
                        for axis in ('x','y'):
                            for end in ('1','2'):d[axis+end]+=crop[axis+'1']
                        d['locate_source']='narrow_side_roi'
                    # Keep complete boxes; near-identical fragments must not suppress them.
                    evidence[name]['detections'].extend(rows)
                    meta=out/'cache/instances'/(Path(name).stem+'.json')
                    saved=json.loads(meta.read_text());saved['detections']=evidence[name]['detections']
                    base.atomic_json(meta,saved)
        repairs=[]
        for name,crop,_ in jobs:
            for c in candidates[name]:
                q=c['quad']
                if side_box_coverage(q,crop)<.5:continue
                if any(side_box_coverage(q,d)>.72 and carton_appearance(frames[name],d,raw) for d in evidence[name]['detections']):continue
                wide=base.shared.expand_xyxy(quad_box(q,frames[name].shape),frames[name].shape[1],frames[name].shape[0],.8)
                repairs.append((name,wide,frames[name][wide['y1']:wide['y2'],wide['x1']:wide['x2']]))
        if repairs:
            print(f'[LOCATE-WIDE] {len(repairs)} context queries',flush=True)
            for start in range(0,len(repairs),args.batch_size):
                batch=repairs[start:start+args.batch_size]
                with torch.inference_mode():outputs=base.shared.locate_multiclass_batch(worker,[j[2] for j in batch],sku['classes'])
                for (name,crop,_),rows in zip(batch,outputs):
                    for d in rows:
                        for axis in ('x','y'):
                            for end in ('1','2'):d[axis+end]+=crop[axis+'1']
                        d['locate_source']='narrow_side_wide_roi'
                    evidence[name]['detections'].extend(rows)
                    meta=out/'cache/instances'/(Path(name).stem+'.json');saved=json.loads(meta.read_text())
                    saved['detections']=evidence[name]['detections'];base.atomic_json(meta,saved)

    finally:
        base.release_locate_worker(worker);del worker
        gc.collect();torch.cuda.empty_cache()


def export_yolo(out, records):
    root = out/'yolo_pose'
    for sub in ('images', 'labels'):
        (root/sub).mkdir(parents=True, exist_ok=True)
    for r in records:
        p = Path(r['image'])
        target = root/'images'/p.name
        if not target.exists():
            os.link(out/'dataset'/p.name, target)
        dims = np.float32([r['width'], r['height']])
        lines = []
        for obj in r['objects']:
            q = np.float32(obj['quad'])
            lo, hi = q.min(axis=0), q.max(axis=0)
            values = list(np.r_[(lo+hi)/2/dims, (hi-lo)/dims])
            for pt in q[[0, 3, 1, 2]]/dims:
                values.extend([*pt, 2])
            lines.append('0 '+' '.join(f'{v:.8f}' for v in values))
        (root/'labels'/(p.stem+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''))
    for name, rows in [('all', records), ('accepted', [r for r in records if not r['review_reasons']]),
                        ('needs_review', [r for r in records if r['review_reasons']])]:
        (root/(name+'.txt')).write_text(''.join(str((root/'images'/r['image']).resolve())+'\n' for r in rows))
    (root/'data.yaml').write_text(f'path: {root.resolve()}\ntrain: accepted.txt\nval: accepted.txt\n'
        'names: {0: qdi}\nkpt_shape: [4, 3]\nflip_idx: [2, 3, 0, 1]\n'
        'kpt_names:\n  0: [top-left, bottom-left, top-right, bottom-right]\n'
        '# Split train/val by capture sequence before training.\n')


def export(args, paths, frames, candidates, evidence, sku, raw, out):
    records = []
    threshold = raw['side_face']['min_sam_coverage']
    for p in paths:
        frame = frames[str(p)]
        h, w = frame.shape[:2]
        e = evidence[str(p)]
        r = dict(image=p.name, width=w, height=h, objects=[], review_reasons=[], rejected=[])
        shapes, objects = [], []
        ids, sam_ids = np.zeros((h, w), np.uint16), np.zeros((h, w), np.uint16)
        positive = [(m, row) for m, row in e['masks'] if not row.get('exclude')]
        excluded = [m for m, row in e['masks'] if row.get('exclude')]
        screen_envelopes = screen_hulls(e['masks'])
        detections = [d for d in e['detections'] if carton_appearance(frame, d, raw)]
        matched_masks = []
        for candidate in candidates[str(p)]:
            q = np.float32(candidate['quad'])
            if (any(side_mask_coverage(q, m) > .55 for m in excluded) or
                    any(side_mask_coverage(q, m) > .85 for m in screen_envelopes)):
                r['rejected'].append(dict(candidate, reason='displayed_inside_monitor'))
                continue
            verified = any(side_box_coverage(q, d) >= .72 for d in detections)
            supports = sorted([(side_mask_coverage(q, m), m, row) for m, row in positive],
                              key=lambda x: (x[0], x[2]['sam_score']), reverse=True)
            if not verified or not supports or supports[0][0] < threshold:
                r['review_reasons'].append(dict(reason='missing_model_support', quad=q.tolist(),
                    locate_verified=verified, sam_side_coverage=supports[0][0] if supports else 0))
                continue
            coverage, sam_mask, row = supports[0]
            q,snapped=snap_observed_boundary(frame,q,sam_mask)
            candidate=dict(candidate,quad=q.tolist(),silhouette_edges=snapped)
            coverage=side_mask_coverage(q,sam_mask)
            matched_masks.append(sam_mask)
            gid = len(objects)+1
            mask = polygon_mask(frame.shape, q)
            points = {f'{LABEL} {name}': pt.tolist() for name, pt in zip(base.POSE_KEYPOINT_NAMES, q[[0, 3, 1, 2]])}
            # Rotation remains auxiliary; the four point shapes retain perspective.
            rotation = base.mask_to_rotation_box(mask)
            shapes.append(base.make_xany_rotation_shape(LABEL, rotation, gid, score=row['sam_score']))
            shapes.extend(base.make_xany_point_shape(name, pt, gid, score=row['sam_score']) for name, pt in points.items())
            ids[mask], sam_ids[sam_mask] = gid, gid
            objects.append(dict(label=LABEL, keypoints=points, mask=mask, color_bgr=[30, 230, 245]))
            r['objects'].append(dict(candidate, group_id=gid, label=LABEL, keypoints=points,
                locate_verified=verified, sam_side_coverage=coverage, **row))
        # Every independently detected carton should have an observed side.
        for d in detections:
            if d['y2']-d['y1'] < 35 or (d['x2']-d['x1'])/(d['y2']-d['y1']) > 2.0:
                r['rejected'].append(dict(reason='non_carton_shape',box=d));continue
            if any(mask_box_fraction(m,d)>.78 for m in screen_envelopes):
                r['rejected'].append(dict(reason='displayed_inside_monitor_envelope',box=d));continue
            if not any(mask_box_fraction(m,d)>.65 and row['source']=='whole_image_text' for m,row in positive):
                r['rejected'].append(dict(reason='no_independent_package_mask',box=d));continue
            if any(mask_box_fraction(m, d) > .6 for m in excluded):
                r['rejected'].append(dict(reason='displayed_inside_monitor', box=d))
                continue
            if not any(side_box_coverage(o['quad'], d) > .5 for o in r['objects']):
                if any(mask_box_fraction(m, d) > .6 or is_short_fragment(m, d) for m in matched_masks):
                    r['rejected'].append(dict(reason='partial_detection_of_matched_carton', box=d))
                elif any(mask_box_fraction(m, d) > .55 for m in excluded):
                    r['rejected'].append(dict(reason='sam_screen_distractor', box=d))
                else:
                    r['review_reasons'].append(dict(reason='detected_carton_without_side', box=d))
        for sam_mask,row in positive:
            if row['source']!='whole_image_text' or row['sam_score']<.75:continue
            yy,xx=np.where(sam_mask)
            if len(yy)<550:continue
            d=dict(x1=int(xx.min()),y1=int(yy.min()),x2=int(xx.max())+1,y2=int(yy.max())+1)
            if d['y2']-d['y1']<65 or not .06<(d['x2']-d['x1'])/(d['y2']-d['y1'])<1.4:continue
            if any(mask_box_fraction(m,d)>.78 for m in screen_envelopes):continue
            if any(side_mask_coverage(o['quad'],sam_mask)>.85 for o in r['objects']):continue
            # SAM can return just the broad face of a carton whose narrow
            # side already has independent mask support from another query.
            if any(side_box_coverage(o['quad'],d)>.72 for o in r['objects']):continue
            if not carton_appearance(frame,d,raw):continue
            if any(issue.get('reason')=='sam_carton_without_side' and
                   base.bbox_iou(issue['box'],d)>.8 for issue in r['review_reasons']):continue
            r['review_reasons'].append(dict(reason='sam_carton_without_side',box=d))
        if not objects:
            r['review_reasons'].append(dict(reason='no_supported_small_side'))
        shutil.copy2(p, out/'dataset'/p.name)
        target = out/'dataset'/(p.stem+'.json')
        base.write_xanylabeling_json(str(target), p.name, w, h, shapes, sku['name'], annotation_mode='mixed_pose_obb')
        annotation = json.loads(target.read_text())
        annotation.setdefault('flags', {})['needs_review'] = bool(r['review_reasons'])
        annotation['description'] = 'Qdi specified brown small side; perspective TL/BL/TR/BR; LocateAnything-3B + SAM3.'
        base.atomic_json(target, annotation)
        cv2.imwrite(str(out/'masks'/(p.stem+'.png')), ids)
        cv2.imwrite(str(out/'sam_masks'/(p.stem+'.png')), sam_ids)
        if not args.no_preview:
            preview = base.preview_image(frame, objects)
            for issue in r['review_reasons']:
                if 'quad' in issue:
                    cv2.polylines(preview, [np.int32(issue['quad'])], True, (0, 0, 255), 2)
                elif 'box' in issue:
                    d = issue['box']
                    cv2.rectangle(preview, (d['x1'], d['y1']), (d['x2'], d['y2']), (0, 0, 255), 2)
            cv2.imwrite(str(out/'preview'/(p.stem+'.jpg')), preview, [cv2.IMWRITE_JPEG_QUALITY, 96])
        base.atomic_json(out/'audit'/(p.stem+'.json'), r)
        records.append(r)
        print(f'[POSE] {p.name} sides={len(objects)} review={len(r["review_reasons"])}', flush=True)
    export_yolo(out, records)
    return records


def main():
    args = base.parse_args(default_input_dir='/home/yhn/Desktop/data_sku/image/qdi',
        default_output_dir='/home/yhn/Desktop/data_sku/qdi_side_pose_auto',
        default_config=ROOT/'configs/sku/qdi/side_pose.yaml', default_batch_size=8, description=__doc__)
    started = time.perf_counter()
    raw = base.shared.load_raw_yaml(args.sku_config)
    sku = base.load_sku_config(args.sku_config)
    if [c['label'] for c in sku['classes']] != [LABEL]:
        raise ValueError('This script requires the single qdi class')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.set_num_threads(min(args.threads, int(raw['performance']['torch_threads'])))
    torch.set_num_interop_threads(min(args.threads, 4))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    budget = float(raw['performance']['max_vram_gib']) * 1024**3
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1., budget / total))
    print(f'[GPU] process allocator cap={budget/1024**3:.1f} GiB, free={free/1024**3:.1f} GiB', flush=True)
    paths = base.shared.list_images(args.input_dir, args.recursive)
    if args.sample_size:
        if args.sample_size > len(paths):
            raise ValueError('sample-size exceeds input image count')
        paths = sorted(random.Random(args.seed).sample(paths, args.sample_size))
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError('No input images, or duplicate image stems')
    source, out = Path(args.input_dir).resolve(), Path(args.output_dir).resolve()
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('Use an output directory separate from the original images')
    manifest = dict(seed=args.seed if args.sample_size else None, images=[str(p.resolve()) for p in paths])
    old_manifest = out/'sample_manifest.json'
    if old_manifest.exists() and json.loads(old_manifest.read_text())['images'] != manifest['images']:
        raise ValueError('Output belongs to a different image selection; choose another output directory')
    if not args.force and (out/'summary.json').exists() and all((out/'dataset'/(p.stem+'.json')).exists() and (out/'audit'/(p.stem+'.json')).exists() and (out/'yolo_pose/labels'/(p.stem+'.txt')).exists() for p in paths):
        print('[DONE] Existing completed annotations preserved; use --force to re-export.',flush=True)
        return
    for sub in ('dataset', 'preview', 'masks', 'sam_masks', 'audit', 'cache', 'locate_debug'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    base.atomic_json(out/'sample_manifest.json', manifest)
    shutil.copy2(args.sku_config, out/'sku_config.yaml')
    workers = min(args.threads, int(raw['performance']['cpu_workers']))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        decoded = list(pool.map(lambda p: cv2.imread(str(p)), paths))
    if any(im is None for im in decoded):
        raise ValueError('Unreadable image')
    frames = dict(zip(map(str, paths), decoded))
    matcher = QdiSideMatcher(ROOT/raw['side_face']['references'], raw['side_face'])
    def geometry(p):
        return matcher.detect(frames[str(p)], image_hash(p))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        candidates = dict(zip(map(str, paths), pool.map(geometry, paths)))
    base.atomic_json(out/'cache/geometry_initial.json',candidates)
    geometry_seconds = time.perf_counter()-started
    print(f'[SIDE] {sum(map(len, candidates.values()))} side proposals, {geometry_seconds:.1f}s', flush=True)
    evidence = recognize(args, paths, frames, candidates, sku, raw, out)
    for item in evidence.values():
        item['masks'] = [(close_screen_border_notches(m), dict(row, border_notches_filled=True))
                         if row.get('exclude') else (m, row) for m, row in item['masks']]
    recognized_at=time.perf_counter()
    def complete_geometry(p):
        return all_candidates(matcher,frames[str(p)],image_hash(p),evidence[str(p)],candidates[str(p)])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        candidates=dict(zip(map(str,paths),pool.map(complete_geometry,paths)))
    completed_geometry_at=time.perf_counter()
    geometry_seconds += completed_geometry_at-recognized_at
    confirm_candidates(args,paths,frames,candidates,evidence,sku,raw,out)
    model_end = time.perf_counter()
    records = export(args, paths, frames, candidates, evidence, sku, raw, out)
    summary = dict(images=len(paths), instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records), review_images=[r['image'] for r in records if r['review_reasons']],
        seconds=round(time.perf_counter()-started, 2), geometry_seconds=round(geometry_seconds, 2),
        model_seconds=round(model_end-started-geometry_seconds, 2), export_seconds=round(time.perf_counter()-model_end, 2),
        peak_gpu_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3, 2),
        peak_gpu_reserved_gib=round(torch.cuda.max_memory_reserved()/1024**3, 2),
        allocator_cap_gib=budget/1024**3, evidence_cache_hits=args.evidence_cache_hits,
        locate_batch_size=args.batch_size, locate_effective_batch_limit=getattr(args, 'locate_effective_batch_limit', None),
        locate_oom_retries=getattr(args, 'locate_oom_retries', 0),
        policy='one specified Qdi brown small side per visible carton; TL/BL/TR/BR',
        calibration_sources_excluded=raw['side_face']['exclude_reference_source'],
        corner_accuracy_certified=False)
    base.atomic_json(out/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
