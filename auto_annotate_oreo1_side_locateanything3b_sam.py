#!/usr/bin/env python3
"""Oreo1: LocateAnything-3B + SAM3 instance validation + side-plane pose."""
from pathlib import Path
import gc
import hashlib
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import auto_annotate_3sku_pose_add_locateanything3b_sam as base
from video_obb_pipeline.oreo_side import SideMatcher, polygon_mask

cv2, np, torch = base.cv2, base.np, base.torch
ROOT = Path(__file__).resolve().parent
LABEL = 'oreo_box'


def side_box(row):
    q = np.asarray(row['quad'])
    return dict(label=LABEL, x1=int(np.floor(q[:, 0].min())), y1=int(np.floor(q[:, 1].min())),
                x2=int(np.ceil(q[:, 0].max()))+1, y2=int(np.ceil(q[:, 1].max()))+1)


def detection_overlap(row, det):
    q = np.float32(row['quad'])
    rect = np.float32([[det['x1'], det['y1']], [det['x2'], det['y1']],
                      [det['x2'], det['y2']], [det['x1'], det['y2']]])
    area, _ = cv2.intersectConvexConvex(q, rect)
    return area/max(1, cv2.contourArea(q))


def verify_missing_sides(args, paths, frames, candidates, detections, classes, out):
    """A missed instance gets its own LocateAnything query, in a batch."""
    jobs = []
    for p in paths:
        for row in candidates[str(p)]:
            matching = [d for d in detections[str(p)] if detection_overlap(row, d) >= .65]
            row['locate_verified'] = bool(matching)
            if matching:
                continue
            det = side_box(row)
            crop = base.shared.expand_xyxy(det, frames[str(p)].shape[1], frames[str(p)].shape[0], .65)
            im = frames[str(p)][crop['y1']:crop['y2'], crop['x1']:crop['x2']]
            jobs.append((str(p), row, crop, im))
    if not jobs:
        return
    cache_path = out/'cache/side_locate_verification.json'
    cache = json.loads(cache_path.read_text()) if args.reuse_locate_cache and cache_path.exists() else {}
    todo = []
    for name, row, crop, im in jobs:
        key = hashlib.sha256(json.dumps([name, Path(name).stat().st_mtime_ns, crop,
            args.locate_checkpoint, args.locate_max_new_tokens, classes], sort_keys=True).encode()).hexdigest()
        if key in cache:
            row['locate_verified'] = cache[key]
        else:
            todo.append((key, name, row, crop, im))
    if todo:
        worker_type = base.load_locate_worker(args.xany_server_root, args.locate_config)
        worker = worker_type(args.locate_checkpoint, device='cuda', dtype='bfloat16', attn='sdpa',
            vision_attn='sdpa', scheduler='pipeline', group_size=0,
            max_new_tokens=args.locate_max_new_tokens, temperature=0)
        try:
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start:start+args.batch_size]
                outputs = base.shared.locate_multiclass_batch(worker, [j[4] for j in batch], classes)
                for (key, name, row, crop, _), ds in zip(batch, outputs):
                    for d in ds:
                        for axis in ('x', 'y'):
                            for end in ('1', '2'):
                                d[axis+end] += crop[axis+'1']
                    row['locate_verified'] = any(detection_overlap(row, d) >= .55 for d in ds)
                    cache[key] = row['locate_verified']
        finally:
            base.release_locate_worker(worker)
            del worker
            gc.collect()
        base.atomic_json(cache_path, cache)


def export_yolo(out, records):
    root = out/'yolo_pose'
    (root/'images').mkdir(parents=True, exist_ok=True)
    (root/'labels').mkdir(parents=True, exist_ok=True)
    names = []
    for record in records:
        name = record['image']
        source = out/'dataset'/name
        target = root/'images'/name
        if not target.exists():
            os.link(source, target)
        h, w = record['height'], record['width']
        lines = []
        for obj in record['objects']:
            q = np.asarray(obj['quad'])
            lo, hi = q.min(axis=0), q.max(axis=0)
            xywh = np.r_[(lo+hi)/2/[w, h], (hi-lo)/[w, h]]
            points = q[[0, 3, 1, 2]]/[w, h]
            values = list(xywh)
            for pt in points:
                values.extend([*pt, 2])
            lines.append('0 '+' '.join(f'{x:.8f}' for x in values))
        (root/'labels'/(Path(name).stem+'.txt')).write_text('\n'.join(lines)+'\n')
        names.append('images/'+name)
    # All images are annotated; supply an explicit list without inventing a
    # validation benchmark from highly correlated neighbouring captures.
    (root/'all.txt').write_text('\n'.join(names)+'\n')
    (root/'data.yaml').write_text(f'path: {root.resolve()}\ntrain: all.txt\nval: all.txt\n'
        'names: {0: oreo_box}\nkpt_shape: [4, 3]\nflip_idx: [2, 3, 0, 1]\n'
        'kpt_names:\n  0: [top-left, bottom-left, top-right, bottom-right]\n'
        '# train/val currently refer to the complete annotation set; split before training.\n')


def main():
    args = base.parse_args(default_input_dir='/home/yhn/Desktop/data_sku/oreo1',
        default_output_dir='/home/yhn/Desktop/data_sku/oreo1_side_pose_auto',
        default_config=ROOT/'configs/sku/oreo1/side_pose.yaml', default_batch_size=16,
        description=__doc__)
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    free_memory, _ = torch.cuda.mem_get_info()
    if free_memory < 10*1024**3:
        raise RuntimeError(f'At least 10 GiB free GPU memory is required; currently {free_memory/1024**3:.2f} GiB. '
                           'Release other GPU workloads before running. Existing outputs are preserved.')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(8, args.threads))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    sku = base.load_sku_config(args.sku_config)
    raw = base.shared.load_raw_yaml(args.sku_config)
    if len(sku['classes']) != 1 or sku['classes'][0]['label'] != LABEL:
        raise ValueError('This entry requires only pose-enabled oreo_box')
    paths = base.shared.list_images(args.input_dir, args.recursive)
    if args.sample_size:
        paths = sorted(random.Random(args.seed).sample(paths, args.sample_size))
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError('Duplicate image stems')
    out = Path(args.output_dir).resolve()
    source = Path(args.input_dir).resolve()
    if out == source or source in out.parents:
        raise ValueError('Output must be outside the original source directory')
    for sub in ('dataset', 'preview', 'masks', 'sam_masks', 'audit', 'cache', 'locate_debug'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    base.atomic_json(out/'sample_manifest.json', dict(seed=args.seed if args.sample_size else None,
        image_count=len(paths), images=[str(p.resolve()) for p in paths]))
    shutil.copy2(args.sku_config, out/'sku_config.yaml')
    pending = [p for p in paths if args.force or not (out/'dataset'/(p.stem+'.json')).exists()]
    if not pending:
        print(f'[DONE] {len(paths)} images already annotated: {out}', flush=True)
        return
    with ThreadPoolExecutor(max_workers=min(16, args.threads)) as pool:
        decoded = list(pool.map(lambda p: cv2.imread(str(p)), pending))
    frames = dict(zip(map(str, pending), decoded))
    if any(im is None for im in decoded):
        raise ValueError('Unreadable source image')
    side_cfg = raw['side_face']
    matcher = SideMatcher(ROOT/side_cfg['references'], side_cfg)
    print(f'[START] images={len(pending)} threads={args.threads} batch={args.batch_size}', flush=True)
    # CPU plane matching runs in parallel; the shared GPU detector is batched.
    with ThreadPoolExecutor(max_workers=min(12, args.threads)) as pool:
        candidates = dict(zip(map(str, pending), pool.map(matcher.detect, decoded)))
    feature_seconds = time.perf_counter()-started
    print(f'[SIDE] {sum(map(len,candidates.values()))} candidates in {feature_seconds:.2f}s', flush=True)
    with torch.inference_mode():
        detections = base.run_locate(args, pending, frames, sku['classes'], raw, out)
        verify_missing_sides(args, pending, frames, candidates, detections, sku['classes'], out)
    locate_seconds = time.perf_counter()-started-feature_seconds
    build, Processor = base.load_sam_image_tools(args.project_root)
    sam_cfg = raw['pipeline']['locate_driven_sam']
    model = build(checkpoint_path=base.resolve_sam_checkpoint(args.sam_checkpoint), load_from_HF=False,
        device='cuda', enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    processor = Processor(model, resolution=args.sam_resolution or sam_cfg.get('resolution', 1008),
        device='cuda', confidence_threshold=sam_cfg.get('confidence_threshold', .14))
    for index, p in enumerate(pending, 1):
        frame = frames[str(p)]
        h, w = frame.shape[:2]
        record = dict(image=p.name, width=w, height=h, objects=[], rejected=[], review_reasons=[])
        shapes, objects = [], []
        ids = np.zeros((h, w), np.uint16)
        sam_ids = np.zeros_like(ids)
        exclusions = base.semantic_package_masks(processor, frame, sam_cfg)
        screen_masks = [mask for rows in exclusions.values() for mask, _ in rows]
        for row in candidates[str(p)]:
            if not row['locate_verified']:
                record['rejected'].append(dict(reason='locate_not_verified', side=row))
                record['review_reasons'].append('side texture found but LocateAnything did not verify')
                continue
            q = np.float32(row['quad'])
            mask = polygon_mask(frame.shape, q)
            if any(np.count_nonzero(mask & screen)/mask.sum() > .75 for screen in screen_masks):
                record['rejected'].append(dict(reason='depicted_on_screen', side=row))
                continue
            det = side_box(row)
            sam_mask, score, attempts = base.segment_proposal(processor, frame, det, sam_cfg)
            coverage = 0.
            if sam_mask is not None:
                near = cv2.dilate(sam_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                coverage = np.count_nonzero(mask & near)/mask.sum()
            if score is None or score < sam_cfg.get('min_accept_score', .45) or coverage < side_cfg.get('min_sam_coverage', .82):
                record['rejected'].append(dict(reason='sam_side_not_supported', sam_score=score,
                                              coverage=coverage, side=row))
                record['review_reasons'].append('side plane lacks sufficient SAM instance support')
                continue
            rotation = base.mask_to_rotation_box(mask)
            gid = len(objects)+1
            points = {f'{LABEL} {name}': pt.tolist() for name, pt in zip(base.POSE_KEYPOINT_NAMES, q[[0, 3, 1, 2]])}
            shapes.append(base.make_xany_rotation_shape(LABEL, rotation, gid, score=score))
            for name, point in points.items():
                shapes.append(base.make_xany_point_shape(name, point, gid, score=score))
            ids[mask] = gid
            sam_ids[sam_mask] = gid
            objects.append(dict(label=LABEL, keypoints=points, mask=mask, color_bgr=[50, 220, 70]))
            record['objects'].append(dict(row, group_id=gid, label=LABEL, keypoints=points,
                sam_score=float(score), sam_side_coverage=coverage, sam_attempts=attempts))
        if not objects:
            record['review_reasons'].append('no supported side instance')
        shutil.copy2(p, out/'dataset'/p.name)
        json_path = out/'dataset'/(p.stem+'.json')
        base.write_xanylabeling_json(str(json_path), p.name, w, h, shapes, sku['name'], annotation_mode='mixed_pose_obb')
        data = json.loads(json_path.read_text())
        data['description'] = ('Oreo narrow printed SIDE panel only; LocateAnything-3B + SAM3; '
            'pose corners follow the perspective side plane, TL/BL/TR/BR; OBB encloses this side panel.')
        base.atomic_json(json_path, data)
        cv2.imwrite(str(out/'masks'/(p.stem+'.png')), ids)
        cv2.imwrite(str(out/'sam_masks'/(p.stem+'.png')), sam_ids)
        if not args.no_preview:
            cv2.imwrite(str(out/'preview'/(p.stem+'.jpg')), base.preview_image(frame, objects),
                        [cv2.IMWRITE_JPEG_QUALITY, 94])
        base.atomic_json(out/'audit'/(p.stem+'.json'), record)
        print(f'[IMAGE] {index}/{len(pending)} {p.name} sides={len(objects)} review={record["review_reasons"]}', flush=True)
    records = [json.loads((out/'audit'/(p.stem+'.json')).read_text()) for p in paths]
    export_yolo(out, records)
    elapsed = time.perf_counter()-started
    summary = dict(input_dir=str(source), output_dir=str(out), images=len(paths),
        objects=sum(len(r['objects']) for r in records), pose_points=4*sum(len(r['objects']) for r in records),
        review_images=[r['image'] for r in records if r['review_reasons']],
        counts={r['image']: len(r['objects']) for r in records}, seconds=round(elapsed, 2),
        seconds_per_processed_image=round(elapsed/len(pending), 2), feature_seconds=round(feature_seconds, 2),
        locate_seconds=round(locate_seconds, 2), batch_size=args.batch_size, threads=args.threads,
        face='narrow_printed_side_only', keypoint_order=list(base.POSE_KEYPOINT_NAMES))
    base.atomic_json(out/'summary.json', summary)
    print('[DONE] '+json.dumps({k:v for k,v in summary.items() if k!='counts'}), flush=True)


if __name__ == '__main__':
    main()
