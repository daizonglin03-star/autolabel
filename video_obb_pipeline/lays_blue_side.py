"""Blue Lays narrow-side geometry using current-image texture and SAM evidence.

Reference source images are excluded from their own predictions. Pixel coordinates
are stored only in calibration assets, never in per-filename inference rules.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import time
import cv2
import numpy as np
from .oreo_side import CANON, gray, polygon_mask
from .lays_side import (feature_gray, normalized_body, correlation, valid_side_quad,
                        logo_descriptor, logo_compatible)


def complete_visible_side(frame, mask, quad, config):
    """Keep all four physical fold endpoints; SAM can only trim inward.

    An instance mask includes the front, back and sealed ends. Maximizing area
    inside that mask is therefore not a side-face objective. In particular,
    extending the two folds as infinite lines selects a triangular top seal.
    """
    seed=np.float32(quad)
    q=seed.copy()
    panel=polygon_mask(mask.shape,seed)
    supported=panel&mask
    height=float(np.linalg.norm(seed[[3,2]]-seed[[0,1]],axis=1).mean())
    limit=max(4.,height*float(config.get('max_inward_snap_fraction',.15)))
    h,w=mask.shape
    for index,pt in enumerate(seed):
        x,y=np.rint(pt).astype(int)
        if 0<=x<w and 0<=y<h and mask[y,x]:
            continue
        radius=int(np.ceil(limit))+2
        x0,x1=max(0,x-radius),min(w,x+radius+1)
        y0,y1=max(0,y-radius),min(h,y+radius+1)
        ys,xs=np.where(supported[y0:y1,x0:x1])
        if not len(xs):
            return seed,dict(status='finite_side_endpoint_outside_instance',corner=index)
        points=np.column_stack([xs+x0,ys+y0])
        distances=np.linalg.norm(points-pt,axis=1)
        nearest=int(np.argmin(distances))
        if distances[nearest]>limit:
            return seed,dict(status='finite_side_endpoint_outside_instance',corner=index)
        q[index]=points[nearest]
    if not valid_side_quad(q,frame.shape):
        # A nearly edge-on side can taper below the exporter's minimum width
        # at a sealed end. Search *inside* the finite panel for a supported
        # pair of endpoints; never widen it onto the adjacent printed face.
        ys,xs=np.where(supported)
        points=np.column_stack([xs,ys])
        choices=[]
        fractions=np.linspace(0,float(config.get('max_inward_snap_fraction',.15)),11)
        for top in fractions:
            for bottom in fractions:
                trial=seed.copy()
                trial[:2]=seed[:2]+top*(seed[[3,2]]-seed[:2])
                trial[2:]=seed[2:]+bottom*(seed[[1,0]]-seed[2:])
                for k,pt in enumerate(trial):
                    x,y=np.rint(pt).astype(int)
                    if 0<=x<w and 0<=y<h and supported[y,x]:
                        continue
                    if not len(points):break
                    trial[k]=points[np.argmin(np.sum((points-pt)**2,axis=1))]
                if (valid_side_quad(trial,frame.shape) and
                    np.linalg.norm(trial-seed,axis=1).max()<=limit):
                    choices.append((float(np.linalg.norm(trial-seed,axis=1).sum()),trial))
        if not choices:
            return seed,dict(status='finite_side_quad_invalid_after_clipping')
        q=min(choices,key=lambda r:r[0])[1]
    pm=polygon_mask(mask.shape,q)
    coverage=float((pm&mask).sum()/max(1,pm.sum()))
    return q,dict(status='finite_texture_side_folds',instance_coverage=coverage,
        geometry='four_transferred_fold_endpoints_with_inward_sam_clipping',
        max_endpoint_displacement=float(np.linalg.norm(q-seed,axis=1).max()),
        top_or_bottom_extrapolated=False)


class BlueBagSideMatcher:
    def __init__(self, reference_path, config):
        self.config=config
        self.refs=[]
        path=Path(reference_path)
        for row in json.loads(path.read_text()):
            if row.get('geometry_revision')!='finite_physical_side_folds_v2':
                raise ValueError('Blue side v2 requires the revised physical-fold references')
            im=cv2.imread(str(path.parent/row['image']))
            q=np.float32(row['quad'])
            H=cv2.getPerspectiveTransform(q,CANON)
            entry=dict(row,canonical=cv2.warpPerspective(im,H,(200,500)))
            if 'body_image' in row:
                body=cv2.imread(str(path.parent/row['body_image']))
                mask=cv2.imread(str(path.parent/row['body_mask']),0)>0
                normalized,nmask,M=normalized_body(body,mask)
                body_points=cv2.transform(np.float32(row['body_quad'])[:,None],M)[:,0]
                side=polygon_mask(nmask.shape,body_points)
                # A partly occluded reference side can lie outside the SAM
                # instance; keep its local texture but omit body transport.
                if (side&nmask).sum()/max(1,side.sum())>=.80:
                    entry.update(body=normalized,body_mask_array=nmask,
                        body_gray=feature_gray(normalized),
                        body_points=body_points,body_logo=logo_descriptor(normalized,nmask))
            if 'body' in entry:
                kp,desc=self.sift().detectAndCompute(entry['body_gray'],entry['body_mask_array'].astype(np.uint8)*255)
                entry.update(body_keypoints=np.float32([p.pt for p in kp]),body_desc=desc)
            self.refs.append(entry)

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=5000,contrastThreshold=.009,edgeThreshold=18)

    @staticmethod
    def texture_score(ref,frame,q):
        H=cv2.getPerspectiveTransform(np.float32(q),CANON)
        patch=cv2.warpPerspective(frame,H,(200,500))
        a=cv2.resize(gray(patch),(80,200))[8:-8,5:-5].astype(float)
        b=cv2.resize(gray(ref['canonical']),(80,200))[8:-8,5:-5].astype(float)
        a-=a.mean();b-=b.mean()
        return float(np.sum(a*b)/max(1,np.linalg.norm(a)*np.linalg.norm(b)))

    def detect(self,frame,instances,source_name=None,exclude_source=False):
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        blue=(hsv[:,:,0]>=85)&(hsv[:,:,0]<=115)&(hsv[:,:,1]>65)&(hsv[:,:,2]>35)
        eligible=[(m,r) for m,r in instances if blue[m].mean()>=.30 and
            np.ptp(np.where(m)[0])>=frame.shape[0]*self.config.get('min_body_height_fraction',.45)]
        rows=[]
        for index,(mask,evidence) in enumerate(eligible):
            target,tm,M=normalized_body(frame,mask)
            tg=feature_gray(target)
            target_logo=logo_descriptor(target,tm)
            kp,desc=self.sift().detectAndCompute(tg,tm.astype(np.uint8)*255)
            if desc is None:
                continue
            points=np.float32([p.pt for p in kp])
            options=[]
            for ref in self.refs:
                if 'body' not in ref or (exclude_source and ref['source_image']==source_name):
                    continue
                if not logo_compatible(target_logo,ref['body_logo']):
                    continue
                pairs=cv2.BFMatcher().knnMatch(ref['body_desc'],desc,k=2)
                good=[p[0] for p in pairs if len(p)==2 and p[0].distance<self.config.get('ratio',.78)*p[1].distance]
                if len(good)<self.config.get('min_inliers',10):
                    continue
                src=np.float32([ref['body_keypoints'][p.queryIdx] for p in good])
                dst=np.float32([points[p.trainIdx] for p in good])
                H,flags=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,3.,maxIters=2500,confidence=.999)
                if H is None or flags.sum()<self.config.get('min_inliers',10):
                    continue
                flags=flags.ravel().astype(bool)
                spread=np.ptp(src[flags],axis=0)/[256,640]
                if (spread<[.18,.45]).any():
                    continue
                # Normalization already aligns the physical bag. Reject
                # perspective extrapolation that moves a plane off that bag.
                anchors=np.float32([[40,80],[210,80],[210,560],[40,560]])
                moved=cv2.perspectiveTransform(anchors[:,None],H)[:,0]
                if (np.abs(moved-anchors)>[85,110]).any():
                    continue
                qnorm=cv2.perspectiveTransform(ref['body_points'][:,None],H)[:,0]
                q=cv2.transform(qnorm[:,None],cv2.invertAffineTransform(M))[:,0]
                if not valid_side_quad(q,frame.shape):
                    continue
                pm=polygon_mask(frame.shape,q)
                near=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
                coverage=float((pm&near).sum()/max(1,pm.sum()))
                if coverage<self.config.get('min_sam_coverage',.84):
                    continue
                # Evaluate the whole visible package, including logo and text.
                # A repeated potato printed on the broad face cannot by itself
                # choose the narrow panel or its corner locations.
                warped=cv2.warpPerspective(tg,np.linalg.inv(H),(256,640))
                wm=cv2.warpPerspective(tm.astype('uint8'),np.linalg.inv(H),(256,640))>0
                overlap=wm&ref['body_mask_array']
                appearance=correlation(cv2.GaussianBlur(warped,(5,5),0),
                    cv2.GaussianBlur(ref['body_gray'],(5,5),0),overlap)
                intersection=float(overlap.sum()/max(1,(wm|ref['body_mask_array']).sum()))
                initial=correlation(cv2.GaussianBlur(tg,(9,9),0),
                    cv2.GaussianBlur(ref['body_gray'],(9,9),0),tm&ref['body_mask_array'])
                error=float(np.median(np.linalg.norm(cv2.perspectiveTransform(src[flags,None],H)[:,0]-dst[flags],axis=1)))
                if (appearance<self.config.get('min_registered_correlation',.32) or intersection<.70
                    or error>self.config.get('max_reprojection_error',3.)):
                    continue
                quality=.70*appearance+.12*initial+.10*intersection+.08*min(1.,int(flags.sum())/60)
                options.append(dict(quad=q.tolist(),inliers=int(flags.sum()),coverage=spread.tolist(),
                    texture_score=self.texture_score(ref,frame,q),reprojection_error=error,
                    reference=ref['name'],reference_source=ref['source_image'],
                    sam_side_coverage=coverage,instance_index=index,geometry_source='whole_body_sift_side_transfer',
                    body_correlation=initial,registered_correlation=appearance,body_mask_iou=intersection,
                    geometry_quality=quality,**evidence))
            if not options:
                recovered=self.flow_recovery(frame,mask,index,evidence,target,tm,M,source_name,exclude_source)
                if recovered is None:
                    continue
                options=[recovered]
            row=max(options,key=lambda r:r['geometry_quality'])
            seed=np.float32(row['quad'])
            q,extent=complete_visible_side(frame,mask,seed,self.config.get('visible_extent',{}))
            pm=polygon_mask(frame.shape,q)
            near=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
            coverage=float((pm&near).sum()/max(1,pm.sum()))
            if coverage<self.config.get('min_sam_coverage',.84) or not valid_side_quad(q,frame.shape):
                q=seed
                coverage=row['sam_side_coverage']
            row.update(panel_seed_quad=seed.tolist(),quad=q.tolist(),visible_extent=extent,
                       sam_side_coverage=coverage,alternatives=[dict(reference=o['reference'],
                       quality=o['geometry_quality']) for o in sorted(options,key=lambda o:o['geometry_quality'],reverse=True)[:4]])
            rows.append(row)
        return rows,eligible

    def flow_recovery(self,frame,mask,index,evidence,target,tm,M,source_name,exclude_source):
        """Dense appearance registration for crumpled or weakly textured foil."""
        tg=feature_gray(target)
        target_logo=logo_descriptor(target,tm)
        ranked=[]
        for ref in self.refs:
            if 'body' not in ref or (exclude_source and ref['source_image']==source_name):
                continue
            if not logo_compatible(target_logo,ref['body_logo']):
                continue
            initial=correlation(cv2.GaussianBlur(tg,(9,9),0),
                cv2.GaussianBlur(ref['body_gray'],(9,9),0),tm&ref['body_mask_array'])
            if initial>=.20:
                ranked.append((initial,ref))
        outputs=[]
        xx,yy=np.meshgrid(np.arange(128,dtype=np.float32),np.arange(320,dtype=np.float32))
        tsmall=cv2.resize(tg,(128,320))
        near=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        for initial,ref in sorted(ranked,key=lambda x:x[0],reverse=True)[:16]:
            rsmall=cv2.resize(ref['body_gray'],(128,320))
            algorithm=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow=algorithm.calc(rsmall,tsmall,None)
            backward=algorithm.calc(tsmall,rsmall,None)
            reverse=cv2.remap(backward,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR)
            consistent=np.linalg.norm(flow+reverse,axis=2)<2.
            interior=cv2.resize(ref['body_mask_array'].astype('uint8'),(128,320))>0
            gradient=cv2.magnitude(cv2.Sobel(rsmall,cv2.CV_32F,1,0),cv2.Sobel(rsmall,cv2.CV_32F,0,1))
            reliable=consistent&interior&(gradient>20)&((np.indices((320,128)).sum(axis=0)%4)==0)
            src=np.column_stack([xx[reliable],yy[reliable]])
            if len(src)<40:
                continue
            dst=src+flow[reliable]
            H,flags=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,2.5,maxIters=1500)
            if H is None or flags.sum()<35 or flags.mean()<.35:
                continue
            qnorm=cv2.perspectiveTransform((ref['body_points']/2)[:,None],H)[:,0]*2
            if (np.abs(qnorm-ref['body_points'])>[65,110]).any():
                continue
            q=cv2.transform(qnorm[:,None],cv2.invertAffineTransform(M))[:,0]
            if not valid_side_quad(q,frame.shape):
                continue
            pm=polygon_mask(frame.shape,q);coverage=float((pm&near).sum()/max(1,pm.sum()))
            warped=cv2.remap(tsmall,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR)
            appearance=correlation(warped,rsmall,interior)
            if coverage<self.config.get('min_sam_coverage',.84) or appearance<.60:
                continue
            quality=.6*appearance+.4*initial
            outputs.append(dict(quad=q.tolist(),inliers=int(flags.sum()),coverage=[],
                texture_score=self.texture_score(ref,frame,q),reprojection_error=0.,
                reference=ref['name'],reference_source=ref['source_image'],
                sam_side_coverage=coverage,instance_index=index,geometry_source='whole_body_dense_flow_side_transfer',
                body_correlation=initial,registered_correlation=appearance,
                geometry_quality=quality,**evidence))
        return max(outputs,key=lambda r:r['geometry_quality']) if outputs else None


def export_yolo(out,records):
    root=out/'yolo_pose'
    for sub in ('images','labels'):
        (root/sub).mkdir(parents=True,exist_ok=True)
    for r in records:
        p=Path(r['image']);target=root/'images'/p.name
        if not target.exists():
            try:
                os.link(out/'dataset'/p.name,target)
            except OSError:
                shutil.copy2(out/'dataset'/p.name,target)
        lines=[]
        for obj in r['objects']:
            q=np.float32(obj['quad']);lo=q.min(axis=0);hi=q.max(axis=0)
            dims=np.float32([r['width'],r['height']])
            values=list(np.r_[(lo+hi)/2/dims,(hi-lo)/dims])
            for pt in q[[0,3,1,2]]/dims:
                values.extend([*pt,2])
            lines.append('0 '+' '.join(f'{v:.8f}' for v in values))
        (root/'labels'/(p.stem+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''))
    # Reviewed / uncertain lists keep incomplete labels out of training.
    for name,rows in [('all',records),('accepted',[r for r in records if not r['review_reasons']]),
                      ('needs_review',[r for r in records if r['review_reasons']])]:
        (root/(name+'.txt')).write_text(''.join(str((root/'images'/r['image']).resolve())+'\n' for r in rows))
    (root/'data.yaml').write_text(f'path: {root.resolve()}\ntrain: accepted.txt\nval: accepted.txt\n'
        'names: {0: lays_blue}\nkpt_shape: [4, 3]\nflip_idx: [2, 3, 0, 1]\n'
        'kpt_names:\n  0: [top-left, bottom-left, top-right, bottom-right]\n'
        '# Split train/val by capture sequence before training.\n')


def export_side_dataset(args,paths,frames,instances,sku,raw,out,started):
    import auto_annotate_3sku_pose_add_locateanything3b_sam as base
    config=raw['side_face']
    print('[SIDE-V2] finite side folds; no front/back or sealed-end expansion',flush=True)
    matcher=BlueBagSideMatcher(Path(__file__).resolve().parents[1]/config['references'],config)
    def job(p):
        return matcher.detect(frames[str(p)],instances[str(p)],p.name,
            exclude_source=bool(config.get('exclude_reference_source_on_review',True)))
    workers=int(raw.get('performance',{}).get('cpu_workers',24))
    with ThreadPoolExecutor(max_workers=min(workers,args.threads)) as pool:
        results=list(pool.map(job,paths))
    records=[]
    for index,(p,(candidates,eligible)) in enumerate(zip(paths,results),1):
        frame=frames[str(p)];h,w=frame.shape[:2]
        r=dict(image=p.name,width=w,height=h,objects=[],rejected=[],review_reasons=[],
               physical_candidate_count=len(eligible))
        shapes,objects=[],[]
        ids=np.zeros((h,w),np.uint16);sam_ids=np.zeros_like(ids)
        matched=set()
        for row in candidates:
            if not row['locate_verified']:
                r['rejected'].append(dict(reason='locate_not_verified',side=row))
                continue
            extent=row.get('visible_extent',{})
            if extent.get('status')!='finite_texture_side_folds':
                r['review_reasons'].append(dict(reason='visible_side_extent_uncertain',
                    instance_index=row['instance_index'],box=row['box'],details=extent))
            q=np.float32(row['quad']);mask=polygon_mask(frame.shape,q)
            rotation=base.mask_to_rotation_box(mask)
            gid=len(objects)+1
            points={f'lays_blue {name}':pt.tolist() for name,pt in zip(base.POSE_KEYPOINT_NAMES,q[[0,3,1,2]])}
            shapes.append(base.make_xany_rotation_shape('lays_blue',rotation,gid,score=row['sam_score']))
            for name,pt in points.items():
                shapes.append(base.make_xany_point_shape(name,pt,gid,score=row['sam_score']))
            ids[mask]=gid
            sam_ids[eligible[row['instance_index']][0]]=gid
            matched.add(row['instance_index'])
            objects.append(dict(label='lays_blue',keypoints=points,mask=mask,color_bgr=[20,230,245]))
            r['objects'].append(dict(row,group_id=gid,label='lays_blue',keypoints=points))
        for i,(m,evidence) in enumerate(eligible):
            if i not in matched:
                r['review_reasons'].append(dict(reason='side_not_reliably_observed',instance_index=i,
                    box=evidence['box'],locate_verified=evidence['locate_verified']))
        if not objects:
            r['review_reasons'].append(dict(reason='no_supported_narrow_side'))
        shutil.copy2(p,out/'dataset'/p.name)
        base.write_xanylabeling_json(str(out/'dataset'/(p.stem+'.json')),p.name,w,h,shapes,sku['name'],annotation_mode='mixed_pose_obb')
        annotation_path=out/'dataset'/(p.stem+'.json')
        annotation=json.loads(annotation_path.read_text())
        annotation.setdefault('flags',{})['needs_review']=bool(r['review_reasons'])
        annotation['description']='Blue Lays v2 finite narrow side folds; exclude front/back and sealed ends; perspective TL/BL/TR/BR; LocateAnything-3B + SAM3. '
        if r['review_reasons']:
            annotation['description']+='Incomplete side localization: inspect audit JSON and red preview boxes.'
        base.atomic_json(annotation_path,annotation)
        cv2.imwrite(str(out/'masks'/(p.stem+'.png')),ids)
        cv2.imwrite(str(out/'sam_masks'/(p.stem+'.png')),sam_ids)
        if not args.no_preview:
            preview=base.preview_image(frame,objects)
            for issue in r['review_reasons']:
                if 'box' in issue:
                    d=issue['box'];cv2.rectangle(preview,(d['x1'],d['y1']),(d['x2'],d['y2']),(30,40,240),2)
            cv2.imwrite(str(out/'preview'/(p.stem+'.jpg')),preview,[cv2.IMWRITE_JPEG_QUALITY,96])
        base.atomic_json(out/'audit'/(p.stem+'.json'),r)
        records.append(r)
        print(f'[POSE] {index}/{len(paths)} {p.name} sides={len(objects)} uncertain={len(r["review_reasons"])}',flush=True)
    export_yolo(out,records)
    summary=dict(images=len(records),instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records),
        review_images=[r['image'] for r in records if r['review_reasons']],
        seconds=round(time.perf_counter()-started,2),
        calibration_sources_excluded=bool(config.get('exclude_reference_source_on_review',True)),
        annotation_policy='v2 finite narrow side; exclude broad front/back and sealed ends; TL/BL/TR/BR',
        geometry_revision='finite_physical_side_folds_v2',
        corner_accuracy_certified=False,
        automatic_checks_are_not_visual_acceptance=True)
    base.atomic_json(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
