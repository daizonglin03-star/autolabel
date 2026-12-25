"""Recognize the friends lettering panel and fit its four physical edges.

The reference assets describe a package face, not particular input frames.
Inference excludes references from the same source image. LocateAnything
confirms identity; real SAM masks support visible instance membership.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import time

import cv2
import numpy as np

from .oreo_side import gray, polygon_mask, polygon_overlap

CANON = np.float32([[0,0],[279,0],[279,199],[0,199]])


def valid_quad(q, shape):
    q=np.float32(q);h,w=shape[:2]
    if not np.isfinite(q).all() or not cv2.isContourConvex(q) or cv2.contourArea(q)<550:
        return False
    if (q<1).any() or (q[:,0]>w-2).any() or (q[:,1]>h-2).any():
        return False
    edges=np.roll(q,-1,axis=0)-q
    widths=np.linalg.norm(edges[[0,2]],axis=1);heights=np.linalg.norm(edges[[1,3]],axis=1)
    return (min(widths)>25 and min(heights)>18 and .25<widths.mean()/heights.mean()<3.2
        and .50<widths[0]/widths[1]<2 and .50<heights[0]/heights[1]<2
        and edges[0,0]>0 and edges[1,1]>0 and edges[2,0]<0 and edges[3,1]<0
        and -np.dot(edges[0],edges[2])/np.prod(widths)>.75
        and -np.dot(edges[1],edges[3])/np.prod(heights)>.75)


def refine_edges(frame,quad):
    q=np.float32(quad)
    side=min(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1))
    radius=min(9.,max(2.5,side*.045))
    im=cv2.GaussianBlur(frame.astype(np.float32),(3,3),.65)
    shifts=np.linspace(-radius,radius,17,dtype=np.float32)
    a,b=np.meshgrid(shifts,shifts);ends=np.stack([a.ravel(),b.ravel()],axis=1)
    t=np.linspace(.07,.93,96,dtype=np.float32)
    lines,offsets=[],[]
    for p0,p1 in zip(q,np.roll(q,-1,axis=0)):
        v=p1-p0;n=np.array([-v[1],v[0]])/np.linalg.norm(v)
        delta=ends[:,:1]*(1-t)+ends[:,1:]*t
        pos=p0[None,None]+t[None,:,None]*v+delta[:,:,None]*n
        samples=[]
        for d in (-1.5,1.5):
            xy=pos+d*n
            samples.append(cv2.remap(im,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),
                cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
        response=np.linalg.norm(samples[1]-samples[0],axis=2)
        score=np.sort(response,axis=1)[:,:77].mean(axis=1)-2*np.mean((ends/radius)**2,axis=1)
        idx=int(np.argmax(score));zero=int(np.argmin(np.sum(ends**2,axis=1)))
        shift=ends[idx] if score[idx]>score[zero]+1.5 else np.zeros(2)
        offsets.append(shift.tolist())
        lines.append(np.cross([*(p0+shift[0]*n),1],[*(p1+shift[1]*n),1]))
    corners=[]
    for i in range(4):
        pt=np.cross(lines[i-1],lines[i])
        if abs(pt[2])<1e-7:return q,[]
        corners.append(pt[:2]/pt[2])
    refined=np.float32(corners)
    if not valid_quad(refined,frame.shape) or np.linalg.norm(refined-q,axis=1).max()>2*radius:
        return q,[]
    return refined,offsets


def texture(patch):
    a=cv2.resize(gray(patch),(140,100))[5:-5,6:-6].astype(np.float32)
    a-=cv2.GaussianBlur(a,(0,0),5)
    return a/max(1.,np.linalg.norm(a))


def box_coverage(q,d):
    rect=np.float32([[d['x1'],d['y1']],[d['x2'],d['y1']],[d['x2'],d['y2']],[d['x1'],d['y2']]])
    area,_=cv2.intersectConvexConvex(np.float32(q),rect)
    return float(area)/max(1.,cv2.contourArea(np.float32(q)))


def mask_coverage(q,m,tolerance=1):
    if tolerance:m=cv2.dilate(m.astype(np.uint8),np.ones((2*tolerance+1,)*2,np.uint8)).astype(bool)
    pm=polygon_mask(m.shape,q)
    return float(np.count_nonzero(pm & m))/max(1,pm.sum())


def snap_silhouette(frame,seed,mask):
    """Fit observed side/bottom silhouette lines without changing the face's top crease."""
    q=np.float32(seed)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    points=max(contours,key=cv2.contourArea)[:,0].astype(np.float32)
    side=min(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1))
    radius=max(4.,min(18.,side*.16))
    lines=[];snapped=[]
    for edge,(a,b) in enumerate(zip(q,np.roll(q,-1,axis=0))):
        v=b-a;length=np.linalg.norm(v);direction=v/length
        along=(points-a)@direction/length
        normal=np.float32([-direction[1],direction[0]])
        distance=np.abs((points-a)@normal)
        selected=points[(along>.08)&(along<.92)&(distance<radius)]
        if edge==0 or len(selected)<max(8,length*.35):
            lines.append(np.cross([*a,1],[*b,1]));continue
        # Only a line actually spanning most of this face edge is evidence.
        if np.ptp((selected-a)@direction)<length*.60:
            lines.append(np.cross([*a,1],[*b,1]));continue
        vx,vy,x,y=cv2.fitLine(selected,cv2.DIST_HUBER,0,.01,.01).ravel()
        if abs(np.dot([vx,vy],direction))<.96:
            lines.append(np.cross([*a,1],[*b,1]));continue
        line=np.float32([-vy,vx,vy*x-vx*y])
        if np.median(np.abs(np.c_[selected,np.ones(len(selected))]@line))>1.5:
            lines.append(np.cross([*a,1],[*b,1]));continue
        lines.append(line);snapped.append(edge)
    result=[]
    for i in range(4):
        point=np.cross(lines[i-1],lines[i])
        if abs(point[2])<1e-7:return q,[]
        result.append(point[:2]/point[2])
    result=np.float32(result)
    if not valid_quad(result,frame.shape) or np.linalg.norm(result-q,axis=1).max()>radius*1.6:
        return q,[]
    return result,snapped


def refine_top_crease(frame,quad,mask,red_fold=False):
    """For a visible broad cover, find the red small-face/cover crease itself."""
    q=np.float32(quad);ys=np.where(mask)[0]
    height=np.mean(np.linalg.norm(q[[3,2]]-q[[0,1]],axis=1))
    if np.ptp(ys)<height*1.35:return q,None
    if red_fold and np.ptp(ys)<height*1.65:return q,None
    a,b=q[:2];v=b-a;normal=np.float32([-v[1],v[0]])/np.linalg.norm(v)
    if normal[1]<0:normal=-normal
    radius=height*.35 if red_fold else max(5.,min(22.,height*.30))
    shifts=np.linspace(-radius,radius,61 if red_fold else 25,dtype=np.float32)
    if red_fold:normal=np.float32([0,1])
    aa,bb=np.meshgrid(shifts,shifts);ends=np.stack([aa.ravel(),bb.ravel()],axis=1)
    t=np.linspace(.04,.96,120,dtype=np.float32)
    pos=a[None,None]+t[None,:,None]*v+(ends[:,:1]*(1-t)+ends[:,1:]*t)[:,:,None]*normal
    im=cv2.GaussianBlur(frame.astype(np.float32),(3,3),.7);samples=[]
    for distance in ((-3.0,3.0) if red_fold else (-2.0,2.0)):
        xy=pos+distance*normal
        samples.append(cv2.remap(im,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),cv2.INTER_LINEAR))
    response=np.linalg.norm(samples[1]-samples[0],axis=2)
    red=lambda x:x[:,:,2]-np.maximum(x[:,:,0],x[:,:,1])
    transition=np.maximum(0.,red(samples[1])-red(samples[0]))
    if red_fold:
        above,below=map(red,samples)
        response=np.clip(above-below,0,70)*((above>30)&(below>25))
        rank=np.sort(response,axis=1)[:,24:102].mean(axis=1)-.015*np.mean(ends**2,axis=1)/height
        rank-=np.abs((b[1]+ends[:,1]-a[1]-ends[:,0])-(q[2,1]-q[3,1]))*.05
    else:
        rank=np.minimum(response,100).mean(axis=1)+.70*transition.mean(axis=1)-2*np.mean((ends/radius)**2,axis=1)
    idx=int(np.argmax(rank));zero=int(np.argmin(np.sum(ends**2,axis=1)))
    if rank[idx]<rank[zero]+3:return q,None
    shift=ends[idx];top=np.cross([*(a+shift[0]*normal),1],[*(b+shift[1]*normal),1])
    result=q.copy()
    for corner,edge in [(0,(q[0],q[3])),(1,(q[1],q[2]))]:
        pt=np.cross(top,np.cross([*edge[0],1],[*edge[1],1]))
        result[corner]=pt[:2]/pt[2]
    if not valid_quad(result,frame.shape):return q,None
    return result,shift.tolist()


class FriendsPanelMatcher:
    def __init__(self,path,config):
        self.config=config;self.refs=[]
        path=Path(path)
        for row in json.loads(path.read_text()):
            im=cv2.imread(str(path.parent/row['image']));q=np.float32(row['quad'])
            H=cv2.getPerspectiveTransform(q,CANON)
            canonical=cv2.warpPerspective(im,H,(280,200))
            # Retain native photographed texture, including low-pass variants.
            for scale in (1.,.6,1.6):
                scaled=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                mask=cv2.erode(polygon_mask(scaled.shape,q*scale).astype(np.uint8),np.ones((5,5),np.uint8))*255
                kp,desc=self.sift().detectAndCompute(gray(scaled),mask)
                if desc is None or len(kp)<7:continue
                pts=cv2.perspectiveTransform(np.float32([p.pt for p in kp])[:,None]/scale,H)[:,0]
                self.refs.append(dict(row,points=pts,descriptors=desc,texture=texture(canonical),scale=scale))
                if config.get('allow_upside_down',False):
                    self.refs.append(dict(row,name=row['name']+'_180',
                        points=np.float32([279,199])-pts,descriptors=desc,
                        texture=texture(cv2.rotate(canonical,cv2.ROTATE_180)),scale=scale))
        self.canonical_refs=[]
        for row in json.loads(path.read_text()):
            im=cv2.imread(str(path.parent/row['image']))
            canonical=cv2.warpPerspective(im,cv2.getPerspectiveTransform(np.float32(row['quad']),CANON),(280,200))
            for upside_down in ((False,True) if config.get('allow_upside_down') else (False,)):
                patch=cv2.rotate(canonical,cv2.ROTATE_180) if upside_down else canonical
                self.canonical_refs.append((row,gray(patch).astype(np.float32)/255,texture(patch)))

    def repair_skewed_cover(self,frame,quad,mask,source_hash):
        """Register the printed panel when a text homography skews its upper edge."""
        q=np.float32(quad)
        height=np.mean(np.linalg.norm(q[[3,2]]-q[[0,1]],axis=1))
        top=q[1]-q[0];bottom=q[2]-q[3]
        if np.ptp(np.where(mask)[0])<height*1.35 or abs(top[1]/top[0]-bottom[1]/bottom[0])<.12:
            return q,None
        H=cv2.getPerspectiveTransform(CANON,q)
        patch=cv2.warpPerspective(frame,np.linalg.inv(H),(280,200));t=texture(patch)
        candidates=[]
        for ref,reference,ref_texture in self.canonical_refs:
            if source_hash==ref['source_sha256'] or np.sum(t*ref_texture)<.18:continue
            try:
                score,warp=cv2.findTransformECC(reference,gray(patch).astype(np.float32)/255,
                    np.eye(3,dtype=np.float32),cv2.MOTION_HOMOGRAPHY,
                    (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,120,1e-5),None,5)
            except cv2.error:continue
            fitted=cv2.perspectiveTransform(CANON[:,None],H@warp)[:,0]
            if score>.80 and valid_quad(fitted,frame.shape) and np.linalg.norm(fitted-q,axis=1).max()<max(25,height*.4):
                candidates.append((score,fitted))
        if not candidates:return q,None
        score,q=max(candidates,key=lambda r:r[0])
        return q,float(score)

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=7000,contrastThreshold=.009,edgeThreshold=18)

    def detect(self,frame,source_hash=None):
        from auto_annotate_haoliyou_side_locateanything3b_sam import red_regions
        refs=[r for r in self.refs if source_hash!=r['source_sha256']]
        proposals=[]
        for det in red_regions(frame):
            x1=max(0,det['x1']-14);y1=max(0,det['y1']-14)
            x2=min(frame.shape[1],det['x2']+14);y2=min(frame.shape[0],det['y2']+14)
            patch=frame[y1:y2,x1:x2]
            scale=min(3.,max(1.,220/patch.shape[0]))
            im=cv2.resize(patch,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            kp,desc=self.sift().detectAndCompute(gray(im),None)
            if desc is None:continue
            dst_points=np.float32([k.pt for k in kp])/scale+[x1,y1]
            for ref in refs:
                pairs=cv2.BFMatcher().knnMatch(desc,ref['descriptors'],k=2)
                matches=[a for a,b in pairs if a.distance<self.config['ratio']*b.distance]
                src=np.float32([ref['points'][m.trainIdx] for m in matches])
                dst=np.float32([dst_points[m.queryIdx] for m in matches])
                for _ in range(12):
                    if len(src)<self.config['min_inliers']:break
                    H,inliers=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,2.,maxIters=4000,confidence=.999)
                    if H is None or inliers.sum()<self.config['min_inliers']:break
                    ok=inliers.ravel().astype(bool)
                    q=cv2.perspectiveTransform(CANON[:,None],H)[:,0]
                    coverage=np.ptp(src[ok],axis=0)/[279,199]
                    accepted=valid_quad(q,frame.shape) and (coverage>[.40,.30]).all()
                    if accepted:
                        canonical=cv2.warpPerspective(frame,cv2.getPerspectiveTransform(q,CANON),(280,200))
                        t=texture(canonical);score=max(float(np.sum(t*r['texture'])) for r in refs)
                        errors=np.linalg.norm(cv2.perspectiveTransform(src[ok,None],H)[:,0]-dst[ok],axis=1)
                        accepted=score>=self.config['min_texture_score'] and np.median(errors)<self.config['max_reprojection_error']
                    remove=ok.copy()
                    if accepted:
                        proposals.append(dict(quad=q.tolist(),inliers=int(ok.sum()),coverage=coverage.tolist(),
                            texture_score=score,reprojection_error=float(np.median(errors)),
                            reference=ref['name'],reference_source=ref['source']))
                        for i,pt in enumerate(dst):
                            if cv2.pointPolygonTest(q,tuple(map(float,pt)),True)>-4:remove[i]=True
                    src,dst=src[~remove],dst[~remove]
        groups=[]
        for row in sorted(proposals,key=lambda r:r['inliers']*r['texture_score']**2,reverse=True):
            group=next((g for g in groups if polygon_overlap(row['quad'],g[0]['quad'])>.45),None)
            if group is None:groups.append([row])
            else:group.append(row)
        result=[]
        for group in groups:
            top=group[0];qs=np.float32([r['quad'] for r in group]);seed=np.float32(top['quad'])
            distances=np.linalg.norm(qs-seed,axis=2).max(axis=1)
            chosen=distances<max(6.,.06*np.sqrt(cv2.contourArea(seed)))
            weights=np.float32([r['inliers']*r['texture_score']**2 for r in group])[chosen]
            q=np.average(qs[chosen],axis=0,weights=weights).astype(np.float32)
            refined,offsets=refine_edges(frame,q)
            result.append(dict(top,quad=refined.tolist(),matched_quad=q.tolist(),
                edge_offsets=offsets,reference_consensus=int(chosen.sum())))
        return sorted(result,key=lambda r:np.mean(r['quad'],axis=0)[0])

    def physical_instances(self,frame,evidence,require_locate=True):
        excluded=[m for m,row in evidence['masks'] if row.get('exclude')]
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        red=((hsv[:,:,0]<13)|(hsv[:,:,0]>169))&(hsv[:,:,1]>70)&(hsv[:,:,2]>35)
        rows=[]
        for mask,row in evidence['masks']:
            if row.get('exclude') or mask.sum()<550 or row['sam_score']<.65:continue
            if red[mask].mean()<.30:continue
            if any(np.count_nonzero(mask & ex)/mask.sum()>.55 for ex in excluded):continue
            if require_locate and not any(mask[d['y1']:d['y2'],d['x1']:d['x2']].sum()/mask.sum()>.65 for d in evidence['detections']):continue
            n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
            if n<2:continue
            main=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);mask=labels==main
            y,x=np.where(mask)
            if min(np.ptp(x),np.ptp(y))<20:continue
            rows.append((mask,dict(row,box=dict(x1=int(x.min()),y1=int(y.min()),x2=int(x.max())+1,y2=int(y.max())+1))))
        # Fragments contained in an independently segmented complete carton are not instances.
        complete=[]
        for mask,row in sorted(rows,key=lambda r:r[0].sum(),reverse=True):
            if any(np.count_nonzero(mask & old)/mask.sum()>.92 and mask.sum()<old.sum()*.84 for old,_ in complete):continue
            complete.append((mask,row))
        kept=[]
        for mask,row in sorted(complete,key=lambda r:r[1]['sam_score'],reverse=True):
            if any(np.count_nonzero(mask & old)/max(1,min(mask.sum(),old.sum()))>.78 for old,_ in kept):continue
            kept.append((mask,row))
        return sorted(kept,key=lambda r:r[1]['box']['x1'])

    def mask_proposals(self,frame,mask,source_hash=None):
        """Sweep face boundaries within one real SAM silhouette.

        The upper/lower edges come from the observed silhouette; texture selects
        the interval belonging to the friends panel, excluding barcode faces.
        This constrains the otherwise ill-conditioned text-only homography of
        a distant carton. It cannot introduce an extra physical instance.
        """
        refs=[r for r in self.refs if source_hash!=r['source_sha256'] and r['scale']==1.]
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        hull=cv2.convexHull(max(contours,key=cv2.contourArea))[:,0].astype(float)
        yy,xx=np.where(mask);lo,hi=xx.min(),xx.max()
        if hi-lo<27:return []
        width=hi-lo+1
        xs=np.arange(lo,hi+1,dtype=float)
        top=np.array([np.where(mask[:,int(x)])[0].min() for x in xs],float)
        bottom=np.array([np.where(mask[:,int(x)])[0].max() for x in xs],float)
        cuts=np.unique(np.r_[lo,hi,np.linspace(lo,hi,25),hull[:,0]])
        candidates=[]
        # Matrix-fit each span; trimming end pixels excludes rounded cardboard corners.
        min_span=self.config.get('min_silhouette_span_fraction',.34)
        for left in cuts[cuts<lo+width*(1-min_span)]:
            for right in cuts[cuts>lo+width*min_span]:
                if right-left<max(27,width*min_span):continue
                inside=(xs>left+2)&(xs<right-2)
                if inside.sum()<12:continue
                xt=xs[inside];yt=top[inside];yb=bottom[inside]
                at=np.polyfit(xt,yt,1);ab=np.polyfit(xt,yb,1)
                # Reject spans crossing the slope change between two carton faces.
                residual=max(np.percentile(np.abs(np.polyval(at,xt)-yt),85),np.percentile(np.abs(np.polyval(ab,xt)-yb),85))
                if residual>max(2.0,np.ptp(yy)*.035):continue
                q=np.float32([[left,np.polyval(at,left)],[right,np.polyval(at,right)],
                    [right,np.polyval(ab,right)],[left,np.polyval(ab,left)]])
                if not valid_quad(q,frame.shape):continue
                patch=cv2.warpPerspective(frame,cv2.getPerspectiveTransform(q,CANON),(280,200))
                t=texture(patch)
                scores=[float(np.sum(t*r['texture'])) for r in refs]
                best=int(np.argmax(scores));score=scores[best]
                if score<self.config['min_texture_score']:continue
                candidates.append(dict(quad=q.tolist(),texture_score=score,reference=refs[best]['name'],
                    reference_source=refs[best]['source'],method='sam_silhouette_texture_sweep',
                    silhouette_line_residual=float(residual)))
        return sorted(candidates,key=lambda r:r['texture_score'],reverse=True)[:3]


def export_yolo(out,records):
    root=out/'yolo_pose'
    for sub in ('images','labels'):(root/sub).mkdir(parents=True,exist_ok=True)
    for r in records:
        p=Path(r['image']);target=root/'images'/p.name
        if not target.exists():os.link(out/'dataset'/p.name,target)
        dims=np.float32([r['width'],r['height']]);lines=[]
        for obj in r['objects']:
            q=np.float32(obj['quad']);lo,hi=q.min(axis=0),q.max(axis=0)
            values=list(np.r_[(lo+hi)/2/dims,(hi-lo)/dims])
            for pt in q[[0,3,1,2]]/dims:values.extend([*pt,2])
            lines.append('0 '+' '.join(f'{v:.8f}' for v in values))
        (root/'labels'/(p.stem+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''))
    for name,rows in [('all',records),('accepted',[r for r in records if not r['review_reasons']]),
                      ('needs_review',[r for r in records if r['review_reasons']])]:
        (root/(name+'.txt')).write_text(''.join(str((root/'images'/r['image']).resolve())+'\n' for r in rows))
    (root/'data.yaml').write_text(f'path: {root.resolve()}\ntrain: accepted.txt\nval: accepted.txt\n'
        'names: {0: haoliyou}\nkpt_shape: [4, 3]\nflip_idx: [2, 3, 0, 1]\n'
        'kpt_names:\n  0: [top-left, bottom-left, top-right, bottom-right]\n'
        '# Split train/val by capture sequence before training.\n')


def export_dataset(args,paths,frames,evidence,sku,raw,out,started):
    import auto_annotate_3sku_pose_add_locateanything3b_sam as base
    matcher=FriendsPanelMatcher(Path(__file__).resolve().parents[1]/raw['side_face']['references'],raw['side_face'])
    def job(p):
        if str(p) not in {str(v) for v in args.pending_images}:return None
        frame=frames[str(p)];source_hash=hashlib.sha256(p.read_bytes()).hexdigest()
        cached=getattr(args,'panel_proposals',{})
        sift=cached[str(p)] if str(p) in cached else matcher.detect(frame,source_hash)
        instances=matcher.physical_instances(frame,evidence[str(p)])
        rows=[];issues=[]
        for index,(mask,e) in enumerate(instances):
            mask_props=matcher.mask_proposals(frame,mask,source_hash)
            matching=[r for r in sift if mask_coverage(r['quad'],mask)>.78]
            # A small silhouette constrains the distant lettering homography.
            # Near views and overhead views retain the complete perspective fit.
            if mask_props and (e['box']['y2']-e['box']['y1']<115 or not matching):
                row=mask_props[0]
            elif matching:
                row=max(matching,key=lambda r:r['inliers']*r['texture_score']**2)
                row=dict(row,method='texture_homography')
            else:
                issues.append(dict(reason='friends_face_not_reliably_observed',box=e['box'],instance_index=index));continue
            seed,registration=matcher.repair_skewed_cover(frame,row['quad'],mask,source_hash) if raw['side_face'].get('red_fold_refinement') else (row['quad'],None)
            q,offsets=refine_edges(frame,seed)
            q,snapped=snap_silhouette(frame,q,mask)
            q,top_crease=refine_top_crease(frame,q,mask,raw['side_face'].get('red_fold_refinement',False))
            row=dict(row,quad=q.tolist(),edge_offsets=offsets,silhouette_edges=snapped,
                top_crease_offsets=top_crease,photometric_registration=registration,instance_index=index,box=e['box'])
            rows.append((row,mask,e))
        return rows,instances,issues
    with ThreadPoolExecutor(max_workers=min(args.threads,raw['performance']['cpu_workers'])) as pool:
        candidates=list(pool.map(job,paths))
    records=[]
    for index,(p,result) in enumerate(zip(paths,candidates),1):
        if result is None:
            records.append(json.loads((out/'audit'/(p.stem+'.json')).read_text()));continue
        rows,instances,issues=result
        frame=frames[str(p)];h,w=frame.shape[:2];e=evidence[str(p)]
        r=dict(image=p.name,width=w,height=h,objects=[],review_reasons=issues,rejected=[],physical_candidate_count=len(instances))
        shapes,objects=[],[];ids=np.zeros((h,w),np.uint16);sam_ids=np.zeros_like(ids)
        excluded=[m for m,row in e['masks'] if row.get('exclude')]
        for candidate,instance_mask,instance_e in rows:
            q=np.float32(candidate['quad'])
            if any(mask_coverage(q,m,0)>.55 for m in excluded):
                r['rejected'].append(dict(candidate,reason='displayed_inside_monitor'));continue
            verified=any(box_coverage(q,d)>.72 for d in e['detections'])
            supports=[(mask_coverage(q,instance_mask),instance_mask,instance_e)]
            coverage=supports[0][0] if supports else 0.
            if not verified or coverage<raw['side_face']['min_sam_coverage']:
                r['review_reasons'].append(dict(reason='missing_model_support',quad=q.tolist(),
                    locate_verified=verified,sam_side_coverage=coverage));continue
            _,sam_mask,model_row=supports[0]
            gid=len(objects)+1;pm=polygon_mask(frame.shape,q)
            points={f'haoliyou {name}':pt.tolist() for name,pt in zip(base.POSE_KEYPOINT_NAMES,q[[0,3,1,2]])}
            shapes.append(base.make_xany_rotation_shape('haoliyou',base.mask_to_rotation_box(pm),gid,score=model_row['sam_score']))
            shapes.extend(base.make_xany_point_shape(name,pt,gid,score=model_row['sam_score']) for name,pt in points.items())
            ids[pm]=gid;sam_ids[sam_mask]=gid
            objects.append(dict(label='haoliyou',keypoints=points,mask=pm,color_bgr=[30,220,255]))
            r['objects'].append(dict(candidate,group_id=gid,label='haoliyou',keypoints=points,
                locate_verified=verified,sam_score=model_row['sam_score'],sam_source=model_row['source'],
                sam_side_coverage=coverage))
        if not r['objects']:r['review_reasons'].append(dict(reason='no_supported_friends_face'))
        shutil.copy2(p,out/'dataset'/p.name)
        target=out/'dataset'/(p.stem+'.json')
        base.write_xanylabeling_json(str(target),p.name,w,h,shapes,sku['name'],annotation_mode='mixed_pose_obb')
        annotation=json.loads(target.read_text());annotation.setdefault('flags',{})['needs_review']=bool(r['review_reasons'])
        annotation['description']='Only the 好丽友·好朋友 small face. Pose order TL/BL/TR/BR; LocateAnything-3B + SAM3.'
        base.atomic_json(target,annotation)
        cv2.imwrite(str(out/'masks'/(p.stem+'.png')),ids)
        cv2.imwrite(str(out/'sam_masks'/(p.stem+'.png')),sam_ids)
        if not args.no_preview:cv2.imwrite(str(out/'preview'/(p.stem+'.jpg')),base.preview_image(frame,objects),[cv2.IMWRITE_JPEG_QUALITY,97])
        base.atomic_json(out/'audit'/(p.stem+'.json'),r);records.append(r)
        print(f'[POSE] {index}/{len(paths)} {p.name} faces={len(objects)} review={len(r["review_reasons"])}',flush=True)
    export_yolo(out,records)
    base.atomic_json(out/'summary.json',dict(images=len(records),instances=sum(len(r['objects']) for r in records),
        points=4*sum(len(r['objects']) for r in records),seconds=round(time.perf_counter()-started,2),
        review_images=[r['image'] for r in records if r['review_reasons']],calibration_sources_excluded=True,
        annotation_policy='Only 好丽友·好朋友 small face; perspective TL/BL/TR/BR'))
