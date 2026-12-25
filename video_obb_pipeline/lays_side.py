"""Reference texture establishes a bag side; SAM validates physical membership.

The matched panel selects the face and inner fold; SAM supplies its visible
outer boundary and ends. A full-bag rectangle cannot substitute for a side.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import time

import cv2
import numpy as np

from .oreo_side import CANON, gray, polygon_mask, valid_quad, refine_edges


def feature_gray(image):
    h,w=image.shape[:2]
    return cv2.createCLAHE(2,(max(2,round(w/120)),max(2,round(h/90)))).apply(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))


def normalized_body(image,mask):
    # SAM may leave tiny disconnected islands on neighboring printed packs.
    # Reference and query masks must use the same physical-instance cleanup;
    # even a small distant island can tilt PCA and move transported corners.
    count,components,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if count>1:
        main=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        mask=(components==main).astype(np.uint8)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask,contours,-1,1,cv2.FILLED)
        mask=mask.astype(bool)
    ys,xs=np.where(mask)
    points=np.float32(np.stack([xs,ys],axis=1))
    center,axes=cv2.PCACompute(points,mean=None)
    v=axes[0]
    if v[1]<0:v=-v
    u=np.float32([v[1],-v[0]])
    uv=(points-center)@np.stack([u,v],axis=1)
    lo,hi=np.percentile(uv,[.2,99.8],axis=0)
    scale=np.float32([239,599])/(hi-lo)
    linear=np.stack([u*scale[0],v*scale[1]])
    offset=np.float32([8,20])-lo*scale-linear@center[0]
    M=np.column_stack([linear,offset]).astype(np.float32)
    im=cv2.warpAffine(image,M,(256,640))
    m=cv2.warpAffine(mask.astype(np.uint8),M,(256,640),flags=cv2.INTER_NEAREST).astype(bool)
    return im,m,M


def correlation(a,b,mask):
    if mask.sum()<100:
        return -1.
    a=a[mask].astype(float);b=b[mask].astype(float)
    a-=a.mean();b-=b.mean()
    return float(np.dot(a,b)/max(1,np.linalg.norm(a)*np.linalg.norm(b)))


def logo_descriptor(image,mask):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    b,g,r=cv2.split(image.astype(np.float32))
    red=(((hsv[:,:,0]<11)|(hsv[:,:,0]>170)) & (r>1.55*g) & (r>1.7*b) &
         (hsv[:,:,1]>100) & (hsv[:,:,2]>45) & mask).astype(np.uint8)
    # The hue / channel-ratio gate excludes orange and brown potato art.
    # Keep the complete large front logo so clipping cannot move its centroid
    # upward and make it resemble the small logo on the package back.
    red[round(image.shape[0]*.60):]=0
    # Bridge the white Lay's lettering inside the red mark before measuring
    # its location; separate printed characters are a weaker orientation cue.
    red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    _,labels,stats,centers=cv2.connectedComponentsWithStats(red,8)
    if len(stats)<2:
        return None
    i=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    if stats[i,cv2.CC_STAT_AREA]<mask.sum()*.0007:
        return None
    return np.r_[centers[i]/[image.shape[1],image.shape[0]],stats[i,cv2.CC_STAT_AREA]/mask.sum()]


def logo_compatible(a,b):
    if a is None or b is None:
        # Specular foil and partial visibility can erase the red component;
        # absence of that weak cue must not veto a strong bag alignment.
        return True
    return abs(a[0]-b[0])<.30


def back_layout(logo):
    return (logo is not None and .35<logo[0]<.98 and .08<logo[1]<.28)


def consensus_quad(rows, weight_key):
    """Use agreement across views to limit a single crumpled foil match."""
    rows=sorted(rows,key=lambda r:r[weight_key],reverse=True)[:8]
    quads=np.float32([r['quad'] for r in rows])
    center=np.median(quads,axis=0)
    distance=np.linalg.norm(quads-center,axis=2).mean(axis=1)
    width=np.mean(np.linalg.norm(center[[1,2]]-center[[0,3]],axis=1))
    good=distance<max(12,width*.35)
    good[np.argmin(distance)]=True
    weights=np.asarray([r[weight_key] for r in rows])[good]
    q=np.average(quads[good],axis=0,weights=weights).astype(np.float32)
    row=dict(rows[int(np.argmin(np.linalg.norm(quads-q,axis=2).mean(axis=1)))])
    row.update(quad=q.tolist(),consensus_references=[r['reference'] for r,g in zip(rows,good) if g],
        consensus_corner_spread=np.std(quads[good],axis=0).tolist())
    return row


def valid_side_quad(q, shape):
    q=np.float32(q)
    h,w=shape[:2]
    if not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return False
    if (q<1).any() or (q[:,0]>w-2).any() or (q[:,1]>h-2).any():
        return False
    edges=np.roll(q,-1,axis=0)-q
    widths=np.linalg.norm(edges[[0,2]],axis=1)
    heights=np.linalg.norm(edges[[1,3]],axis=1)
    return bool(cv2.contourArea(q)>1800 and widths.min()>12 and heights.min()>85 and
        .8<heights.mean()/widths.mean()<40 and edges[0,0]>0 and edges[2,0]<0 and
        edges[1,1]>0 and edges[3,1]<0)


def text_field_edge(image,mask):
    """Find aligned short text rows on the broad back for fold positioning."""
    b,g,r=cv2.split(image.astype('float32'))
    mark=((r>1.3*g)&(r>1.6*b)&mask).astype('uint8')
    mark[:340]=0;mark[530:]=0
    grouped=cv2.morphologyEx(mark,cv2.MORPH_CLOSE,np.ones((1,5),'uint8'))
    _,_,stats,_=cv2.connectedComponentsWithStats(grouped,8)
    boxes=np.asarray([st[:4] for st in stats[1:] if 2<=st[3]<=16 and
        10<=st[2]<=90 and st[2]/st[3]>1.4 and st[4]>10],dtype=float)
    if len(boxes)<3:
        return None
    groups=[]
    for box in boxes:
        near=boxes[(abs(boxes[:,0]-box[0])<9)&(abs(boxes[:,1]-box[1])<100)]
        if len(near)<3 or np.ptp(near[:,1])<20:
            continue
        if np.ptp(near[:,1])>95 or np.median(near[:,2])<15:
            continue
        score=len(near)*np.median(near[:,2])
        groups.append((score,near))
    if not groups:
        return None
    _,chosen=max(groups,key=lambda row:row[0])
    return dict(x=float(np.median(chosen[:,0])),y=float(np.median(chosen[:,1])),boxes=chosen.tolist())


def upper_chip_extent(image,mask,exterior_left):
    """Printed pale chips identify the wide part of this narrow side panel."""
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    pale=((hsv[:,:,1]<150)&(hsv[:,:,2]>70)&mask).astype(np.uint8)
    pale[:60]=0;pale[300:]=0
    pale=cv2.morphologyEx(pale,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(pale,8)
    choices=[]
    for st in stats[1:]:
        x,y,w,h,area=map(int,st)
        if area<2000 or not .45<w/h<2.2 or not 125<y+h/2<265:
            continue
        # The large white front logo can also be pale. Its position is on
        # the opposite face from an already recognized outer side edge.
        if (exterior_left and x+w/2>215) or (not exterior_left and x+w/2<128):
            continue
        choices.append((area,dict(left=x,right=x+w,center_y=y+h/2,width=w)))
    return max(choices,key=lambda row:row[0])[1] if choices else None


def complete_visible_side(frame, mask, quad, config):
    """Extend the recognized panel to the visible physical bag boundary.

    The texture match identifies the side and its inner fold. SAM supplies
    the exterior edge and the full visible extent, including tapered ends.
    """
    normalized,nm,M=normalized_body(frame,mask)
    local=cv2.transform(np.float32(quad)[:,None],M)[:,0]
    def edge_line(a,b):
        slope=(b[0]-a[0])/max(1.,b[1]-a[1])
        return np.float64([slope,a[0]-slope*a[1]])
    left=edge_line(local[0],local[3]);right=edge_line(local[1],local[2])
    ys=np.arange(100,550)
    valid=nm[ys].any(axis=1)
    ys=ys[valid]
    bounds=np.stack([np.argmax(nm[ys],axis=1),255-np.argmax(nm[ys,::-1],axis=1)],axis=1)
    left_gap=np.median(np.abs(np.polyval(left,ys)-bounds[:,0]))
    right_gap=np.median(np.abs(np.polyval(right,ys)-bounds[:,1]))
    exterior_left=left_gap<=right_gap
    logo=logo_descriptor(normalized,nm)
    panel_width=np.mean(np.linalg.norm(local[[1,2]]-local[[0,3]],axis=1))/239
    if logo is not None and panel_width>.5:
        if logo[0]>.72:
            exterior_left=True
        elif logo[0]<.28:
            exterior_left=False
    # Keep the inner fold from the side matcher. The exterior is sampled
    # directly from SAM at the new corners; a straight fitted silhouette can
    # otherwise stop early on a curved pouch and lose its lower half.
    margin=239*config.get('inner_margin_fraction',.035)
    if exterior_left:
        right[1]+=margin
    else:
        left[1]-=margin
    field=text_field_edge(normalized,nm) if exterior_left and back_layout(logo) else None
    if field is not None and field['x']>80:
        line=right
        desired=field['x']-config.get('back_text_fold_margin',10.)
        shift=desired-np.polyval(line,field['y'])
        if abs(shift)<75:
            right[1]+=shift
    artwork=upper_chip_extent(normalized,nm,exterior_left) if not back_layout(logo) else None
    if artwork is not None:
        v=artwork['center_y'];padding=artwork['width']*.18
        if exterior_left:
            right[1]+=max(0,artwork['right']+padding-np.polyval(right,v))
        else:
            left[1]+=min(0,artwork['left']-padding-np.polyval(left,v))
    all_rows=np.arange(20,620)
    visible=nm[all_rows].any(axis=1)
    outer_left=np.argmax(nm[all_rows],axis=1).astype(float)
    outer_right=(255-np.argmax(nm[all_rows,::-1],axis=1)).astype(float)
    inner=np.polyval(right if exterior_left else left,all_rows)
    widths=(np.minimum(inner,outer_right)-outer_left if exterior_left else
            outer_right-np.maximum(inner,outer_left))
    central=visible & (all_rows>140) & (all_rows<520) & (widths>0)
    if not central.any():
        return np.float32(quad),dict(status='insufficient_boundary_support')
    threshold=max(12.,np.median(widths[central])*config.get('end_width_fraction',.35))
    active=all_rows[visible & (widths>=threshold)]
    if len(active)<200:
        return np.float32(quad),dict(status='insufficient_boundary_support')
    top_offsets=local[:2,1]-local[:2,1].mean()
    bottom_offsets=local[[3,2],1]-local[[3,2],1].mean()
    def corner(v,is_left):
        v=float(np.clip(v,active[0],active[-1]))
        row=int(round(v))
        if not nm[row].any():
            row=int(active[np.argmin(np.abs(active-v))]);v=float(row)
        lo=float(np.argmax(nm[row]));hi=float(255-np.argmax(nm[row,::-1]))
        exterior=(is_left==exterior_left)
        u=(lo+1 if is_left else hi-1) if exterior else np.polyval(left if is_left else right,v)
        u=float(np.clip(u,lo+1,hi-1))
        return [u,v]
    panel=np.zeros_like(nm,dtype=np.uint8)
    for v,lo,hi,visible_row in zip(all_rows,outer_left,outer_right,visible):
        if not visible_row:
            continue
        if exterior_left:
            hi=min(hi,np.polyval(right,v))
        else:
            lo=max(lo,np.polyval(left,v))
        if hi>lo:
            panel[v,max(0,int(np.ceil(lo))):min(256,int(np.floor(hi))+1)]=1
    # A tapered seal tip is often much narrower than the face. Taking the
    # first/last mask pixel can shrink the quadrilateral so much that it
    # loses a large part of the side. Select the four supported corners that
    # cover the largest visible panel area, with a penalty for crossing it.
    upper=np.arange(active[0],min(active[0]+145,350),4)
    lower=np.arange(max(active[-1]-120,360),active[-1]+1,4)
    upper_points=np.float32([[corner(v+top_offsets[0],True),corner(v+top_offsets[1],False)] for v in upper])
    lower_points=np.float32([[corner(v+bottom_offsets[0],True),corner(v+bottom_offsets[1],False)] for v in lower])
    quads=np.float32([[*a,b[1],b[0]] for a in upper_points for b in lower_points])
    areas=np.abs(np.sum(quads[:,:,0]*np.roll(quads[:,:,1],-1,axis=1)-
                         quads[:,:,1]*np.roll(quads[:,:,0],-1,axis=1),axis=1))/2
    options=[]
    small_panel=cv2.resize(panel,(64,160),interpolation=cv2.INTER_AREA)>.4
    for k in np.argsort(areas)[::-1]:
        candidate=quads[k]
        if not cv2.isContourConvex(candidate):
            continue
        cm=polygon_mask(small_panel.shape,candidate/4)
        supported=int((cm&small_panel).sum())
        excess=int(cm.sum())-supported
        if supported/max(1,int(cm.sum()))<.85:
            continue
        options.append((supported-2*excess,candidate,supported))
    if not options:
        return np.float32(quad),dict(status='no_supported_maximum_coverage_quad')
    _,extended,_=max(options,key=lambda row:row[0])
    panel_covered=int((polygon_mask(nm.shape,extended)&panel.astype(bool)).sum())
    q=cv2.transform(extended[:,None],cv2.invertAffineTransform(M))[:,0]
    if not valid_side_quad(q,frame.shape):
        return np.float32(quad),dict(status='invalid_extended_quad')
    pm=polygon_mask(frame.shape,q)
    near_mask=cv2.dilate(mask.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    coverage=float((pm&near_mask).sum()/max(1,pm.sum()))
    if coverage<.84:
        return np.float32(quad),dict(status='extended_quad_outside_instance',coverage=coverage)
    return q,dict(status='extended_to_visible_contour',exterior='left' if exterior_left else 'right',
        instance_coverage=coverage,text_field=field,artwork=artwork,
        estimated_panel_coverage=float(panel_covered/max(1,panel.sum())),
        area_ratio=float(pm.sum()/max(1,polygon_mask(frame.shape,quad).sum())))


class BagSideMatcher:
    def __init__(self, reference_path, config):
        self.config=config
        self.refs=[]
        path=Path(reference_path)
        for row in json.loads(path.read_text()):
            im=cv2.imread(str(path.parent/row['image']))
            q=np.float32(row['quad'])
            H=cv2.getPerspectiveTransform(q,CANON)
            kp,desc=self.sift().detectAndCompute(feature_gray(im),polygon_mask(im.shape,q).astype(np.uint8)*255)
            if desc is None or len(kp)<8:
                raise ValueError(f'Insufficient side reference features: {row["name"]}')
            points=cv2.perspectiveTransform(np.float32([k.pt for k in kp])[:,None],H)[:,0]
            entry=dict(row,points=points,desc=desc,canonical=cv2.warpPerspective(im,H,(200,500)))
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
                        logo=logo_descriptor(normalized,nmask),body_points=body_points)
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
        import auto_annotate_3sku_pose_add_locateanything3b_sam as base
        # Model crop hypotheses can include unrelated bottles or carton art.
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        yellow=(hsv[:,:,0]>=13)&(hsv[:,:,0]<40)&(hsv[:,:,1]>55)&(hsv[:,:,2]>45)
        eligible=[(m,r) for m,r in instances if yellow[m].mean()>=.15 and
            np.ptp(np.where(m)[0])>=frame.shape[0]*self.config.get('min_body_height_fraction',.22)]
        body_geometry=[]
        for m,r in eligible:
            nim,nm,M=normalized_body(frame,m)
            body_geometry.append((back_layout(logo_descriptor(nim,nm)),M))
        region=np.zeros(frame.shape[:2],np.uint8)
        for m,r in eligible:
            region[m]=255
        region=cv2.dilate(region,np.ones((15,15),np.uint8))
        kp,desc=self.sift().detectAndCompute(feature_gray(frame),region)
        if desc is None:
            return [],eligible
        points=np.float32([k.pt for k in kp])
        proposals=[]
        for ref in self.refs:
            if exclude_source and ref['source_image']==source_name:
                continue
            matches=[]
            for instance_mask,evidence in eligible:
                xy=np.rint(points).astype(int)
                indices=np.where(instance_mask[xy[:,1],xy[:,0]])[0]
                if len(indices)<10:
                    continue
                pairs=cv2.BFMatcher().knnMatch(ref['desc'],desc[indices],k=2)
                matches.extend((pair[0].queryIdx,int(indices[pair[0].trainIdx])) for pair in pairs
                    if len(pair)==2 and pair[0].distance<self.config.get('ratio',.78)*pair[1].distance)
            if len(matches)<8:
                continue
            src=np.float32([ref['points'][a] for a,b in matches])
            dst=np.float32([points[b] for a,b in matches])
            for _ in range(12):
                if len(src)<self.config.get('min_inliers',12):
                    break
                H,flags=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,3.,maxIters=3000,confidence=.999)
                if H is None or flags.sum()<self.config.get('min_inliers',12):
                    break
                ok=flags.ravel().astype(bool)
                q=cv2.perspectiveTransform(CANON[:,None],H)[:,0]
                remove=ok.copy()
                if valid_quad(q,frame.shape):
                    mask=polygon_mask(frame.shape,q)
                    supported=[]
                    for i,(m,r) in enumerate(eligible):
                        near=cv2.dilate(m.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
                        coverage=np.count_nonzero(mask & near)/max(1,mask.sum())
                        supported.append((coverage,i,m,r))
                    support=max(supported,key=lambda x:x[0]) if supported else (0,)
                    spread=np.ptp(src[ok],axis=0)/[199,499]
                    texture=self.texture_score(ref,frame,q)
                    error=float(np.median(np.linalg.norm(cv2.perspectiveTransform(src[ok,None],H)[:,0]-dst[ok],axis=1)))
                    if (support[0]>=self.config.get('min_sam_coverage',.84) and
                        (spread>self.config.get('min_feature_spread',[.30,.48])).all() and
                        texture>=self.config.get('min_texture_score',.35) and
                        error<=self.config.get('max_reprojection_error',3.)):
                        coverage,i,m,r=support
                        is_back,M=body_geometry[i]
                        local=cv2.transform(q[:,None],M)[:,0]
                        face_width=np.mean(np.linalg.norm(local[[1,2]]-local[[0,3]],axis=1))/239
                        if is_back and face_width>.52:
                            src,dst=src[~remove],dst[~remove]
                            continue
                        proposals.append(dict(quad=q.tolist(),inliers=int(ok.sum()),
                            coverage=spread.tolist(),texture_score=texture,reprojection_error=error,
                            reference=ref['name'],reference_source=ref['source_image'],
                            sam_side_coverage=coverage,instance_index=i,**r))
                        xy=np.rint(dst).astype(int)
                        remove|=mask[xy[:,1],xy[:,0]]
                src,dst=src[~remove],dst[~remove]
        kept=[]
        for i in range(len(eligible)):
            rows=[dict(r,match_weight=r['inliers']**.5*max(.1,r['texture_score'])) for r in proposals if r['instance_index']==i]
            if not rows:
                continue
            row=consensus_quad(rows,'match_weight')
            q,offsets=refine_edges(frame,row['quad'])
            row.update(matched_quad=row['quad'],quad=q.tolist(),edge_offsets=offsets)
            kept.append(row)
        for i,(mask,evidence) in enumerate(eligible):
            if any(row['instance_index']==i for row in kept):
                continue
            recovered=self.transfer(frame,mask,i,evidence,source_name,exclude_source)
            if recovered is not None:
                kept.append(recovered)
        extent_config=self.config.get('visible_extent',{})
        if extent_config.get('enabled',True):
            for row in kept:
                mask=eligible[row['instance_index']][0]
                q,extent=complete_visible_side(frame,mask,row['quad'],extent_config)
                row.update(panel_seed_quad=row['quad'],quad=q.tolist(),visible_extent=extent)
                pm=polygon_mask(frame.shape,q)
                near=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
                row['sam_side_coverage']=float((pm&near).sum()/max(1,pm.sum()))
        return sorted(kept,key=lambda r:np.mean(r['quad'],axis=0)[0]),eligible

    def transfer(self,frame,mask,index,evidence,source_name,exclude_source):
        """Transport the side using a robust fit to consistent body texture.

        This recovery needs current-image appearance and SAM membership.
        """
        target,tm,M=normalized_body(frame,mask)
        tg=feature_gray(target)
        target_logo=logo_descriptor(target,tm)
        is_back=back_layout(target_logo)
        choices=[]
        for ref in self.refs:
            if 'body' not in ref or (exclude_source and ref['source_image']==source_name):
                continue
            if not logo_compatible(target_logo,ref['logo']):
                continue
            ref_width=np.mean(np.linalg.norm(ref['body_points'][[1,2]]-ref['body_points'][[0,3]],axis=1))/239
            if is_back and ref_width>.52:
                continue
            overlap=tm & ref['body_mask_array']
            score=correlation(cv2.GaussianBlur(tg,(9,9),0),
                              cv2.GaussianBlur(ref['body_gray'],(9,9),0),overlap)
            choices.append((score,ref))
        outputs=[]
        for initial,ref in sorted(choices,key=lambda x:x[0],reverse=True)[:20]:
            if initial<.15:
                continue
            rg=ref['body_gray']
            # DIS operates on half-sized normalized instances, independent of
            # source image names, total bag count, and input capture order.
            rsmall=cv2.resize(rg,(128,320));tsmall=cv2.resize(tg,(128,320))
            algorithm=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow=algorithm.calc(rsmall,tsmall,None)
            backward=algorithm.calc(tsmall,rsmall,None)
            xx,yy=np.meshgrid(np.arange(128,dtype=np.float32),np.arange(320,dtype=np.float32))
            reverse_field=cv2.remap(backward,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR)
            consistent=np.linalg.norm(flow+reverse_field,axis=2)<2.
            gradient=cv2.magnitude(cv2.Sobel(rsmall,cv2.CV_32F,1,0),cv2.Sobel(rsmall,cv2.CV_32F,0,1))
            interior=cv2.resize(ref['body_mask_array'].astype('uint8'),(128,320))>0
            grid=(np.indices((320,128)).sum(axis=0)%4)==0
            reliable=consistent & interior & (gradient>20) & grid
            source=np.column_stack([xx[reliable],yy[reliable]])
            destination=source+flow[reliable]
            if len(source)<40:
                continue
            H,flags=cv2.findHomography(source,destination,cv2.USAC_MAGSAC,2.5,maxIters=1000)
            if H is None or flags.sum()<35:
                continue
            points=ref['body_points']/2
            global_points=cv2.perspectiveTransform(points[:,None],H)[:,0]
            errors=[]
            for pt in points:
                x,y=np.rint(pt).astype(int);x=int(np.clip(x,4,123));y=int(np.clip(y,4,315))
                move=np.median(flow[y-3:y+4,x-3:x+4],axis=(0,1))
                pos=pt+move
                reverse=cv2.remap(backward,np.float32([[pos[0]]]),np.float32([[pos[1]]]),cv2.INTER_LINEAR)[0,0]
                errors.append(float(np.linalg.norm(move+reverse)))
            # Foil at a fold can pass a flow cycle check while matching the
            # wrong highlight. The common plane uses the robust body field.
            qnorm=global_points*2
            current_width=np.mean(np.linalg.norm(qnorm[[1,2]]-qnorm[[0,3]],axis=1))/239
            if is_back and current_width>.52:
                continue
            # Extrapolation across a featureless crease must remain local to
            # the reference silhouette alignment.
            displacement=qnorm-ref['body_points']
            if (np.abs(displacement)>[60,100]).any():
                if self.config.get('debug_transfer'):print(ref['name'],'large_displacement',initial,np.abs(displacement).max(axis=0))
                continue
            q=cv2.transform(qnorm.astype(np.float32)[:,None],cv2.invertAffineTransform(M))[:,0]
            if not valid_quad(q,frame.shape):
                if self.config.get('debug_transfer'):print(ref['name'],'invalid_quad',initial,q)
                continue
            side=polygon_mask(frame.shape,q)
            near=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
            coverage=np.count_nonzero(side & near)/max(1,side.sum())
            texture=self.texture_score(ref,frame,q)
            warped=cv2.remap(tsmall,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR)
            flow_corr=correlation(warped,rsmall,cv2.resize(ref['body_mask_array'].astype('uint8'),(128,320))>0)
            quality=.35*initial+.25*flow_corr+.40*texture
            if self.config.get('debug_transfer'):
                print(ref['name'],'metrics',dict(initial=initial,coverage=coverage,texture=texture,flow=flow_corr,inlier_fraction=flags.sum()/len(flags)),q.tolist())
            appearance_supported=(initial>=.30 and flow_corr>=.60 and texture>=.10)
            weak_texture_supported=(initial>=.48 and flow_corr>=.70 and texture>=-.03 and coverage>=.96)
            alternative_view_supported=(initial>=.25 and flow_corr>=.49 and texture>=.10 and coverage>=.97)
            if (coverage<self.config.get('min_sam_coverage',.84) or
                not (appearance_supported or weak_texture_supported or alternative_view_supported) or
                flags.sum()/len(flags)<.35):
                continue
            outputs.append((quality,dict(quad=q.tolist(),matched_quad=q.tolist(),
                inliers=0,coverage=[],texture_score=texture,reprojection_error=0.,
                reference=ref['name'],reference_source=ref['source_image'],
                sam_side_coverage=coverage,instance_index=index,geometry_source='body_alignment_dense_flow',
                body_correlation=initial,flow_correlation=flow_corr,flow_cycle_errors=errors,
                geometry_quality=quality,edge_offsets=[],**evidence)))
        if not outputs:
            return None
        row=consensus_quad([r for _,r in outputs],'geometry_quality')
        q,offsets=refine_edges(frame,row['quad'])
        row.update(quad=q.tolist(),edge_offsets=offsets)
        return row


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
        'names: {0: lays_classic}\nkpt_shape: [4, 3]\nflip_idx: [2, 3, 0, 1]\n'
        'kpt_names:\n  0: [top-left, bottom-left, top-right, bottom-right]\n'
        '# Split train/val by capture sequence before training.\n')


def export_side_dataset(args,paths,frames,instances,sku,raw,out,started):
    import auto_annotate_3sku_pose_add_locateanything3b_sam as base
    config=raw['side_face']
    matcher=BagSideMatcher(Path(__file__).resolve().parents[1]/config['references'],config)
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
            if extent.get('status')!='extended_to_visible_contour':
                r['review_reasons'].append(dict(reason='visible_side_extent_uncertain',
                    instance_index=row['instance_index'],box=row['box'],details=extent))
            q=np.float32(row['quad']);mask=polygon_mask(frame.shape,q)
            rotation=base.mask_to_rotation_box(mask)
            gid=len(objects)+1
            points={f'lays_classic {name}':pt.tolist() for name,pt in zip(base.POSE_KEYPOINT_NAMES,q[[0,3,1,2]])}
            shapes.append(base.make_xany_rotation_shape('lays_classic',rotation,gid,score=row['sam_score']))
            for name,pt in points.items():
                shapes.append(base.make_xany_point_shape(name,pt,gid,score=row['sam_score']))
            ids[mask]=gid
            sam_ids[eligible[row['instance_index']][0]]=gid
            matched.add(row['instance_index'])
            objects.append(dict(label='lays_classic',keypoints=points,mask=mask,color_bgr=[20,230,245]))
            r['objects'].append(dict(row,group_id=gid,label='lays_classic',keypoints=points))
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
        annotation['description']='Lays Original complete visible narrow side; either narrow side allowed; perspective TL/BL/TR/BR; LocateAnything-3B + SAM3. '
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
        annotation_policy='complete visible narrow side; exclude broad front/back; TL/BL/TR/BR',
        corner_accuracy_certified=False,
        automatic_checks_are_not_visual_acceptance=True)
    base.atomic_json(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
