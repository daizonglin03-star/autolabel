"""Perspective green lettering narrow-side matching for rigid Moguli cartons.

Texture identifies the plane; LocateAnything and SAM independently validate
the SKU and its visible support. No image-specific inference coordinates.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .oreo_side import CANON, gray, polygon_mask, polygon_overlap


def valid_quad(q, shape):
    q = np.float32(q); h, w = shape[:2]
    if not np.isfinite(q).all() or not cv2.isContourConvex(q) or cv2.contourArea(q) < 550:
        return False
    if (q < 1).any() or (q[:,0] > w-2).any() or (q[:,1] > h-2).any():
        return False
    e = np.roll(q, -1, axis=0)-q
    widths = np.linalg.norm(e[[0,2]],axis=1); heights = np.linalg.norm(e[[1,3]],axis=1)
    return (min(widths) > 8 and min(heights) > 60 and 2.2 < heights.mean()/widths.mean() < 19
        and .5 < widths[0]/widths[1] < 2 and .5 < heights[0]/heights[1] < 2
        and e[0,0] > 0 and e[1,1] > 0 and e[2,0] < 0 and e[3,1] < 0
        and -np.dot(e[0],e[2])/np.prod(widths) > .65
        and -np.dot(e[1],e[3])/np.prod(heights) > .75)


def refine_edges(frame, quad, search_radius=None):
    """Snap four plane edges to nearby straight image edges, in pixel units.

    A bounded search with a displacement prior prevents jumping onto the
    package artwork or the opposite face. Fit each edge over most of its
    length; isolated letters and highlights cannot move a corner by themselves.
    """
    q = np.float32(quad)
    width = np.mean(np.linalg.norm(q[[1, 2]]-q[[0, 3]], axis=1))
    radius = search_radius if search_radius is not None else min(6., max(1.0, width*.045))
    im = cv2.GaussianBlur(frame.astype(np.float32), (3, 3), .7)
    shifts = np.linspace(-radius, radius, 15)
    a, b = np.meshgrid(shifts, shifts)
    ends = np.stack([a.ravel(), b.ravel()], axis=1)
    t = np.linspace(.08, .92, 80, dtype=np.float32)
    lines, offsets = [], []
    for p0, p1 in zip(q, np.roll(q, -1, axis=0)):
        vector = p1-p0
        normal = np.array([-vector[1], vector[0]])/np.linalg.norm(vector)
        delta = ends[:, :1]*(1-t)+ends[:, 1:]*t
        pos = p0[None, None, :]+t[None, :, None]*vector+delta[:, :, None]*normal
        samples = []
        for distance in (-1.5, 1.5):
            xy = pos+distance*normal
            samples.append(cv2.remap(im, xy[:, :, 0].astype(np.float32), xy[:, :, 1].astype(np.float32),
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        response = np.linalg.norm(samples[1]-samples[0], axis=2)
        # Trim the strongest 20% to suppress text crossing a candidate line.
        response = np.sort(response, axis=1)[:, :64].mean(axis=1)
        penalty = 1.4*np.mean(np.square(ends/radius), axis=1)
        rank = response-penalty
        idx = int(np.argmax(rank))
        zero = int(np.argmin(np.sum(ends**2, axis=1)))
        selected = ends[idx] if rank[idx] > rank[zero]+1.2 else np.zeros(2)
        offsets.append(selected.tolist())
        a0, a1 = p0+selected[0]*normal, p1+selected[1]*normal
        lines.append(np.cross([*a0, 1.], [*a1, 1.]))
    corners = []
    for i in range(4):
        pt = np.cross(lines[i-1], lines[i])
        if abs(pt[2]) < 1e-6:
            return q, []
        corners.append(pt[:2]/pt[2])
    result = np.float32(corners)
    if not valid_quad(result, frame.shape) or np.linalg.norm(result-q, axis=1).max() > 1.8*radius:
        return q, []
    return result, offsets


def texture_regions(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    gold=((hsv[:,:,0]>=15)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>70)&(hsv[:,:,2]>50)).astype(np.uint8)
    gold=cv2.morphologyEx(gold,cv2.MORPH_CLOSE,np.ones((7,5),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(gold,8)
    regions=[]
    for x,y,w,h,area in stats[1:]:
        if area<100 or h<40 or h/w<.55:continue
        pad=max(12,int(h*.12))
        regions.append([max(0,x-pad),max(0,y-pad),min(frame.shape[1],x+w+pad),min(frame.shape[0],y+h+pad)])
    groups=[]
    for r in sorted(regions):
        overlaps=[g for g in groups if min(g[2],r[2])>max(g[0],r[0]) and min(g[3],r[3])>max(g[1],r[1])]
        for g in overlaps:
            r=[min(r[0],g[0]),min(r[1],g[1]),max(r[2],g[2]),max(r[3],g[3])];groups.remove(g)
        groups.append(r)
    return groups


class MoguliSideMatcher:
    def __init__(self, reference_path, config):
        self.config = config
        self.refs = []
        self.templates = []
        path = Path(reference_path)
        for row in json.loads(path.read_text()):
            im = cv2.imread(str(path.parent / row['image']))
            q = np.float32(row['quad'])
            H = cv2.getPerspectiveTransform(q, CANON)
            canonical = cv2.warpPerspective(im, H, (200, 500))
            texture = self.texture(canonical)
            self.templates.append(dict(row,canonical=cv2.cvtColor(canonical,cv2.COLOR_BGR2GRAY)))
            for scale in (1., .6, 1.8):
                scaled = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                mask = polygon_mask(scaled.shape, q*scale).astype(np.uint8)*255
                mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
                kp, desc = self.sift().detectAndCompute(gray(scaled), mask)
                if desc is None or len(kp) < 7:
                    continue
                pts = cv2.perspectiveTransform(np.float32([p.pt for p in kp])[:, None]/scale, H)[:, 0]
                self.refs.append(dict(row, points=pts, descriptors=desc, texture=texture, scale=scale))
            for width,height in ((18,130),(24,170),(32,230)):
                low=cv2.resize(canonical,(width,height),interpolation=cv2.INTER_AREA)
                low=cv2.resize(low,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                kp,desc=self.sift().detectAndCompute(gray(low),None)
                if desc is None or len(kp)<7:continue
                pts=np.float32([p.pt for p in kp])/[3*width-1,3*height-1]*[199,499]
                self.refs.append(dict(row,points=pts.astype(np.float32),descriptors=desc,texture=texture,scale='low'))

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=14000, contrastThreshold=.008, edgeThreshold=15)

    @staticmethod
    def texture(patch):
        a = cv2.resize(gray(patch), (100, 250))[8:-8, 6:-6].astype(np.float32)
        a -= a.mean()
        return a / max(1., np.linalg.norm(a))

    def detect(self, frame, source_hash=None):
        refs = [r for r in self.refs if not (self.config.get('exclude_reference_source', True)
                and source_hash == r['source_sha256'])]
        point_sets=[];descriptor_sets=[]
        for x1,y1,x2,y2 in texture_regions(frame):
            patch=frame[y1:y2,x1:x2]
            scale=min(4.,max(1.,600/patch.shape[0]))
            enlarged=cv2.resize(patch,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            kp,ds=self.sift().detectAndCompute(gray(enlarged),None)
            if ds is None:continue
            point_sets.append(np.float32([k.pt for k in kp])/scale+[x1,y1]);descriptor_sets.append(ds)
        desc=np.concatenate(descriptor_sets) if descriptor_sets else None
        target_points=np.concatenate(point_sets) if point_sets else []
        if desc is None:
            return []
        proposals = []
        for ref in refs:
            pairs = cv2.BFMatcher().knnMatch(desc, ref['descriptors'], k=2)
            matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.config['ratio'] * p[1].distance]
            src = np.float32([ref['points'][m.trainIdx] for m in matches])
            dst = np.float32([target_points[m.queryIdx] for m in matches])
            for _ in range(20):
                if len(src) < self.config['min_inliers']:
                    break
                H, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.5,
                                                maxIters=5000, confidence=.999)
                if H is None or int(inliers.sum()) < self.config['min_inliers']:
                    break
                ok = inliers.ravel().astype(bool)
                q = cv2.perspectiveTransform(CANON[:, None], H)[:, 0]
                coverage = np.ptp(src[ok], axis=0) / [199, 499]
                accepted = valid_quad(q, frame.shape) and (coverage > [.27, .48]).all()
                if accepted:
                    patch = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(q, CANON), (200, 500))
                    texture = self.texture(patch)
                    score = max(float(np.sum(texture * r['texture'])) for r in refs)
                    error = np.linalg.norm(cv2.perspectiveTransform(src[ok, None], H)[:, 0] - dst[ok], axis=1)
                    accepted = score >= self.config['min_texture_score'] and np.median(error) <= self.config['max_reprojection_error']
                remove = ok.copy()
                if accepted:
                    proposals.append(dict(quad=q.tolist(), inliers=int(ok.sum()),
                        coverage=coverage.tolist(), reprojection_error=float(np.median(error)),
                        texture_score=score, reference=ref['name']))
                    pm = cv2.dilate(polygon_mask(frame.shape, q).astype(np.uint8), np.ones((7, 7), np.uint8))
                    ix = np.rint(dst).astype(int)
                    remove |= pm[np.clip(ix[:, 1], 0, frame.shape[0]-1), np.clip(ix[:, 0], 0, frame.shape[1]-1)] > 0
                src, dst = src[~remove], dst[~remove]
        groups = []
        for row in sorted(proposals, key=lambda r: r['inliers'] * r['texture_score'], reverse=True):
            group = next((g for g in groups if polygon_overlap(row['quad'], g[0]['quad']) > .5), None)
            if group is None:
                groups.append([row])
            else:
                group.append(row)
        result = []
        for group in groups:
            top = group[0]
            qs = np.float32([r['quad'] for r in group])
            # Reject a poorly conditioned homography before taking a consensus.
            distance = np.linalg.norm(qs - np.float32(top['quad']), axis=2).max(axis=1)
            chosen = distance < max(10., .04 * np.sqrt(cv2.contourArea(np.float32(top['quad']))))
            weights = np.float32([r['inliers'] * r['texture_score'] for r in group])[chosen]
            q = np.average(qs[chosen], axis=0, weights=weights).astype(np.float32)
            refined, offsets = refine_edges(frame, q)
            result.append(dict(top, matched_quad=q.tolist(), quad=refined.tolist(),
                               edge_offsets=offsets, reference_consensus=int(chosen.sum())))
        return sorted(result, key=lambda r: np.mean(r['quad'], axis=0)[0])


def image_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def template_proposals(matcher, frame, mask, source_hash):
    """Resolve small/repeated faces inside a real SAM silhouette, then fit perspective."""
    from .haoliyou_side import mask_coverage
    yy,xx=np.where(mask)
    if len(yy)<550:return []
    height=int(np.ptp(yy)+1)
    # Bound the search resolution, including near views.
    scale=min(1.,230/height)
    x0,y0=max(0,int(xx.min())-18),max(0,int(yy.min())-15)
    x2,y2=min(frame.shape[1],int(xx.max())+19),min(frame.shape[0],int(yy.max())+16)
    row_y=np.arange(int(yy.min())+height//5,int(yy.max())-height//5)
    left=[];right=[];ys=[]
    for y in row_y:
        x=np.where(mask[y])[0]
        if len(x)>4:left.append(x.min());right.append(x.max());ys.append(y)
    slope=np.clip(np.mean([np.polyfit(ys,left,1)[0],np.polyfit(ys,right,1)[0]]),-.12,.12) if len(ys)>20 else 0.
    roi=frame[y0:y2,x0:x2]
    affine=np.float32([[1,-slope,slope*roi.shape[0]/2],[0,1,0]])
    rect=cv2.warpAffine(roi,affine,roi.shape[1::-1],flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    target=cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY)
    if scale<1:target=cv2.resize(target,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    search_height=int(round(height*scale))
    refs=[r for r in matcher.templates if r['source_sha256']!=source_hash]
    found=[]
    for th in sorted(set(int(search_height*v) for v in (.88,.94,1.,1.04))):
        for tw in range(max(9,int(th/13)),min(int(th/3.6),target.shape[1]-2)+1,2):
            for ref in refs:
                tmpl=cv2.resize(ref['canonical'],(tw,th),interpolation=cv2.INTER_AREA)
                dx=max(1,int(tw*.035));dy=max(1,int(th*.015))
                tmpl=tmpl[dy:-dy,dx:-dx]
                if tmpl.shape[0]>target.shape[0] or tmpl.shape[1]>target.shape[1]:continue
                response=cv2.matchTemplate(target,tmpl,cv2.TM_CCOEFF_NORMED)
                for _ in range(4):
                    _,score,_,xy=cv2.minMaxLoc(response)
                    if score<matcher.config.get('min_template_score', .78):break
                    tx,ty=xy[0]-dx,xy[1]-dy
                    q=np.float32([[tx,ty],[tx+tw-1,ty],[tx+tw-1,ty+th-1],[tx,ty+th-1]])
                    q/=scale
                    q[:,0]+=slope*(q[:,1]-roi.shape[0]/2)
                    q += [x0,y0]
                    if valid_quad(q,frame.shape) and mask_coverage(q,mask)>.92:
                        found.append(dict(quad=q.tolist(),texture_score=score,inliers=0,
                            reference=ref['name'],method='sam_texture_search',reprojection_error=0.))
                    cx,cy=xy
                    response[max(0,cy-int(th*.18)):cy+int(th*.18)+1,max(0,cx-int(tw*.6)):cx+int(tw*.6)+1]=-1
    kept=[]
    for row in sorted(found,key=lambda r:r['texture_score'],reverse=True):
        if any(polygon_overlap(row['quad'],r['quad'])>.4 for r in kept):continue
        kept.append(row)
    return kept


def all_candidates(matcher,frame,source_hash,evidence,sift):
    props=[]
    for i,(mask,row) in enumerate(evidence['masks']):
        if row.get('exclude') or row['source']!='whole_image_text':continue
        rows=template_proposals(matcher,frame,mask,source_hash)
        if not rows or rows[0]['texture_score']<.78:
            partial=partial_template_proposals(matcher,frame,mask,source_hash)
            if partial and partial[0]['texture_score']>.73:
                for r in partial:
                    q,snapped=snap_observed_silhouette(frame,r['quad'],mask)
                    r.update(quad=q.tolist(),silhouette_edges=snapped)
                rows=partial
        props.extend(rows)
    combined=[]
    for r in sorted(props,key=lambda r:r['texture_score'],reverse=True):
        if any(polygon_overlap(r['quad'],a['quad'])>.32 for a in combined):continue
        nearby=[a for a in sift if polygon_overlap(a['quad'],r['quad'])>.6 and a['texture_score']>.85]
        height=np.mean(np.linalg.norm(np.float32(r['quad'])[[3,2]]-np.float32(r['quad'])[[0,1]],axis=1))
        if nearby and height>180:
            r=max(nearby,key=lambda a:a['inliers']*a['texture_score'])
        combined.append(r)
    for r in sift:
        if r['texture_score']<matcher.config.get('min_texture_score',.65):continue
        if not any(polygon_overlap(r['quad'],a['quad'])>.25 for a in combined):combined.append(r)
    for r in combined:
        q=np.float32(r['quad'])
        if r.get('method')=='sam_texture_search' or r.get('inliers',0)<20:
            q,registration=refine_registration(matcher,frame,q,source_hash)
            r.update(registration)
        q,offsets=refine_edges(frame,q,3.0 if r.get('method')=='sam_intact_artwork_search' else None)
        r['quad']=q.tolist();r['edge_offsets']=offsets
    return sorted(combined,key=lambda r:np.mean(r['quad'],axis=0)[0])


def refine_registration(matcher,frame,quad,source_hash):
    """Align observed artwork in perspective; cap drift before edge snapping."""
    q=np.float32(quad);dest=np.float32([[0,0],[79,0],[79,399],[0,399]])
    H=cv2.getPerspectiveTransform(q,dest)
    target=cv2.warpPerspective(frame,H,(80,400))
    target=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    refs=[r for r in matcher.templates if r['source_sha256']!=source_hash]
    scored=[]
    for r in refs:
        t=cv2.resize(r['canonical'],(80,400),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        corr=float(np.corrcoef(t[8:-8,4:-4].ravel(),target[8:-8,4:-4].ravel())[0,1])
        scored.append((corr,t,r['name']))
    for _,template,name in sorted(scored,key=lambda x:x[0],reverse=True)[:2]:
        warp=np.eye(3,dtype=np.float32)
        try:
            cc,warp=cv2.findTransformECC(template,target,warp,cv2.MOTION_HOMOGRAPHY,
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,45,1e-4),None,5)
        except cv2.error:continue
        refined=cv2.perspectiveTransform(cv2.perspectiveTransform(dest[:,None],warp),np.linalg.inv(H))[:,0]
        width=np.mean(np.linalg.norm(q[[1,2]]-q[[0,3]],axis=1))
        if cc>.83 and valid_quad(refined,frame.shape) and np.linalg.norm(refined-q,axis=1).max()<max(3.,min(6.,width*.20)):
            return refined,dict(ecc_correlation=float(cc),ecc_reference=name)
    return q,{}


def partial_template_proposals(matcher,frame,mask,source_hash):
    """Recover a reflective face using its intact upper artwork and full SAM height."""
    from .haoliyou_side import mask_coverage
    yy,xx=np.where(mask)
    if len(yy)<550:return []
    height=int(np.ptp(yy)+1)
    if height>240:return []
    x0,y0=max(0,int(xx.min())-12),max(0,int(yy.min())-10)
    x2,y2=min(frame.shape[1],int(xx.max())+13),min(frame.shape[0],int(yy.max())+11)
    ys=[];left=[];right=[]
    for y in range(int(yy.min())+height//5,int(yy.max())-height//5):
        x=np.where(mask[y])[0]
        if len(x)>4:ys.append(y);left.append(x.min());right.append(x.max())
    slope=np.clip(np.mean([np.polyfit(ys,left,1)[0],np.polyfit(ys,right,1)[0]]),-.15,.15) if len(ys)>20 else 0.
    roi=frame[y0:y2,x0:x2]
    affine=np.float32([[1,-slope,slope*roi.shape[0]/2],[0,1,0]])
    rect=cv2.warpAffine(roi,affine,roi.shape[1::-1],flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    target=cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY)
    refs=[r for r in matcher.templates if r['source_sha256']!=source_hash]
    found=[]
    for th in sorted(set(round(height*v) for v in (.94,.98,1.02,1.06))):
        for tw in range(max(10,int(th/10)),min(int(th/3.6),target.shape[1]-2)+1):
            for ref in refs:
                full=cv2.resize(ref['canonical'],(tw,th),interpolation=cv2.INTER_AREA)
                dx=max(1,round(tw*.035));dy=round(th*.16);endy=round(th*.54)
                tmpl=full[dy:endy,dx:-dx]
                if tmpl.shape[0]>target.shape[0] or tmpl.shape[1]>target.shape[1]:continue
                response=cv2.matchTemplate(target,tmpl,cv2.TM_CCOEFF_NORMED)
                for _ in range(2):
                    _,score,_,xy=cv2.minMaxLoc(response)
                    if score<.65:break
                    tx,ty=xy[0]-dx,xy[1]-dy
                    q=np.float32([[tx,ty],[tx+tw-1,ty],[tx+tw-1,ty+th-1],[tx,ty+th-1]])
                    q[:,0]+=slope*(q[:,1]-roi.shape[0]/2);q += [x0,y0]
                    if valid_quad(q,frame.shape) and mask_coverage(q,mask)>.92:
                        found.append(dict(quad=q.tolist(),texture_score=score,inliers=0,
                            reference=ref['name'],method='sam_intact_artwork_search',reprojection_error=0.))
                    cx,cy=xy;response[max(0,cy-th//6):cy+th//6+1,max(0,cx-tw//2):cx+tw//2+1]=-1
    return sorted(found,key=lambda r:r['texture_score'],reverse=True)[:3]


def snap_observed_silhouette(frame,seed,mask):
    """Fit only contour lines near the initialized face; internal folds retain texture evidence."""
    q=np.float32(seed)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    points=max(contours,key=cv2.contourArea)[:,0].astype(np.float32)
    width=np.mean(np.linalg.norm(q[[1,2]]-q[[0,3]],axis=1))
    radius=max(4.,min(10.,width*.65))
    lines=[];snapped=[]
    for edge,(a,b) in enumerate(zip(q,np.roll(q,-1,axis=0))):
        v=b-a;length=np.linalg.norm(v);direction=v/length
        if edge in (0,2):
            xs=np.arange(int(np.ceil(min(a[0],b[0])))+2,int(np.floor(max(a[0],b[0])))-1)
            boundary=[]
            for x in xs:
                if 0<=x<mask.shape[1]:
                    yy=np.where(mask[:,x])[0]
                    if len(yy):boundary.append((x,yy.min() if edge==0 else yy.max()))
            if len(boundary)>=6:
                coords=np.float32(boundary)
                fit=np.polyfit(coords[:,0],coords[:,1],1)
                err=np.abs(np.polyval(fit,coords[:,0])-coords[:,1])
                if np.percentile(err,85)<1.8:
                    line=np.float32([fit[0],-1.,fit[1]])
                    shift=max(abs(float(np.dot(line,[*pt,1])))/np.linalg.norm(line[:2]) for pt in (a,b))
                    if shift<max(15.,width):
                        lines.append(line);snapped.append(edge);continue
        along=(points-a)@direction/length
        normal=np.float32([-direction[1],direction[0]])
        distance=np.abs((points-a)@normal)
        selected=points[(along>.08)&(along<.92)&(distance<radius)]
        original=np.cross([*a,1],[*b,1])
        if len(selected)<max(7,length*.3) or np.ptp((selected-a)@direction)<length*.60:
            lines.append(original);continue
        vx,vy,x,y=cv2.fitLine(selected,cv2.DIST_HUBER,0,.01,.01).ravel()
        if abs(np.dot([vx,vy],direction))<.96:
            lines.append(original);continue
        line=np.float32([-vy,vx,vy*x-vx*y])
        if np.median(np.abs(np.c_[selected,np.ones(len(selected))]@line))>1.3:
            lines.append(original);continue
        lines.append(line);snapped.append(edge)
    result=[]
    for i in range(4):
        point=np.cross(lines[i-1],lines[i])
        if abs(point[2])<1e-7:return q,[]
        result.append(point[:2]/point[2])
    result=np.float32(result)
    if not valid_quad(result,frame.shape) or np.linalg.norm(result-q,axis=1).max()>radius*1.6:return q,[]
    return result,snapped
