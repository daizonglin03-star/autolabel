"""Perspective chocolate narrow-side matching for rigid Nabati cartons.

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


def refine_edges(frame, quad):
    """Snap four plane edges to nearby straight image edges, in pixel units.

    A bounded search with a displacement prior prevents jumping onto the
    package artwork or the opposite face. Fit each edge over most of its
    length; isolated letters and highlights cannot move a corner by themselves.
    """
    q = np.float32(quad)
    width = np.mean(np.linalg.norm(q[[1, 2]]-q[[0, 3]], axis=1))
    radius = min(6., max(1.0, width*.045))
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
    """The red Nabati logo proposes crops, never corner coordinates."""
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    red=(((hsv[:,:,0]<12)|(hsv[:,:,0]>170))&(hsv[:,:,1]>95)&(hsv[:,:,2]>45)).astype(np.uint8)
    red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((5,3),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(red,8)
    regions=[]
    for x,y,w,h,area in stats[1:]:
        if area<45 or h<18 or h/w<1.15:continue
        px=max(16,int(h*.28));up=max(14,int(h*.85));down=max(25,int(h*1.30))
        regions.append([max(0,x-px),max(0,y-up),min(frame.shape[1],x+w+px),min(frame.shape[0],y+h+down)])
    return regions


class ChocolateSideMatcher:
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

    def detect(self, frame, source_hash=None, regions=None):
        refs = [r for r in self.refs if not (self.config.get('exclude_reference_source', True)
                and source_hash == r['source_sha256'])]
        point_sets=[];descriptor_sets=[]
        for x1,y1,x2,y2 in (texture_regions(frame) if regions is None else regions):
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


def all_candidates(matcher,frame,source_hash,evidence,sift):
    combined=[r for r in sift if r['texture_score'] >= matcher.config['min_texture_score']]
    excluded=[]
    for mask,row in evidence['masks']:
        if not row.get('exclude'):continue
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull=np.zeros(mask.shape,np.uint8)
            cv2.fillConvexPoly(hull,cv2.convexHull(np.concatenate(contours)),1)
            excluded.append(hull.astype(bool))
    regions=list(evidence['detections'])
    for mask,row in evidence['masks']:
        if row.get('exclude') or row.get('sam_score',0)<.75:continue
        yy,xx=np.where(mask)
        if len(yy)<550:continue
        regions.append(dict(x1=int(xx.min()),y1=int(yy.min()),x2=int(xx.max())+1,y2=int(yy.max())+1))
    for d in regions:
        x1,y1,x2,y2=[d[k] for k in ('x1','y1','x2','y2')]
        if y2-y1<65 or not .06<(x2-x1)/max(1,y2-y1)<1.4:continue
        box=np.float32([[x1,y1],[x2,y1],[x2,y2],[x1,y2]])
        if any(float(mask[y1:y2,x1:x2].mean())>.78 for mask in excluded):continue
        if any(polygon_overlap(box,r['quad'])>.72 for r in combined):continue
        if not any(not row.get('exclude') and float(mask[y1:y2,x1:x2].mean())>.45
                   for mask,row in evidence['masks']):continue
        px=max(8,round((x2-x1)*.12));py=max(8,round((y2-y1)*.08))
        region=[max(0,x1-px),max(0,y1-py),min(frame.shape[1],x2+px),min(frame.shape[0],y2+py)]
        for r in matcher.detect(frame,source_hash,regions=[region]):
            if any(polygon_overlap(r['quad'],a['quad'])>.4 for a in combined):continue
            r['recovery']='locate_sam_region_texture';combined.append(r)
    for r in combined:
        q,registration=refine_registration(matcher,frame,r['quad'],source_hash)
        q,offsets=refine_edges(frame,q)
        r.update(registration);r['quad']=q.tolist();r['edge_offsets']=offsets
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
