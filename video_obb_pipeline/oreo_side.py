"""Locate a known Oreo side panel without mixing carton faces.

Reference texture supplies the plane, SAM supplies instance membership. All
geometry is estimated independently in the current image; no frame counts,
filenames or per-image corner lookup is used during inference.
"""
from pathlib import Path
import json

import cv2
import numpy as np

CANON = np.float32([[0, 0], [199, 0], [199, 499], [0, 499]])


def gray(image):
    return cv2.createCLAHE(2, (8, 8)).apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def polygon_mask(shape, quad):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.rint(quad)), 1)
    return mask.astype(bool)


def polygon_overlap(a, b):
    area, _ = cv2.intersectConvexConvex(np.float32(a), np.float32(b))
    return area / max(1., min(cv2.contourArea(np.float32(a)), cv2.contourArea(np.float32(b))))


def valid_quad(q, shape):
    h, w = shape[:2]
    if not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return False
    if (q[:, 0] < 1).any() or (q[:, 0] > w-2).any() or (q[:, 1] < 1).any() or (q[:, 1] > h-2).any():
        return False
    top, right, bottom, left = np.roll(q, -1, axis=0)-q
    widths = np.linalg.norm([top, bottom], axis=1)
    heights = np.linalg.norm([left, right], axis=1)
    if cv2.contourArea(q) < 2000 or min(widths) < 22 or min(heights) < 85:
        return False
    if not .8 < heights.mean()/widths.mean() < 13:
        return False
    if not .42 < widths[0]/widths[1] < 2.4 or not .42 < heights[0]/heights[1] < 2.4:
        return False
    return (top[0] > 0 and bottom[0] < 0 and right[1] > 0 and left[1] < 0
            and -np.dot(top, bottom)/np.prod(widths) > .6
            and -np.dot(left, right)/np.prod(heights) > .6)


def refine_edges(frame, quad):
    """Snap four plane edges to nearby straight image edges, in pixel units.

    A bounded search with a displacement prior prevents jumping onto the
    package artwork or the opposite face. Fit each edge over most of its
    length; isolated letters and highlights cannot move a corner by themselves.
    """
    q = np.float32(quad)
    width = np.mean(np.linalg.norm(q[[1, 2]]-q[[0, 3]], axis=1))
    radius = min(7., max(3., width*.055))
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


class SideMatcher:
    def __init__(self, reference_path, config=None):
        self.config = config or {}
        reference_path = Path(reference_path)
        self.refs = []
        for row in json.loads(reference_path.read_text()):
            im = cv2.imread(str(reference_path.parent/row['image']))
            quad = np.float32(row['quad'])
            H = cv2.getPerspectiveTransform(quad, CANON)
            mask = polygon_mask(im.shape, quad).astype(np.uint8)*255
            kp, desc = self.sift().detectAndCompute(gray(im), mask)
            pts = cv2.perspectiveTransform(np.float32([p.pt for p in kp])[:, None], H)[:, 0]
            canonical = cv2.warpPerspective(im, H, (200, 500))
            self.refs.append(dict(name=row['name'], points=pts, descriptors=desc,
                                  canonical=canonical))

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=7000, contrastThreshold=.015, edgeThreshold=15)

    def texture_score(self, frame, q):
        H = cv2.getPerspectiveTransform(np.float32(q), CANON)
        patch = cv2.warpPerspective(frame, H, (200, 500))
        # Local contrast and interior-only correlation tolerate exposure and
        # prevent the uniform blue border from validating an unrelated plane.
        target = cv2.resize(gray(patch), (100, 250))[10:-10, 7:-7].astype(float)
        target -= target.mean()
        scores = []
        for ref in self.refs:
            r = cv2.resize(gray(ref['canonical']), (100, 250))[10:-10, 7:-7].astype(float)
            r -= r.mean()
            scores.append(float(np.sum(r*target)/max(1, np.linalg.norm(r)*np.linalg.norm(target))))
        return max(scores)

    def detect(self, frame):
        kp, desc = self.sift().detectAndCompute(gray(frame), None)
        if desc is None:
            return []
        proposals = []
        for ref in self.refs:
            pairs = cv2.BFMatcher().knnMatch(desc, ref['descriptors'], k=2)
            matches = [a for a, b in pairs if a.distance < float(self.config.get('ratio', .78))*b.distance]
            src = np.float32([ref['points'][m.trainIdx] for m in matches])
            dst = np.float32([kp[m.queryIdx].pt for m in matches])
            for _ in range(16):
                if len(src) < 12:
                    break
                H, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.5,
                                                maxIters=5000, confidence=.999)
                if H is None or inliers.sum() < 12:
                    break
                ok = inliers.ravel().astype(bool)
                q = cv2.perspectiveTransform(CANON[:, None], H)[:, 0]
                coverage = np.ptp(src[ok], axis=0)/[199, 499]
                accepted = valid_quad(q, frame.shape) and (coverage > [.38, .6]).all()
                if accepted:
                    texture = self.texture_score(frame, q)
                    accepted = texture > float(self.config.get('min_texture_score', .46))
                if accepted:
                    error = np.linalg.norm(cv2.perspectiveTransform(src[ok, None], H)[:, 0]-dst[ok], axis=1)
                    proposals.append(dict(quad=q.tolist(), inliers=int(ok.sum()),
                        coverage=coverage.tolist(), reprojection_error=float(np.median(error)),
                        texture_score=texture, reference=ref['name']))
                    pm = polygon_mask(frame.shape, q).astype(np.uint8)
                    pm = cv2.dilate(pm, np.ones((7, 7), np.uint8))
                    ix = np.rint(dst).astype(int)
                    remove = ok | (pm[np.clip(ix[:, 1], 0, frame.shape[0]-1),
                                     np.clip(ix[:, 0], 0, frame.shape[1]-1)] > 0)
                else:
                    remove = ok
                src, dst = src[~remove], dst[~remove]
        kept = []
        for row in sorted(proposals, key=lambda r: r['inliers']*r['texture_score'], reverse=True):
            if not any(polygon_overlap(row['quad'], old['quad']) > .45 for old in kept):
                kept.append(row)
        for row in kept:
            quad, offsets = refine_edges(frame, row['quad'])
            row['matched_quad'] = row['quad']
            row['quad'] = quad.tolist()
            row['edge_offsets'] = offsets
        return sorted(kept, key=lambda r: np.mean(r['quad'], axis=0)[0])
