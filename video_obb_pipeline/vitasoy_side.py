"""Perspective barcode-side matching for rigid Vitasoy cartons.

Texture identifies the plane; LocateAnything and SAM independently validate
the SKU and its visible support. No image-specific inference coordinates.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .oreo_side import CANON, gray, polygon_mask, polygon_overlap, valid_quad, refine_edges


class VitasoySideMatcher:
    def __init__(self, reference_path, config):
        self.config = config
        self.refs = []
        path = Path(reference_path)
        for row in json.loads(path.read_text()):
            im = cv2.imread(str(path.parent / row['image']))
            q = np.float32(row['quad'])
            H = cv2.getPerspectiveTransform(q, CANON)
            mask = polygon_mask(im.shape, q).astype(np.uint8) * 255
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
            kp, desc = self.sift().detectAndCompute(gray(im), mask)
            pts = cv2.perspectiveTransform(np.float32([p.pt for p in kp])[:, None], H)[:, 0]
            canonical = cv2.warpPerspective(im, H, (200, 500))
            texture = self.texture(canonical)
            self.refs.append(dict(row, points=pts, descriptors=desc, texture=texture))

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=9000, contrastThreshold=.012, edgeThreshold=15)

    @staticmethod
    def texture(patch):
        a = cv2.resize(gray(patch), (100, 250))[8:-8, 6:-6].astype(np.float32)
        a -= a.mean()
        return a / max(1., np.linalg.norm(a))

    def detect(self, frame, source_hash=None):
        refs = [r for r in self.refs if not (self.config.get('exclude_reference_source', True)
                and source_hash == r['source_sha256'])]
        kp, desc = self.sift().detectAndCompute(gray(frame), None)
        if desc is None:
            return []
        proposals = []
        for ref in refs:
            pairs = cv2.BFMatcher().knnMatch(desc, ref['descriptors'], k=2)
            matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.config['ratio'] * p[1].distance]
            src = np.float32([ref['points'][m.trainIdx] for m in matches])
            dst = np.float32([kp[m.queryIdx].pt for m in matches])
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
                accepted = valid_quad(q, frame.shape) and (coverage > [.30, .55]).all()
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
