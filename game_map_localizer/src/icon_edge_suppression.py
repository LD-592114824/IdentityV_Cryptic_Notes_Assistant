"""Local icon footprint expansion for the edge channel only."""
import cv2
import numpy as np


def _preserve_crossing_walls(image: np.ndarray, mask: np.ndarray, output_guard: int) -> np.ndarray:
    """Keep strong lines supported on both sides outside an icon footprint."""
    points = cv2.findNonZero(mask)
    if points is None:
        return mask
    x, y, w, h = cv2.boundingRect(points)
    margin = max(14, int(max(w, h) * .55))
    x0, y0 = max(0, x-margin), max(0, y-margin)
    x1, y1 = min(image.shape[1], x+w+margin), min(image.shape[0], y+h+margin)
    value = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 2]
    edges = cv2.Canny(value, 35, 90)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=16,
        minLineLength=max(24, int(max(w, h)*1.6)), maxLineGap=3)
    if lines is None:
        return mask
    protected = np.zeros_like(mask)
    for ax, ay, bx, by in np.asarray(lines).reshape(-1, 4):
        ax, ay, bx, by = ax+x0, ay+y0, bx+x0, by+y0
        # An icon's own strokes terminate inside the footprint; a crossing
        # wall needs two endpoints outside it and opposite-side support.
        if mask[ay, ax] or mask[by, bx]:
            continue
        crosses = ((ax < x and bx >= x+w) or (bx < x and ax >= x+w)
                   or (ay < y and by >= y+h) or (by < y and ay >= y+h))
        if crosses:
            cv2.line(protected, (ax, ay), (bx, by), 255, 2*output_guard+7)
    return cv2.bitwise_and(mask, cv2.bitwise_not(protected))


def _expand_weak_gold_chests(image, hsv, marker_mask, result, seeds, cfg, guard):
    """Confirm weak gold fragments inside small windows, then mask the glyph.

    Horizontal body strokes, internal vertical texture and two upper crown
    lobes must all be present. Fog changes absolute color but not these local
    strokes. Never grow a relaxed HSV component across the observation.
    """
    prep = cfg.get('preprocess', {})
    visited = set()
    for sx, sy, sw, sh in seeds:
        sx, sy, sw, sh = map(int, (sx, sy, sw, sh))
        sx1, sy1 = sx+sw, sy+sh
        if sx < 0 or sy < 0 or sx1 > image.shape[1] or sy1 > image.shape[0]:
            continue
        if np.any(marker_mask[sy:sy1, sx:sx1]) or np.any(result[sy:sy1, sx:sx1]):
            continue
        radius = min(32, max(14, 3*max(sw, sh)))
        x0, y0 = max(0, sx-radius), max(0, sy-radius)
        x1, y1 = min(image.shape[1], sx1+radius), min(image.shape[0], sy1+radius)
        patch = hsv[y0:y1, x0:x1]
        weak = np.zeros(patch.shape[:2], np.uint8)
        for bounds in cfg.get('colors', {}).get('gold_chest_icon_hsv', [[14,55,135,38,255,255]]):
            lower = np.uint8([bounds[0], min(bounds[1], int(prep.get('edge_gold_chest_weak_s_min',25))),
                             min(bounds[2], int(prep.get('edge_gold_chest_weak_v_min',85)))])
            weak |= cv2.inRange(patch, lower, np.uint8(bounds[3:]))
        weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        weak[marker_mask[y0:y1, x0:x1] > 0] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(weak)
        seed_labels = set(np.unique(labels[sy-y0:sy1-y0, sx-x0:sx1-x0])) - {0}
        for label in seed_labels:
            bx, by, bw, bh, area = map(int, stats[label])
            bx, by = bx+x0, by+y0
            if not (10 <= bw <= 60 and 7 <= bh <= 40 and 1.0 <= bw/bh <= 3.0
                    and .20 <= area/(bw*bh) <= .90):
                continue
            key = (bx,by,bw,bh)
            if key in visited:
                continue
            visited.add(key)
            if np.any(marker_mask[by:by+bh,bx:bx+bw]):
                continue
            # Recover gray/dark parts from shape; do not reapply strict gold
            # HSV or the legacy aspect ratio after this confirmation.
            pad = max(8, round(bw*.5))
            tx, ty = max(0,bx-pad), max(0,by-round(bh*.7))
            ex, ey = min(image.shape[1],bx+bw+pad), min(image.shape[0],by+bh+5)
            value = hsv[ty:ey,tx:ex,2]
            edges = cv2.Canny(value,20,55)
            horizontal = cv2.morphologyEx(edges,cv2.MORPH_OPEN,
                                          np.ones((1,max(5,round(bw*.35))),np.uint8))
            _,_,lines,_ = cv2.connectedComponentsWithStats(horizontal)
            strokes = [(int(x+tx),int(y+ty),int(w),int(h)) for x,y,w,h,a in lines[1:]
                       if bw*.65 <= w <= bw*1.8 and by+bh*.1 <= y+ty <= by+bh+3]
            if len(strokes) < 2:
                continue
            lid = min(y for x,y,w,h in strokes)
            bottom = max(y+h for x,y,w,h in strokes)
            if bottom-lid < bh*.5:
                continue
            left = min(x for x,y,w,h in strokes)
            right = max(x+w for x,y,w,h in strokes)
            body = edges[lid-ty:bottom-ty,left-tx:right-tx]
            vertical = cv2.morphologyEx(body,cv2.MORPH_OPEN,np.ones((3,1),np.uint8))
            # A rectangle or stair frame has only two outer vertical borders;
            # require repeated internal box texture as well.
            inner = np.count_nonzero(vertical,axis=0)[2:-2] >= 2
            groups = int(np.count_nonzero(inner & ~np.r_[False,inner[:-1]]))
            if groups < 2:
                continue
            crown = edges[:lid-ty,left-tx:right-tx]
            # Two raised crown lobes must be separate from a long top rim.
            # A stair frame or an occlusion boundary spanning the full body
            # is not a chest crown, even if it has texture below it.
            if any(y+ty < lid and w >= (right-left)*.75
                   and x+tx < right and x+tx+w > left
                   for x,y,w,h,a in lines[1:]):
                continue
            third = max(2,crown.shape[1]//3)
            peaks = [np.argwhere(crown[:,:third]>0), np.argwhere(crown[:,-third:]>0)]
            if any(len(points)<3 or np.ptp(points[:,0])<2 for points in peaks):
                continue
            top = ty + min(int(points[:,0].min()) for points in peaks)
            if lid-top < 3 or lid-top > bh:
                continue
            gx0, gy0 = max(0,left-2), max(0,top-2)
            gx1, gy1 = min(image.shape[1],right+2), min(image.shape[0],bottom+2)
            if np.any(marker_mask[gy0:gy1,gx0:gx1]):
                continue
            margin = max(14,round(max(gx1-gx0,gy1-gy0)*.55))
            cx0,cy0=max(0,gx0-margin),max(0,gy0-margin)
            cx1,cy1=min(image.shape[1],gx1+margin),min(image.shape[0],gy1+margin)
            footprint=np.zeros((cy1-cy0,cx1-cx0),np.uint8)
            footprint[gy0-cy0:gy1-cy0,gx0-cx0:gx1-cx0]=255
            footprint=_preserve_crossing_walls(image[cy0:cy1,cx0:cx1],footprint,guard)
            result[cy0:cy1,cx0:cx1] |= footprint


def expand_icon_edge_footprints(image: np.ndarray, hsv: np.ndarray, marker_mask: np.ndarray,
                               chest_mask: np.ndarray, cfg: dict, *, gold_seed_candidates=()) -> np.ndarray:
    prep = cfg.get('preprocess', {})
    result = np.zeros(image.shape[:2], np.uint8)
    if not prep.get('edge_icon_local_expansion_enabled', True):
        return result
    guard = max(0, int(prep.get('edge_output_guard_dilate', 3)))
    # Masks are already present in the main preprocessing path. Work on the
    # cropped nonzero support, rather than scanning a full frame per icon.
    marker_points = cv2.findNonZero(marker_mask)
    if marker_points is not None:
        mx, my, mw, mh = cv2.boundingRect(marker_points)
        _, _, stats, centers = cv2.connectedComponentsWithStats(marker_mask[my:my+mh, mx:mx+mw])
        for stat, center in zip(stats[1:], centers[1:]):
            x, y, w, h, area = map(int, stat)
            x += mx; y += my; center = center + [mx, my]
            diameter = max(w, h)
            if diameter > 90 or min(w, h) < 5 or max(w/h, h/w) > 2.5:
                continue
            pad = int(diameter*1.3)
            x0, y0 = max(0, x-pad), max(0, y-pad)
            x1, y1 = min(image.shape[1], x+w+pad), min(image.shape[0], y+h+pad)
            patch = hsv[y0:y1, x0:x1]
            yy, xx = np.mgrid[y0:y1, x0:x1]
            distance = np.hypot(xx-center[0], yy-center[1])
            ring = (distance >= diameter*.75) & (distance <= diameter*1.4) & (patch[:, :, 1] < 100)
            if np.count_nonzero(ring) < 30:
                continue
            background = float(np.median(patch[:, :, 2][ring]))
            bright = np.uint8((patch[:, :, 2].astype(float) >= background+14)
                & (patch[:, :, 1] <= 80) & (distance <= diameter*1.5))
            count, labels, cs, _ = cv2.connectedComponentsWithStats(bright)
            near = cv2.dilate(marker_mask[y0:y1, x0:x1], cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (max(3, int(diameter*.7)) | 1,)*2))
            for k in range(1, count):
                bx, by, bw, bh, ba = cs[k]
                component = np.uint8(labels == k)*255
                if not (30 <= ba <= diameter*diameter*2 and max(bw, bh) <= diameter*2
                        and ba/max(1, bw*bh) >= .2):
                    continue
                if not np.any((component > 0) & (near > 0)):
                    continue
                contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hull = cv2.convexHull(max(contours, key=cv2.contourArea))
                if cv2.contourArea(hull) < 40:
                    continue
                fill = np.zeros(component.shape, np.uint8)
                cv2.fillConvexPoly(fill, hull, 255)
                padding = max(1, round(diameter*.1))
                fill = cv2.dilate(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (padding*2+1,)*2))
                fill = _preserve_crossing_walls(image[y0:y1, x0:x1], fill, guard)
                result[y0:y1, x0:x1] |= fill

    chest_points = cv2.findNonZero(chest_mask)
    if chest_points is not None:
        sx, sy, sw, sh = cv2.boundingRect(chest_points)
        # Gold seeds retain the established high-S/V threshold. Gray crown
        # pixels are considered only inside a small seed-owned search box.
        crop = hsv[sy:sy+sh, sx:sx+sw]
        gold = np.zeros(crop.shape[:2], np.uint8)
        for bounds in cfg.get('colors', {}).get('gold_chest_icon_hsv', [[14,55,135,38,255,255]]):
            gold |= cv2.inRange(crop, np.uint8(bounds[:3]), np.uint8(bounds[3:]))
        gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(gold)
        for x, y, w, h, area in stats[1:]:
            x += sx; y += sy
            if not (24 <= area <= 700 and 10 <= w <= 60 and 7 <= h <= 60 and 1.4 <= w/h <= 2.8):
                continue
            if np.any(marker_mask[y:y+h, x:x+w]):
                continue
            padding = max(2, round(h*.28), int(prep.get('gold_chest_ignore_dilate', 4))//2)
            x0, y0 = max(0, x-padding), max(0, y-int(h*.85)-3)
            x1, y1 = min(image.shape[1], x+w+padding), min(image.shape[0], y+h+padding)
            patch = hsv[y0:y1, x0:x1]
            # Require actual bright crown support above the gold body before
            # extending the footprint upwards; empty room background fails.
            crown = (patch[:max(0,y-y0), :, 1] <= 110) & (patch[:max(0,y-y0), :, 2] >= 130)
            if np.count_nonzero(crown) < 3:
                continue
            context = max(14, int(max(x1-x0, y1-y0)*.55))
            cx0, cy0 = max(0, x0-context), max(0, y0-context)
            cx1, cy1 = min(image.shape[1], x1+context), min(image.shape[0], y1+context)
            footprint = np.zeros((cy1-cy0, cx1-cx0), np.uint8)
            footprint[y0-cy0:y1-cy0, x0-cx0:x1-cx0] = 255
            footprint = _preserve_crossing_walls(image[cy0:cy1, cx0:cx1], footprint, guard)
            result[cy0:cy1, cx0:cx1] |= footprint
    if gold_seed_candidates and prep.get('edge_gold_chest_weak_seed_enabled', True):
        _expand_weak_gold_chests(image, hsv, marker_mask, result, gold_seed_candidates, cfg, guard)
    return result
