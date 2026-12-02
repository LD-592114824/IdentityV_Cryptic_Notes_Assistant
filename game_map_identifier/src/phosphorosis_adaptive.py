"""Retired adaptive gray-area experiment; no runtime mode calls this module.

The user removed this exception on 2026-11-06. Kept for historical offline
reproduction only; both confirmation states use misfortune CV instead.

Promoted from the reviewed v6_keep_ui offline experiment. The original width
filter supplies seeds; it does not delete wide candidates in this branch.
No map identity, template geometry, manual region annotations, or YOLO is used.
"""
from dataclasses import dataclass
import time

import cv2
import numpy as np

from .phosphorosis_joint import check_cancel


def selected_components(mask, anchor, minimum=80):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    support = np.bincount(labels[anchor > 0].ravel(), minlength=count)
    good = (stats[:,cv2.CC_STAT_AREA] >= minimum) & (support >= 8)
    good[0] = False
    return good[labels].astype(np.uint8) * 255


def centers(values, k, maximum=10000):
    values = values[::max(1,len(values)//maximum)].astype(np.float32)
    cv2.setRNGSeed(20261105)
    _, labels, means = cv2.kmeans(values, min(k,len(values)), None,
        (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.1),3,cv2.KMEANS_PP_CENTERS)
    return means, np.bincount(labels.ravel(),minlength=len(means))


def distance_to(values, means):
    return np.sqrt(np.min(np.sum((values[:,:,None,:]-means[None,None,:,:])**2,axis=3),axis=2))


@dataclass
class AdaptiveResult:
    crop_mask: np.ndarray
    strong: np.ndarray
    weak: np.ndarray
    weighted: np.ndarray
    seed: np.ndarray
    background: np.ndarray
    info: dict


def adaptive_gray(image, raw_corridor, room, old_corridor, use_grabcut=True, *, cancel=None):
    started=time.perf_counter()
    check_cancel(cancel)
    zeros=np.zeros(image.shape[:2],np.uint8)
    lab=cv2.cvtColor(cv2.medianBlur(image,3),cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    seed=cv2.erode(old_corridor,np.ones((7,7),np.uint8))
    seed=selected_components(seed,seed,120)
    # Stable interiors only; remove peripheral thin islands and icon fragments.
    seed[(room>0)|(raw_corridor==0)]=0
    if cv2.countNonZero(seed)<120:
        return AdaptiveResult(room.copy(),zeros,zeros,zeros,seed,zeros,
            dict(status='no_reliable_gray_seed',elapsed_ms=(time.perf_counter()-started)*1000))
    fg_values=lab[seed>0]
    lo,hi=np.percentile(fg_values[:,0],[15,90])
    fg_values=fg_values[(fg_values[:,0]>=lo)&(fg_values[:,0]<=hi)]
    check_cancel(cancel)
    fg_means,fg_counts=centers(fg_values,2)
    # The old wall test can retain a second, dark background mode near rooms.
    # Do not teach that mode as gray foreground. This is a relative same-frame
    # comparison, not an absolute brightness cutoff shared across screenshots.
    fg_means=fg_means[fg_means[:,0]>=fg_means[:,0].max()-14.]
    fg_values=fg_values[np.min(np.linalg.norm(fg_values[:,None,:]-fg_means[None,:,:],axis=2),axis=1)<18.]
    # Learn background colors away from established structure. No outer-border
    # pixel is forced to background: visible maps may touch the ROI boundary.
    occupied=cv2.dilate(room|old_corridor,np.ones((41,41),np.uint8))
    bg_valid=(occupied==0)&(hsv[:,:,0]>=85)&(hsv[:,:,0]<=140)&(hsv[:,:,2]>15)
    bg_valid &= lab[:,:,0] < np.percentile(fg_values[:,0],20)-8
    if np.count_nonzero(bg_valid)<100:
        return AdaptiveResult(room|old_corridor,old_corridor,zeros,old_corridor,seed,zeros,
            dict(status='no_separable_background',elapsed_ms=(time.perf_counter()-started)*1000))
    check_cancel(cancel)
    bg_means,bg_counts=centers(lab[bg_valid],3)
    df=distance_to(lab,fg_means)
    db=distance_to(lab,bg_means)
    separation=float(np.min(np.linalg.norm(fg_means[:,None]-bg_means[None,:],axis=2)))
    # Relative per-frame color competition; thresholds are not fixed HSV bounds.
    possible=(raw_corridor>0)&(df <= db*1.12)&(df < max(14.,separation*.85))
    # Dim portions can share chromatic appearance with clear gray corridors even
    # when their luminance differs. Learn this cue from the same frame as well.
    chroma=np.stack((hsv[:,:,0]*.8,hsv[:,:,1]*.3),axis=2).astype(np.float32)
    bright_seed=(seed>0)&(df<12.)
    if not np.any(bright_seed):
        return AdaptiveResult(room.copy(),zeros,zeros,zeros,seed,zeros,
            dict(status="no_reliable_color_seed",elapsed_ms=(time.perf_counter()-started)*1000))
    fg_chroma,_=centers(chroma[bright_seed],2)
    bg_chroma,_=centers(chroma[bg_valid],3)
    cf=distance_to(chroma,fg_chroma);cb=distance_to(chroma,bg_chroma)
    chroma_separation=float(np.min(np.linalg.norm(fg_chroma[:,None]-bg_chroma[None,:],axis=2)))
    dim_support=(cf < cb*.8)&(cf < max(3.,chroma_separation*.7))&(lab[:,:,0]<fg_means[:,0].min())
    possible |= (raw_corridor>0)&dim_support
    core=(raw_corridor>0)&(df < db*.62)
    seed &= core.astype(np.uint8)*255
    possible |= seed>0
    possible=cv2.morphologyEx(possible.astype(np.uint8)*255,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    possible &= raw_corridor
    # A real gray area can meet a room, with no uninterrupted path to a narrow
    # corridor. Room adjacency is weak support, never a definite foreground seed.
    anchor=seed | (possible & cv2.dilate(room,np.ones((9,9),np.uint8)))
    possible=selected_components(possible,anchor,120)
    certain_bg=((db < df*.55)&(room==0)).astype(np.uint8)*255
    segmented=possible.copy()
    gc_ms=0.
    if use_grabcut and cv2.countNonZero(seed)>100 and cv2.countNonZero(certain_bg)>100:
        # GrabCut sees rooms as foreground too, but rooms never become corridors.
        gc=np.full(image.shape[:2],cv2.GC_PR_BGD,np.uint8)
        gc[(possible|room)>0]=cv2.GC_PR_FGD
        gc[certain_bg>0]=cv2.GC_BGD
        gc[(raw_corridor==0)&(room==0)]=cv2.GC_BGD
        gc[seed>0]=cv2.GC_FGD
        gc[cv2.erode(room,np.ones((5,5),np.uint8))>0]=cv2.GC_FGD
        check_cancel(cancel)
        t=time.perf_counter()
        cv2.setRNGSeed(20261105)
        cv2.grabCut(image,gc,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv2.GC_INIT_WITH_MASK)
        check_cancel(cancel)
        gc_ms=(time.perf_counter()-t)*1000
        segmented=np.isin(gc,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)*255
        segmented &= raw_corridor
        segmented=selected_components(segmented,anchor,120)
    # Crop keeps bounded, seed-connected uncertain color support. Matching uses
    # lower weights for wide/blurred additions and no fabricated wall edges.
    keep=possible|segmented
    strong=old_corridor & segmented
    weak=keep & cv2.bitwise_not(strong)
    weighted=strong.copy()
    weighted[weak>0]=64
    return AdaptiveResult(room|keep,strong,weak,weighted,seed,certain_bg,
        dict(status='ok',foreground_centers=fg_means.tolist(),background_centers=bg_means.tolist(),
             color_separation=separation,chroma_separation=chroma_separation,seed_pixels=cv2.countNonZero(seed),
             strong_pixels=cv2.countNonZero(strong),weak_pixels=cv2.countNonZero(weak),
             grabcut_ms=gc_ms,elapsed_ms=(time.perf_counter()-started)*1000))


def prepare_adaptive_observation(processor, original, seed_room, seed_corridor,
                                 legacy_details, canvas_scale, *, cancel=None):
    from .phosphorosis_preprocess import GameObservation

    started = time.perf_counter()
    check_cancel(cancel)
    norm = original if canvas_scale == 1 else cv2.resize(
        original, (round(original.shape[1] / canvas_scale), round(original.shape[0] / canvas_scale)))
    rx, ry, rw, rh = legacy_details['reference_crop']
    x0, y0 = max(0, rx - 96), max(0, ry - 96)
    x1, y1 = min(norm.shape[1], rx + rw + 96), min(norm.shape[0], ry + rh + 96)
    image = norm[y0:y1, x0:x1].copy()
    raw = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (94, 8, 50), (132, 130, 215))
    # Keep all original static exclusions, especially the bottom 14% UI strip.
    static = processor.static_mask(norm.shape, processor.config)
    excluded = static | processor.segmenter.build_icon_ignore_mask(norm, processor.config)
    raw[excluded[y0:y1, x0:x1] > 0] = 0
    room = np.zeros(image.shape[:2], np.uint8)
    old = room.copy()
    seed_area = np.s_[ry-y0:ry-y0+rh, rx-x0:rx-x0+rw]
    room[seed_area] = seed_room
    old[seed_area] = seed_corridor
    room[static[y0:y1, x0:x1] > 0] = 0
    old[static[y0:y1, x0:x1] > 0] = 0
    raw[room > 0] = 0
    result = adaptive_gray(image, raw, room, old, cancel=cancel)
    check_cancel(cancel)
    reference = (x0, y0, x1-x0, y1-y0)

    def full(mask):
        fx, fy, fw, fh = reference
        ax, ay = round(fx*canvas_scale), round(fy*canvas_scale)
        bx = min(original.shape[1], round((fx+fw)*canvas_scale))
        by = min(original.shape[0], round((fy+fh)*canvas_scale))
        output = np.zeros(original.shape[:2], np.uint8)
        output[ay:by, ax:bx] = cv2.resize(mask, (bx-ax, by-ay), interpolation=cv2.INTER_NEAREST)
        return output

    room, strong, weak, weighted, crop = [full(mask) for mask in (
        room, result.strong, result.weak, result.weighted, result.crop_mask)]
    bounds = cv2.boundingRect(crop)
    if not bounds[2] or not bounds[3]:
        bounds = (0, 0, original.shape[1], original.shape[0])
    x, y, w, h = bounds
    area = np.s_[y:y+h, x:x+w]
    # Blurred weak boundaries are not evidence of actual walls.
    actual_edges = cv2.dilate(cv2.Canny(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), 35, 85),
                              np.ones((3, 3), np.uint8))
    edges = (cv2.Canny(room, 60, 120) | cv2.Canny(strong, 60, 120)) & actual_edges
    details = dict(legacy_details)
    details.update(pipeline='cv_crops_adaptive_gray_v6_keep_ui',
                   seed_reference_crop=legacy_details['reference_crop'], reference_crop=list(reference),
                   seed_corridor_pixels=legacy_details['corridor_after'],
                   corridor_after=cv2.countNonZero(weighted), room_pixels=cv2.countNonZero(room),
                   strong_corridor_pixels=cv2.countNonZero(strong),
                   weak_corridor_pixels=cv2.countNonZero(weak), weak_corridor_weight=64/255,
                   adaptive=result.info, adaptive_total_ms=(time.perf_counter()-started)*1000)
    check_cancel(cancel)
    return GameObservation(room[area], weighted[area], edges[area], bounds, details,
                           strong_corridor=strong[area], weak_corridor=weak[area])
