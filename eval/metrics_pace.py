"""Official PACE 3D-box and threshold-averaged pose AP evaluator (Table 1)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import csv
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.spatial.transform import Rotation as rotation_util
from tqdm import tqdm

from box3d import Box, IoU
from conventions import PACE_CATEGORIES, PACE_TEST_CATEGORIES, canon_to_pace

symmetry_info: Dict[int, np.ndarray] = {}


def _init_symmetry_worker(sym_info: Dict[int, np.ndarray]):
    global symmetry_info
    symmetry_info = sym_info


def compute_ap_from_matches_scores(pred_match, pred_scores, gt_match):
    # sort the scores from high to low
    # print(pred_match.shape, pred_scores.shape)
    assert pred_match.shape[0] == pred_scores.shape[0]

    score_indices = np.argsort(pred_scores)[::-1]
    pred_scores = pred_scores[score_indices]
    pred_match  = pred_match[score_indices]

    precisions = np.cumsum(pred_match > -1) / (np.arange(len(pred_match)) + 1)
    recalls = np.cumsum(pred_match > -1).astype(np.float32) / len(gt_match)

    # Pad with start and end values to simplify the math
    precisions = np.concatenate([[0], precisions, [0]])
    recalls = np.concatenate([[0], recalls, [1]])

    # Ensure precision values decrease but don't increase. This way, the
    # precision value at each recall threshold is the maximum it can be
    # for all following recall thresholds, as specified by the VOC paper.
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = np.maximum(precisions[i], precisions[i + 1])

    # Compute mean AP over recall range
    indices = np.where(recalls[:-1] != recalls[1:])[0] + 1
    ap = np.sum((recalls[indices] - recalls[indices - 1]) * precisions[indices])
    return ap


def compute_3d_iou(RT_1, RT_2, scales_1, scales_2, handle_visibility, class_name_1, class_name_2, gt_obj_id):
    '''Computes IoU overlaps between two 3d bboxes.
       bbox_3d_1, bbox_3d_1: [3, 8]
    '''
    
    def asymmetric_3d_iou(RT_1, RT_2, scales_1, scales_2):
        try:
            RT_1[:3, :3] = RT_1[:3, :3] / (np.cbrt(np.linalg.det(RT_1[:3, :3])) + 1e-7)
            RT_2[:3, :3] = RT_2[:3, :3] / (np.cbrt(np.linalg.det(RT_2[:3, :3])) + 1e-7)
            box1 = Box.from_transformation(RT_1[:3, :3], RT_1[:3, -1], scales_1)
            box2 = Box.from_transformation(RT_2[:3, :3], RT_2[:3, -1], scales_2)
            return IoU(box1, box2).iou()
        except:
            return 0
        
    if RT_1 is None or RT_2 is None:
        return -1
    
    if gt_obj_id in symmetry_info:
        sym_mats = symmetry_info[gt_obj_id]
        sym_mats = np.concatenate([sym_mats, np.eye(4)[None]])
        if len(sym_mats) > 2000:
            RT_2 = RT_2.copy()
            RT_2[:3, :3] = RT_1[:3, :3]
            max_iou = asymmetric_3d_iou(RT_1, RT_2, scales_1, scales_2)
        else:
            max_iou = 0
            for sym_mat in sym_mats:
                max_iou = max(max_iou, asymmetric_3d_iou(RT_1, RT_2 @ sym_mat, scales_1, scales_2))
    else:
        max_iou = asymmetric_3d_iou(RT_1, RT_2, scales_1, scales_2)
    return max_iou


def trim_zeros(x):
    """It's common to have tensors larger than the available data and
    pad with zeros. This function removes rows that are all zeros.
    x: [rows, columns].
    """

    pre_shape = x.shape
    assert len(x.shape) == 2, x.shape
    new_x = x[~np.all(x == 0, axis=1)]
    post_shape = new_x.shape
    assert pre_shape[0] == post_shape[0]
    assert pre_shape[1] == post_shape[1]

    return new_x


def compute_3d_matches(gt_class_ids, gt_obj_ids, gt_RTs, gt_scales, gt_handle_visibility, synset_names,
                       pred_boxes, pred_class_ids, pred_scores, pred_RTs, pred_scales,
                       iou_3d_thresholds, score_threshold=0):
    """Finds matches between prediction and ground truth instances.
    Returns:
        gt_matches: 2-D array. For each GT box it has the index of the matched
                  predicted box.
        pred_matches: 2-D array. For each predicted box, it has the index of
                    the matched ground truth box.
        overlaps: [pred_boxes, gt_boxes] IoU overlaps.
    """
    # Trim zero padding
    # TODO: cleaner to do zero unpadding upstream
    num_pred = len(pred_class_ids)
    num_gt = len(gt_class_ids)
    indices = np.zeros(0)
    
    if num_pred:
        if len(pred_boxes.shape) == 2:
            pred_boxes = trim_zeros(pred_boxes).copy()
        pred_scores = pred_scores[:pred_boxes.shape[0]].copy()

        # Sort predictions by score from high to low
        indices = np.argsort(pred_scores)[::-1]
        
        pred_boxes = pred_boxes[indices].copy()
        pred_class_ids = pred_class_ids[indices].copy()
        pred_scores = pred_scores[indices].copy()
        pred_scales = pred_scales[indices].copy()
        pred_RTs = pred_RTs[indices].copy()
        
    # Compute IoU overlaps [pred_bboxs gt_bboxs]
    overlaps = np.zeros((num_pred, num_gt), dtype=np.float32)
    for i in range(num_pred):
        for j in range(num_gt):
            overlaps[i, j] = compute_3d_iou(pred_RTs[i], gt_RTs[j], pred_scales[i, :], gt_scales[j], gt_handle_visibility[j], synset_names[pred_class_ids[i]], synset_names[gt_class_ids[j]], gt_obj_ids[j])
    # Loop through predictions and find matching ground truth boxes
    num_iou_3d_thres = len(iou_3d_thresholds)
    pred_matches = -1 * np.ones([num_iou_3d_thres, num_pred])
    gt_matches = -1 * np.ones([num_iou_3d_thres, num_gt])

    for s, iou_thres in enumerate(iou_3d_thresholds):
        for i in range(len(pred_boxes)):
            # Find best matching ground truth box
            # 1. Sort matches by score
            sorted_ixs = np.argsort(overlaps[i])[::-1]
            # 2. Remove low scores
            low_score_idx = np.where(overlaps[i, sorted_ixs] < score_threshold)[0]
            if low_score_idx.size > 0:
                sorted_ixs = sorted_ixs[:low_score_idx[0]]
            # 3. Find the match
            for j in sorted_ixs:
                # If ground truth box is already matched, go to next one
                #print('gt_match: ', gt_match[j])
                if gt_matches[s, j] > -1:
                    continue
                # If we reach IoU smaller than the threshold, end the loop
                iou = overlaps[i, j]
                #print('iou: ', iou)
                if iou < iou_thres:
                    break
                # Do we have a match?
                if not pred_class_ids[i] == gt_class_ids[j]:
                    continue

                if iou > iou_thres:
                    gt_matches[s, j] = i
                    pred_matches[s, i] = j
                    break

    return gt_matches, pred_matches, overlaps, indices


def compute_RT_degree_cm_symmetry(RT_1, RT_2, class_id, obj_id, handle_visibility, synset_names):
    '''
    :param RT_1: [4, 4]. homogeneous affine transformation
    :param RT_2: [4, 4]. homogeneous affine transformation
    :return: theta: angle difference of R in degree, shift: l2 difference of T in centimeter
    '''

    ## make sure the last row is [0, 0, 0, 1]
    if RT_1 is None or RT_2 is None:
        return -1
    try:
        assert np.array_equal(RT_1[3, :], RT_2[3, :])
        assert np.array_equal(RT_1[3, :], np.array([0, 0, 0, 1]))
    except AssertionError:
        print(RT_1[3, :], RT_2[3, :])
        exit()

    R1 = RT_1[:3, :3] / np.cbrt(np.linalg.det(RT_1[:3, :3]))
    T1 = RT_1[:3, 3]

    R2 = RT_2[:3, :3] / np.cbrt(np.linalg.det(RT_2[:3, :3]))
    T2 = RT_2[:3, 3]

    if obj_id in symmetry_info:
        sym_mats = symmetry_info[obj_id]
        sym_mats = np.concatenate([sym_mats, np.eye(4)[None]])
        # hardcode if the object is sphere
        if len(sym_mats) > 2000:
            theta = 0
        else:
            thetas = []
            for sym_mat in sym_mats:
                R = R1 @ (R2 @ sym_mat[:3, :3]).transpose()
                theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
                thetas.append(theta)
            theta = np.min(thetas)
    else:
        R = R1 @ R2.transpose()
        theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))

    theta *= 180 / np.pi
    shift = np.linalg.norm(T1 - T2) * 100
    result = np.array([theta, shift])

    return result


def compute_RT_overlaps(gt_class_ids, gt_obj_ids, gt_RTs, gt_handle_visibility,
                        pred_class_ids, pred_RTs, 
                        synset_names):
    """Finds overlaps between prediction and ground truth instances.
    Returns:
        overlaps: [pred_boxes, gt_boxes] IoU overlaps.
    """
    # print('num of gt instances: {}, num of pred instances: {}'.format(len(gt_class_ids), len(gt_class_ids)))
    num_pred = len(pred_class_ids)
    num_gt = len(gt_class_ids)

    # Compute IoU overlaps [pred_bboxs gt_bboxs]
    #overlaps = [[0 for j in range(num_gt)] for i in range(num_pred)]
    overlaps = np.zeros((num_pred, num_gt, 2))

    for i in range(num_pred):
        for j in range(num_gt):
            overlaps[i, j, :] = compute_RT_degree_cm_symmetry(pred_RTs[i], 
                                                              gt_RTs[j], 
                                                              gt_class_ids[j],
                                                              gt_obj_ids[j],
                                                              gt_handle_visibility[j],
                                                              synset_names)
            
    return overlaps


def compute_match_from_degree_cm(overlaps, pred_class_ids, gt_class_ids, degree_thres_list, shift_thres_list):
    num_degree_thres = len(degree_thres_list)
    num_shift_thres = len(shift_thres_list)


    num_pred = len(pred_class_ids)
    num_gt = len(gt_class_ids)

    pred_matches = -1 * np.ones((num_degree_thres, num_shift_thres, num_pred))
    gt_matches = -1 * np.ones((num_degree_thres, num_shift_thres, num_gt))

    if num_pred == 0 or num_gt == 0:
        return gt_matches, pred_matches


    assert num_pred == overlaps.shape[0]
    assert num_gt == overlaps.shape[1]
    assert overlaps.shape[2] == 2
    

    for d, degree_thres in enumerate(degree_thres_list):                
        for s, shift_thres in enumerate(shift_thres_list):
            for i in range(num_pred):
                # Find best matching ground truth box
                # 1. Sort matches by scores from low to high
                sum_degree_shift = np.sum(overlaps[i, :, :], axis=-1)
                sorted_ixs = np.argsort(sum_degree_shift)
                # 2. Remove low scores
                # low_score_idx = np.where(sum_degree_shift >= 100)[0]
                # if low_score_idx.size > 0:
                #     sorted_ixs = sorted_ixs[:low_score_idx[0]]
                # 3. Find the match
                for j in sorted_ixs:
                    # If ground truth box is already matched, go to next one
                    #print(j, len(gt_match), len(pred_class_ids), len(gt_class_ids))
                    if gt_matches[d, s, j] > -1 or pred_class_ids[i] != gt_class_ids[j]:
                        continue
                    # If we reach IoU smaller than the threshold, end the loop
                    if overlaps[i, j, 0] > degree_thres or overlaps[i, j, 1] > shift_thres:
                        continue

                    gt_matches[d, s, j] = i
                    pred_matches[d, s, i] = j
                    break

    return gt_matches, pred_matches


def work(num_iou_thres, num_degree_thres, num_shift_thres, num_classes, 
         synset_names, iou_thres_list, degree_thres_list, shift_thres_list, use_matches_for_pose,
         iou_pose_thres,
         res):
    gt_class_ids = res['gt_class_ids'].astype(np.int32)
    gt_obj_ids = res['gt_obj_ids'].astype(np.int32)
    # normalize RTs and scales
    gt_RTs = np.array(res['gt_RTs'])
    gt_scales = np.array(res['gt_scales'])
    gt_handle_visibility = res['gt_handle_visibility']
    if len(gt_RTs) > 0:
        norm_gt_scales = np.stack([np.cbrt(np.linalg.det(gt_RT[:3, :3])) for gt_RT in gt_RTs])
        gt_RTs[:, :3, :3] = gt_RTs[:, :3, :3] / (norm_gt_scales[:, None, None] + 1e-7)
        gt_scales = gt_scales * norm_gt_scales[:, None]

    pred_bboxes = np.array(res['pred_bboxes'])
    pred_class_ids = res['pred_class_ids']
    pred_scales = res['pred_scales']
    pred_scores = res['pred_scores']
    pred_RTs = np.array(res['pred_RTs'])
    pred_bboxes[...] = 1
    
    if len(pred_RTs) > 0:
        norm_pred_scales = np.stack([np.cbrt(np.linalg.det(pred_RT[:3, :3])) for pred_RT in pred_RTs])
        pred_RTs[:, :3, :3] = pred_RTs[:, :3, :3] / (norm_pred_scales[:, None, None] + 1e-7)
        pred_scales = pred_scales * norm_pred_scales[:, None]

    iou_pred_matches_worker = [np.zeros((num_iou_thres, 0)) for _ in range(num_classes)]
    iou_pred_scores_worker  = [np.zeros((num_iou_thres, 0)) for _ in range(num_classes)]
    iou_gt_matches_worker   = [np.zeros((num_iou_thres, 0)) for _ in range(num_classes)]
    
    pose_pred_matches_worker = [np.zeros((num_degree_thres, num_shift_thres, 0)) for _  in range(num_classes)]
    pose_gt_matches_worker  = [np.zeros((num_degree_thres, num_shift_thres, 0)) for _  in range(num_classes)]
    pose_pred_scores_worker = [np.zeros((num_degree_thres, num_shift_thres, 0)) for _  in range(num_classes)]
    
    
    if len(gt_class_ids) != 0 or len(pred_class_ids) != 0:

        for cls_id in range(1, num_classes):
            # get gt and predictions in this class
            if len(gt_class_ids) > 0:
                gt_idx_mapping = dict([(i, j) for i, j in enumerate(np.where(gt_class_ids==cls_id)[0])])
            else:
                gt_idx_mapping = dict([(i, j) for i, j in enumerate(range(20))])
            cls_gt_class_ids = gt_class_ids[gt_class_ids==cls_id] if len(gt_class_ids) else np.zeros(0)
            cls_gt_obj_ids = gt_obj_ids[gt_class_ids==cls_id] if len(gt_class_ids) else np.zeros(0)
            cls_gt_scales = gt_scales[gt_class_ids==cls_id] if len(gt_class_ids) else np.zeros((0, 3))
            cls_gt_RTs = gt_RTs[gt_class_ids==cls_id] if len(gt_class_ids) else np.zeros((0, 4, 4))

            if len(pred_class_ids) > 0:
                pred_idx_mapping = dict([(i, j) for i, j in enumerate(np.where(pred_class_ids==cls_id)[0])])
            else:
                pred_idx_mapping = dict([(i, j) for i, j in enumerate(range(20))])
            cls_pred_class_ids = pred_class_ids[pred_class_ids==cls_id] if len(pred_class_ids) else np.zeros(0)
            cls_pred_bboxes =  pred_bboxes[pred_class_ids==cls_id] if len(pred_class_ids) else np.zeros((0, 4))
            cls_pred_scores = pred_scores[pred_class_ids==cls_id] if len(pred_class_ids) else np.zeros(0)
            cls_pred_RTs = pred_RTs[pred_class_ids==cls_id] if len(pred_class_ids) else np.zeros((0, 4, 4))
            cls_pred_scales = pred_scales[pred_class_ids==cls_id] if len(pred_class_ids) else np.zeros((0, 3))

            # calculate the overlap between each gt instance and pred instance
            if synset_names[cls_id] != 'mug':
                cls_gt_handle_visibility = np.ones_like(cls_gt_class_ids)
            else:
                cls_gt_handle_visibility = gt_handle_visibility[gt_class_ids==cls_id] if len(gt_class_ids) else np.ones(0)

            iou_cls_gt_match, iou_cls_pred_match, _, iou_pred_indices = compute_3d_matches(cls_gt_class_ids, cls_gt_obj_ids, cls_gt_RTs, cls_gt_scales, cls_gt_handle_visibility, synset_names,
                                                                                            cls_pred_bboxes, cls_pred_class_ids, cls_pred_scores, cls_pred_RTs, cls_pred_scales,
                                                                                            iou_thres_list)
            if len(iou_pred_indices):
                pred_idx_mapping = dict([(i, pred_idx_mapping[j]) for i, j in enumerate(iou_pred_indices)])
                cls_pred_class_ids = cls_pred_class_ids[iou_pred_indices]
                cls_pred_RTs = cls_pred_RTs[iou_pred_indices]
                cls_pred_scores = cls_pred_scores[iou_pred_indices]
                cls_pred_bboxes = cls_pred_bboxes[iou_pred_indices]


            iou_pred_matches_worker[cls_id] = np.concatenate((iou_pred_matches_worker[cls_id], iou_cls_pred_match), axis=-1)
            cls_pred_scores_tile = np.tile(cls_pred_scores, (num_iou_thres, 1))
            iou_pred_scores_worker[cls_id] = np.concatenate((iou_pred_scores_worker[cls_id], cls_pred_scores_tile), axis=-1)
            assert iou_pred_matches_worker[cls_id].shape[1] == iou_pred_scores_worker[cls_id].shape[1]
            iou_gt_matches_worker[cls_id] = np.concatenate((iou_gt_matches_worker[cls_id], iou_cls_gt_match), axis=-1)

            if use_matches_for_pose:
                thres_ind = list(iou_thres_list).index(iou_pose_thres)

                iou_thres_pred_match = iou_cls_pred_match[thres_ind, :]

                if len(iou_thres_pred_match) > 0 and pred_idx_mapping is not None:
                    pred_idx_mapping = dict([(i, pred_idx_mapping[j]) for i, j in enumerate(np.where(iou_thres_pred_match > -1)[0])])
                cls_pred_class_ids = cls_pred_class_ids[iou_thres_pred_match > -1] if len(iou_thres_pred_match) > 0 else np.zeros(0)
                cls_pred_RTs = cls_pred_RTs[iou_thres_pred_match > -1] if len(iou_thres_pred_match) > 0 else np.zeros((0, 4, 4))
                cls_pred_scores = cls_pred_scores[iou_thres_pred_match > -1] if len(iou_thres_pred_match) > 0 else np.zeros(0)
                cls_pred_bboxes = cls_pred_bboxes[iou_thres_pred_match > -1] if len(iou_thres_pred_match) > 0 else np.zeros((0, 4))

                iou_thres_gt_match = iou_cls_gt_match[thres_ind, :]
                
                if len(iou_thres_gt_match) > 0 and gt_idx_mapping is not None:
                    gt_idx_mapping = dict([(i, gt_idx_mapping[j]) for i, j in enumerate(np.where(iou_thres_gt_match > -1)[0])])
                cls_gt_class_ids = cls_gt_class_ids[iou_thres_gt_match > -1] if len(iou_thres_gt_match) > 0 else np.zeros(0)
                cls_gt_obj_ids = cls_gt_obj_ids[iou_thres_gt_match > -1] if len(iou_thres_gt_match) > 0 else np.zeros(0)
                cls_gt_RTs = cls_gt_RTs[iou_thres_gt_match > -1] if len(iou_thres_gt_match) > 0 else np.zeros((0, 4, 4))
                cls_gt_handle_visibility = cls_gt_handle_visibility[iou_thres_gt_match > -1] if len(iou_thres_gt_match) > 0 else np.zeros(0)

            # if cls_id == 4:
            #     print(cls_pred_RTs, cls_gt_RTs)
            RT_overlaps = compute_RT_overlaps(cls_gt_class_ids, cls_gt_obj_ids, cls_gt_RTs, cls_gt_handle_visibility, 
                                                cls_pred_class_ids, cls_pred_RTs,
                                                synset_names)


            pose_cls_gt_match, pose_cls_pred_match = compute_match_from_degree_cm(RT_overlaps, 
                                                                                    cls_pred_class_ids, 
                                                                                    cls_gt_class_ids, 
                                                                                    degree_thres_list, 
                                                                                    shift_thres_list)
            # for i in range(pose_cls_pred_match.shape[2]):
            #     pose_pred_matches[:, :, 0, pred_idx_mapping[i]] = np.vectorize(lambda k: gt_idx_mapping[k] if k != -1 else -1)(pose_cls_pred_match[:, :, i])
            # for i in range(pose_cls_gt_match.shape[2]):
            #     pose_gt_matches[:, :, 0, gt_idx_mapping[i]] = np.vectorize(lambda k: pred_idx_mapping[k] if k != -1 else -1)(pose_cls_gt_match[:, :, i])
            pose_pred_matches_worker[cls_id] = np.concatenate((pose_pred_matches_worker[cls_id], pose_cls_pred_match), axis=-1)
            
            cls_pred_scores_tile = np.tile(cls_pred_scores, (num_degree_thres, num_shift_thres, 1))
            pose_pred_scores_worker[cls_id]  = np.concatenate((pose_pred_scores_worker[cls_id], cls_pred_scores_tile), axis=-1)
            assert pose_pred_scores_worker[cls_id].shape[2] == pose_pred_matches_worker[cls_id].shape[2], '{} vs. {}'.format(pose_pred_scores_worker[cls_id].shape, pose_pred_matches_worker[cls_id].shape)
            pose_gt_matches_worker[cls_id] = np.concatenate((pose_gt_matches_worker[cls_id], pose_cls_gt_match), axis=-1)
    return (iou_pred_matches_worker, iou_pred_scores_worker, iou_gt_matches_worker, \
        pose_pred_matches_worker, pose_pred_scores_worker, pose_gt_matches_worker)
    


def compute_degree_cm_mAP(
    final_results,
    synset_names,
    degree_thresholds,
    shift_thresholds,
    iou_3d_thresholds,
    iou_pose_thres: float = 0.1,
    use_matches_for_pose: bool = True,
    num_proc: int = 10,
):
    num_classes = len(synset_names)
    degree_thres_list = list(degree_thresholds) + [360]
    shift_thres_list = list(shift_thresholds) + [100]
    iou_thres_list = list(iou_3d_thresholds)
    num_degree_thres = len(degree_thres_list)
    num_shift_thres = len(shift_thres_list)
    num_iou_thres = len(iou_thres_list)

    iou_3d_aps = np.zeros((num_classes + 1, num_iou_thres))
    iou_pred_matches_all = [[] for _ in range(num_classes)]
    iou_pred_scores_all = [[] for _ in range(num_classes)]
    iou_gt_matches_all = [[] for _ in range(num_classes)]

    pose_aps = np.zeros((num_classes + 1, num_degree_thres, num_shift_thres))
    pose_pred_matches_all = [[] for _ in range(num_classes)]
    pose_gt_matches_all = [[] for _ in range(num_classes)]
    pose_pred_scores_all = [[] for _ in range(num_classes)]

    worker_fn = partial(
        work,
        num_iou_thres,
        num_degree_thres,
        num_shift_thres,
        num_classes,
        synset_names,
        iou_thres_list,
        degree_thres_list,
        shift_thres_list,
        use_matches_for_pose,
        iou_pose_thres,
    )
    with Pool(processes=num_proc, initializer=_init_symmetry_worker, initargs=(symmetry_info,)) as pool:
        for worker_res in tqdm(
            pool.imap_unordered(worker_fn, final_results, chunksize=num_proc),
            total=len(final_results),
            desc="Scoring PACE",
        ):
            for cls_id in range(1, num_classes):
                iou_pred_matches_all[cls_id].append(worker_res[0][cls_id])
                iou_pred_scores_all[cls_id].append(worker_res[1][cls_id])
                iou_gt_matches_all[cls_id].append(worker_res[2][cls_id])
                pose_pred_matches_all[cls_id].append(worker_res[3][cls_id])
                pose_pred_scores_all[cls_id].append(worker_res[4][cls_id])
                pose_gt_matches_all[cls_id].append(worker_res[5][cls_id])

    for cls_id in range(1, num_classes):
        iou_pred_matches_all[cls_id] = np.concatenate(iou_pred_matches_all[cls_id], -1)
        iou_pred_scores_all[cls_id] = np.concatenate(iou_pred_scores_all[cls_id], -1)
        iou_gt_matches_all[cls_id] = np.concatenate(iou_gt_matches_all[cls_id], -1)
        pose_pred_matches_all[cls_id] = np.concatenate(pose_pred_matches_all[cls_id], -1)
        pose_pred_scores_all[cls_id] = np.concatenate(pose_pred_scores_all[cls_id], -1)
        pose_gt_matches_all[cls_id] = np.concatenate(pose_gt_matches_all[cls_id], -1)

    for cls_id in range(1, num_classes):
        for s in range(num_iou_thres):
            iou_3d_aps[cls_id, s] = compute_ap_from_matches_scores(
                iou_pred_matches_all[cls_id][s, :],
                iou_pred_scores_all[cls_id][s, :],
                iou_gt_matches_all[cls_id][s, :],
            )
    iou_3d_aps[-1, :] = np.mean(iou_3d_aps[1:-1, :], axis=0)

    for i in range(num_degree_thres):
        for j in range(num_shift_thres):
            for cls_id in range(1, num_classes):
                pose_aps[cls_id, i, j] = compute_ap_from_matches_scores(
                    pose_pred_matches_all[cls_id][i, j, :],
                    pose_pred_scores_all[cls_id][i, j, :],
                    pose_gt_matches_all[cls_id][i, j, :],
                )
            pose_aps[-1, i, j] = np.mean(pose_aps[1:-1, i, j])

    return iou_3d_aps, pose_aps


def _models_info_path(data_dir: str) -> Path:
    root = Path(data_dir)
    p = root / "models" / "models_info.json"
    if p.is_file():
        return p
    p = root / "models_eval" / "models_info.json"
    if p.is_file():
        return p
    raise FileNotFoundError(f"Could not find models_info.json under {root}/models/")


def build_pace_gts(data_dir: str) -> Dict[str, dict]:
    """Build PACE test GT dict from <data_dir>/test/*/scene_gt.json and models_info.json."""
    root = Path(data_dir)
    split_dir = root / "test"
    models_info = json.loads(_models_info_path(data_dir).read_text())

    cat_to_id = {cat: idx + 1 for idx, cat in enumerate(PACE_CATEGORIES)}
    oid_to_cid: Dict[int, int] = {}
    oid_to_scale: Dict[int, np.ndarray] = {}
    for oid_str, info in models_info.items():
        oid = int(oid_str)
        parts = info["identifier"].split("/")
        cat = parts[0] if len(parts) == 2 else f"{parts[0]}/{parts[2]}"
        if cat in cat_to_id:
            oid_to_cid[oid] = cat_to_id[cat]
        oid_to_scale[oid] = np.array(
            [info["size_x"], info["size_y"], info["size_z"]], dtype=np.float32
        ) / 1000.0

    gts: Dict[str, dict] = {}
    scenes = sorted(d for d in os.listdir(split_dir) if (split_dir / d).is_dir())
    for scene in scenes:
        gt_path = split_dir / scene / "scene_gt.json"
        if not gt_path.is_file():
            continue
        scene_gt = json.loads(gt_path.read_text())
        for im_key, objs in scene_gt.items():
            key = f"test/{int(scene):06d}/rgb/{int(im_key):06d}.png"
            rts, scales, cids, oids = [], [], [], []
            for obj in objs:
                oid = int(obj["obj_id"])
                rt = np.eye(4, dtype=np.float32)
                rt[:3, :3] = np.asarray(obj["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
                rt[:3, 3] = np.asarray(obj["cam_t_m2c"], dtype=np.float32) / 1000.0
                rts.append(rt)
                scales.append(oid_to_scale[oid])
                cids.append(oid_to_cid.get(oid, 0))
                oids.append(oid)
            gts[key] = {
                "gt_RTs": np.stack(rts) if rts else np.zeros((0, 4, 4), dtype=np.float32),
                "gt_scales": np.stack(scales) if scales else np.zeros((0, 3), dtype=np.float32),
                "gt_class_ids": np.asarray(cids, dtype=np.int64),
                "gt_obj_ids": np.asarray(oids, dtype=np.int64),
            }
    return gts


def convert_csv_to_pace_preds(csv_path: str, gts: Dict[str, dict]) -> Dict[str, dict]:
    """Convert canonical UniPose9D prediction CSV into native-frame PACE predictions."""
    by_image = collections.defaultdict(list)
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            key = f"test/{int(row['scene_id']):06d}/rgb/{int(row['im_id']):06d}.png"
            by_image[key].append(row)

    preds: Dict[str, dict] = {}
    for key, rows in by_image.items():
        gt = gts.get(key)
        if gt is None:
            continue
        n_gt = len(gt["gt_RTs"])
        rts, scales, class_ids = [], [], []
        for row in sorted(rows, key=lambda r: int(r["obj_idx"])):
            idx = int(row["obj_idx"])
            if idx < 0 or idx >= n_gt:
                continue
            cls_id = int(gt["gt_class_ids"][idx])
            cat = PACE_CATEGORIES[cls_id - 1] if 0 < cls_id <= len(PACE_CATEGORIES) else ""
            R_pace, size_pace = canon_to_pace(
                np.fromstring(row["R"], sep=" ").reshape(3, 3),
                np.fromstring(row["s"], sep=" "),
                cat,
            )
            rt = np.eye(4, dtype=np.float32)
            rt[:3, :3] = R_pace
            rt[:3, 3] = np.fromstring(row["t"], sep=" ")
            rts.append(rt)
            scales.append(size_pace)
            class_ids.append(cls_id)
        if rts:
            preds[key] = {
                "pred_RTs": np.stack(rts),
                "pred_scales": np.stack(scales),
                "pred_class_ids": np.asarray(class_ids, dtype=np.int64),
                "pred_scores": np.ones(len(rts), dtype=np.float32),
            }
    return preds


def evaluate_pace_predictions(pred_path: str, data_dir: str, num_proc: int = 10) -> Dict[str, float]:
    """Compute and print official PACE rigid-category AP metrics (Table 1)."""
    global symmetry_info
    model_info = json.loads(_models_info_path(data_dir).read_text())
    symmetry_info = {
        int(k): np.array(v["symmetries_discrete"]).reshape(-1, 4, 4)
        for k, v in model_info.items()
        if "symmetries_discrete" in v
    }

    gts = build_pace_gts(data_dir)
    preds = convert_csv_to_pace_preds(pred_path, gts)

    results = []
    for image_path, pred in preds.items():
        gt = gts.get(image_path)
        if gt is None or len(gt["gt_RTs"]) == 0:
            continue
        item = dict(pred)
        item.update(gt)
        item["gt_handle_visibility"] = np.ones((len(item["gt_RTs"]),))
        item["pred_bboxes"] = np.zeros((len(item["pred_RTs"]), 4))
        results.append(item)

    cat_names = [cat.replace("/", "-") for cat in PACE_CATEGORIES]
    iou_3d_aps, pose_aps = compute_degree_cm_mAP(
        results,
        ["BG"] + cat_names,
        degree_thresholds=np.linspace(0, 1, 61) * 60,
        shift_thresholds=np.linspace(0, 1, 61) * 15,
        iou_3d_thresholds=np.linspace(0, 1, 101),
        iou_pose_thres=0.1,
        use_matches_for_pose=True,
        num_proc=num_proc,
    )

    rigid_idxs = [
        i + 1 for i, cat in enumerate(PACE_CATEGORIES)
        if "/" not in cat and cat in PACE_TEST_CATEGORIES
    ]
    pose_ap = np.mean(pose_aps[rigid_idxs], axis=0)
    iou_3d_ap = np.mean(iou_3d_aps[rigid_idxs], axis=0)
    metrics = {
        "iou25": float(iou_3d_ap[25] * 100.0),
        "iou50": float(iou_3d_ap[50] * 100.0),
        "20deg": float(np.mean(pose_ap[:21, -1]) * 100.0),
        "60deg": float(np.mean(pose_ap[:61, -1]) * 100.0),
        "5cm": float(np.mean(pose_ap[-1, :21]) * 100.0),
        "15cm": float(np.mean(pose_ap[-1, :61]) * 100.0),
        "20deg_5cm": float(np.mean(np.diag(pose_ap[:21, :21])) * 100.0),
        "60deg_15cm": float(np.mean(np.diag(pose_ap[:61, :61])) * 100.0),
    }

    print("\nPACE rigid AP (%):")
    for k, v in metrics.items():
        print(f"  {k:12s} {v:.1f}")
    return metrics
