import argparse
import os
from glob import glob

import numpy as np
import ot
import pandas as pd
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from src.utils.VtkHelper import VtkHelper


class Evaluator:
    """Geometric surface and point-cloud metric evaluator with lazy cKDTree caching."""

    def __init__(self, source, target):
        self.source = source
        self.target = target
        self.source_pc = vtk_to_numpy(source.GetPoints().GetData())
        self.target_pc = vtk_to_numpy(target.GetPoints().GetData())
        self._nn_cache = None

    def _get_nn_distances(self):
        """Cache bidirectional nearest-neighbor Euclidean distances via cKDTree."""
        if self._nn_cache is None:
            tree_src = cKDTree(self.source_pc)
            tree_tgt = cKDTree(self.target_pc)
            d_s2t, _ = tree_tgt.query(self.source_pc, k=1, workers=-1)
            d_t2s, _ = tree_src.query(self.target_pc, k=1, workers=-1)
            self._nn_cache = (d_s2t, d_t2s)
        return self._nn_cache

    @staticmethod
    def _implicit_polydata_distance(source, target):
        if not isinstance(source, vtk.vtkPolyData) or not isinstance(target, vtk.vtkPolyData):
            raise TypeError("Both source and target must be vtkPolyData instances.")

        implicit_dist = vtk.vtkImplicitPolyDataDistance()
        implicit_dist.SetInput(target)
        num_pts = source.GetNumberOfPoints()

        # Prefer VTK array overload when available, falling back to scalar calls.
        points_arr = source.GetPoints().GetData()
        out_arr = vtk.vtkFloatArray()
        out_arr.SetNumberOfTuples(num_pts)
        try:
            implicit_dist.EvaluateFunction(points_arr, out_arr)
            return np.abs(vtk_to_numpy(out_arr))
        except TypeError:
            distances = np.empty(num_pts, dtype=np.float64)
            for idx in range(num_pts):
                distances[idx] = implicit_dist.EvaluateFunction(source.GetPoint(idx))
            return np.abs(distances)

    @staticmethod
    def calculate_emd(point_cloud_1, point_cloud_2):
        """Compute exact Earth Mover's Distance with uniform point weights."""
        n1, n2 = point_cloud_1.shape[0], point_cloud_2.shape[0]
        if n1 != n2:
            min_n = min(n1, n2)
            point_cloud_1 = point_cloud_1[np.random.choice(n1, min_n, replace=False)]
            point_cloud_2 = point_cloud_2[np.random.choice(n2, min_n, replace=False)]

        cost_matrix = ot.dist(point_cloud_1, point_cloud_2, metric="euclidean")
        n = len(point_cloud_1)
        weights = np.full((n,), 1.0 / n, dtype=np.float64)
        return ot.emd2(weights, weights, cost_matrix)

    def p2f_distance(self):
        return float(np.mean(self._implicit_polydata_distance(self.source, self.target)))

    def chamfer_distance(self):
        d_s2t, d_t2s = self._get_nn_distances()
        cd_l1 = float(np.mean(d_s2t) + np.mean(d_t2s))
        cd_l2 = float(np.sqrt(np.mean(d_s2t ** 2)) + np.sqrt(np.mean(d_t2s ** 2)))
        return cd_l1, cd_l2

    def hausdorff_distance(self):
        d_s2t, d_t2s = self._get_nn_distances()
        return max(float(np.max(d_s2t)), float(np.max(d_t2s)))

    def hausdorff_95_distance(self):
        d_s2t, d_t2s = self._get_nn_distances()
        return float(np.percentile(np.concatenate([d_t2s, d_s2t]), 95))

    def earth_mover_distance(self):
        return float(self.calculate_emd(self.source_pc, self.target_pc))

    def fscore(self, threshold_percentage=1):
        """Compute F-score using a percentage of the combined bounding-box diagonal."""
        d_s2t, d_t2s = self._get_nn_distances()
        min_pt = np.minimum(self.source_pc.min(axis=0), self.target_pc.min(axis=0))
        max_pt = np.maximum(self.source_pc.max(axis=0), self.target_pc.max(axis=0))
        diagonal = float(np.linalg.norm(max_pt - min_pt))
        threshold = (threshold_percentage / 100.0) * diagonal

        recall = float(np.mean(d_s2t < threshold))
        precision = float(np.mean(d_t2s < threshold))
        denom = precision + recall
        return 0.0 if denom == 0.0 else 2.0 * (precision * recall) / denom


def clip_polydata(polydata):
    """Clip a mesh to keep its upper one-quarter along the z-axis."""
    bounds = polydata.GetBounds()
    z_cut = bounds[5] - (bounds[5] - bounds[4]) / 4.0

    plane = vtk.vtkPlane()
    plane.SetOrigin(0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]), z_cut)
    plane.SetNormal(0.0, 0.0, 1.0)

    clipper = vtk.vtkClipPolyData()
    clipper.SetInputData(polydata)
    clipper.SetClipFunction(plane)
    clipper.Update()
    return clipper.GetOutput()


def clip_point_cloud(polydata):
    """Clip a point cloud to keep points in its upper one-quarter along the z-axis."""
    bounds = polydata.GetBounds()
    z_cut = bounds[5] - (bounds[5] - bounds[4]) / 4.0

    pts = vtk_to_numpy(polydata.GetPoints().GetData())
    kept = np.ascontiguousarray(pts[pts[:, 2] > z_cut])

    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(kept, deep=True))
    clipped = vtk.vtkPolyData()
    clipped.SetPoints(vtk_pts)
    return clipped


def rigid_registration(source, target, mode="rigid", max_iter=100):
    """Align source polydata to target polydata using ICP."""
    icp = vtk.vtkIterativeClosestPointTransform()
    icp.SetSource(source)
    icp.SetTarget(target)
    if mode == "rigid":
        icp.GetLandmarkTransform().SetModeToRigidBody()
    elif mode == "similarity":
        icp.GetLandmarkTransform().SetModeToSimilarity()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    icp.SetMaximumNumberOfIterations(max_iter)
    icp.Modified()
    icp.Update()

    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputData(source)
    tf.SetTransform(icp)
    tf.Update()
    return tf.GetOutput()


def get_point_polydata(polydata):
    """Return a copy of polydata containing only point coordinates."""
    out = vtk.vtkPolyData()
    out.SetPoints(polydata.GetPoints())
    return out


def add_vertex_cells(polydata):
    """Attach vertex cells to a point-only vtkPolyData using VTK's native filter."""
    glyph = vtk.vtkVertexGlyphFilter()
    glyph.SetInputData(polydata)
    glyph.Update()
    return glyph.GetOutput()


def _evaluate_pair(evaluator, compute_emd=False):
    cd_l1, cd_l2 = evaluator.chamfer_distance()
    metrics = {
        "p2f": evaluator.p2f_distance(),
        "hd": evaluator.hausdorff_distance(),
        "hd95": evaluator.hausdorff_95_distance(),
        "chamfer_l1": cd_l1,
        "chamfer_l2": cd_l2,
        "fscore": evaluator.fscore(),
    }
    if compute_emd:
        metrics["emd"] = evaluator.earth_mover_distance()
    return metrics


def run_evaluation(pred_root, gt_affected_root, gt_unaffected_root, save_dir=None, compute_emd=False):
    """Evaluate predicted femur shapes against affected ground truth and unaffected baseline."""
    pred_paths = sorted(
        glob(os.path.join(pred_root, "*femur_predicted.vtk"))
        + glob(os.path.join(pred_root, "*femur_predicted.obj"))
    )
    if not pred_paths:
        print(f"No prediction files found in {pred_root}")
        return

    norm_pred_root = os.path.normpath(pred_root)
    save_dir = save_dir or os.path.join(os.path.dirname(norm_pred_root), "evaluation")
    out_dir = os.path.join(save_dir, "cut_pc")
    os.makedirs(out_dir, exist_ok=True)

    eval_rows = {}
    baseline_rows = {}

    for pred_path in pred_paths:
        name = os.path.basename(pred_path).split("_")[0]
        gt_affected_path = os.path.join(gt_affected_root, name, "femur_rreg.vtk")
        gt_unaffected_path = os.path.join(gt_unaffected_root, name, "femur_rreg.vtk")

        affected_mesh = clip_polydata(VtkHelper.poly_reader(gt_affected_path).GetOutput())
        unaffected_mesh = clip_point_cloud(get_point_polydata(VtkHelper.poly_reader(gt_unaffected_path).GetOutput()))
        pred_mesh = clip_point_cloud(get_point_polydata(VtkHelper.poly_reader(pred_path).GetOutput()))

        registered_pred = rigid_registration(add_vertex_cells(pred_mesh), affected_mesh)
        registered_unaffected = rigid_registration(add_vertex_cells(unaffected_mesh), affected_mesh)

        eval_rows[name] = _evaluate_pair(Evaluator(registered_pred, affected_mesh), compute_emd=compute_emd)
        baseline_rows[name] = _evaluate_pair(Evaluator(registered_unaffected, affected_mesh), compute_emd=compute_emd)

    eval_df = pd.DataFrame.from_dict(eval_rows, orient="index")
    eval_df.loc["mean"] = eval_df.mean()
    eval_df.to_excel(os.path.join(out_dir, f"{os.path.basename(norm_pred_root)}_evaluation.xlsx"))

    baseline_df = pd.DataFrame.from_dict(baseline_rows, orient="index")
    baseline_df.loc["mean"] = baseline_df.mean()
    baseline_df.to_excel(os.path.join(out_dir, "input_output_evaluation.xlsx"))
    print(f"Saved evaluation sheets for {len(pred_paths)} cases to {out_dir}")


def simple_evaluation(args):
    """Run evaluation using paths derived from training CLI arguments."""
    pred_root = os.path.join(args.info_root, "outputs", args.exp_name, f"reconstructed_shape_{args.inr_model}")
    gt_affected_root = os.path.join(args.data_root, "affected")
    gt_unaffected_root = os.path.join(args.data_root, "unaffected")
    run_evaluation(
        pred_root=pred_root,
        gt_affected_root=gt_affected_root,
        gt_unaffected_root=gt_unaffected_root,
        compute_emd=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate predicted femur surface meshes against ground truth")
    parser.add_argument("--pred_root", type=str, required=True, help="Directory with predicted '*femur_predicted.vtk' files")
    parser.add_argument("--gt_affected_root", type=str, required=True, help="Directory with affected ground-truth meshes")
    parser.add_argument("--gt_unaffected_root", type=str, required=True, help="Directory with unaffected baseline meshes")
    parser.add_argument("--save_dir", type=str, default=None, help="Output directory (defaults to sibling 'evaluation')")
    parser.add_argument("--compute_emd", action="store_true", help="Also compute Earth Mover's Distance (slower)")
    args = parser.parse_args()

    run_evaluation(
        pred_root=args.pred_root,
        gt_affected_root=args.gt_affected_root,
        gt_unaffected_root=args.gt_unaffected_root,
        save_dir=args.save_dir,
        compute_emd=args.compute_emd,
    )


if __name__ == "__main__":
    main()
