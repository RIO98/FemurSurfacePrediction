import argparse
import os
from glob import glob

import numpy as np
import scipy
from scipy.spatial.distance import directed_hausdorff
import ot
import pandas as pd
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from src.utils.VtkHelper import VtkHelper


class Evaluator:
    def __init__(self, source, target):
        self.source = source
        self.target = target
        self.source_pc = vtk_to_numpy(source.GetPoints().GetData())
        self.target_pc = vtk_to_numpy(target.GetPoints().GetData())

    @staticmethod
    def _implicit_polydata_distance(source, target):
        assert (isinstance(source, vtk.vtkPolyData))
        assert (isinstance(target, vtk.vtkPolyData))

        distances = []

        implicit_polydata_distance = vtk.vtkImplicitPolyDataDistance()
        implicit_polydata_distance.SetInput(target)
        num = source.GetNumberOfPoints()

        # evaluate the signed distance function
        for pointId in range(num):
            p = source.GetPoint(pointId)
            signed_distance = implicit_polydata_distance.EvaluateFunction(p)
            distances.append(signed_distance)

        return np.abs(distances)

    @staticmethod
    def calculate_emd(point_cloud_1, point_cloud_2):
        # Ensure both point clouds have the same number of points by sampling or padding
        n1 = point_cloud_1.shape[0]
        n2 = point_cloud_2.shape[0]
        if n1 != n2:
            # Handle the case where point clouds have different numbers of points
            min_n = min(n1, n2)
            point_cloud_1 = point_cloud_1[np.random.choice(n1, min_n, replace=False)]
            point_cloud_2 = point_cloud_2[np.random.choice(n2, min_n, replace=False)]

        # Compute cost matrix between the two point clouds
        cost_matrix = ot.dist(point_cloud_1, point_cloud_2, metric='euclidean')

        # Uniform distribution on each point cloud
        a, b = np.ones((len(point_cloud_1),)) / len(point_cloud_1), np.ones((len(point_cloud_2),)) / len(point_cloud_2)

        # Calculate EMD
        emd_distance = ot.emd2(a, b, cost_matrix)

        return emd_distance

    def p2f_distance(self):
        return np.mean(self._implicit_polydata_distance(self.source, self.target))

    def chamfer_distance(self):
        # Calculate pairwise distance between points in A and B
        dist_matrix = scipy.spatial.distance.cdist(self.source_pc, self.target_pc, 'euclidean')
        # For each point in A, find the closest point in B and vice versa
        min_dist_a_to_b = np.min(dist_matrix, axis=1)
        min_dist_b_to_a = np.min(dist_matrix, axis=0)
        # Calculate Chamfer Distance
        cd = np.mean(min_dist_a_to_b) + np.mean(min_dist_b_to_a)
        # Calculate Chamfer Distance L2
        cd_l2 = np.sqrt(np.mean(min_dist_a_to_b ** 2)) + np.sqrt(np.mean(min_dist_b_to_a ** 2))
        return cd, cd_l2

    def hausdorff_distance(self):
        # Calculate directed Hausdorff distances
        hausdorff_A_to_B = directed_hausdorff(self.source_pc, self.target_pc)[0]
        hausdorff_B_to_A = directed_hausdorff(self.target_pc, self.source_pc)[0]
        # Max of directed distances is the Hausdorff distance
        hd = max(hausdorff_A_to_B, hausdorff_B_to_A)
        return hd

    def hausdorff_95_distance(self):
        dist_matrix = scipy.spatial.distance.cdist(self.source_pc, self.target_pc, 'euclidean')
        H95 = np.percentile(np.concatenate([np.min(dist_matrix, axis=0), np.min(dist_matrix, axis=1)]), 95)
        return H95

    def earth_mover_distance(self):
        return self.calculate_emd(self.source_pc, self.target_pc)

    def fscore(self, threshold_percentage=1):
        # Combine both point clouds to find the overall bounding box
        combined_pc = np.vstack((self.source_pc, self.target_pc))

        # Calculate the bounding box
        min_point = np.min(combined_pc, axis=0)
        max_point = np.max(combined_pc, axis=0)

        # Calculate the diagonal length of the bounding box
        diagonal_length = np.sqrt(np.sum((max_point - min_point) ** 2))

        # Calculate the actual threshold based on the percentage of the diagonal length
        threshold = (threshold_percentage / 100.0) * diagonal_length

        dist_matrix = scipy.spatial.distance.cdist(self.source_pc, self.target_pc, 'euclidean')

        recall = np.mean(np.min(dist_matrix, axis=1) < threshold)
        precision = np.mean(np.min(dist_matrix, axis=0) < threshold)
        F = 2 * (precision * recall) / (precision + recall)
        return F


def clip_polydata(polydata):
    # Compute the bounds of the mesh to find its height
    bounds = polydata.GetBounds()  # Returns (xmin, xmax, ymin, ymax, zmin, zmax)
    height = bounds[5] - bounds[4]  # zmax - zmin

    # Calculate the z-coordinate for the cutting plane: 1/4 down from the top
    z_cut = bounds[5] - height / 4

    # Define the cutting plane at the calculated z-coordinate, cutting along the z-axis
    plane = vtk.vtkPlane()
    plane.SetOrigin(bounds[0] + (bounds[1] - bounds[0]) / 2, bounds[2] + (bounds[3] - bounds[2]) / 2, z_cut)
    plane.SetNormal(0, 0, 1)  # Normal pointing along the z-axis

    # Clip the mesh with the plane
    clipper = vtk.vtkClipPolyData()
    clipper.SetInputData(polydata)
    clipper.SetClipFunction(plane)
    clipper.Update()

    return clipper.GetOutput()


def clip_point_cloud(polydata):
    # Compute the bounds of the point cloud to find its height
    bounds = polydata.GetBounds()  # Returns (xmin, xmax, ymin, ymax, zmin, zmax)
    height = bounds[5] - bounds[4]  # zmax - zmin

    # Calculate the z-coordinate for the cutting plane: 1/4 down from the top
    z_cut = bounds[5] - height / 4

    # Define the cutting plane at the calculated z-coordinate, cutting along the z-axis
    plane = vtk.vtkPlane()
    plane.SetOrigin(0, 0, z_cut)
    plane.SetNormal(0, 0, 1)  # Normal pointing along the z-axis

    # Filter points based on the plane
    clippedPoints = vtk.vtkPoints()
    clippedPolyData = vtk.vtkPolyData()
    pointArray = polydata.GetPoints()

    for i in range(pointArray.GetNumberOfPoints()):
        point = pointArray.GetPoint(i)
        # If the point is above the plane (on the positive side), add it to clippedPoints
        if plane.EvaluateFunction(point) > 0:  # Adjust the sign as needed based on desired side of the plane
            clippedPoints.InsertNextPoint(point)

    clippedPolyData.SetPoints(clippedPoints)
    return clippedPolyData  # Make sure to return the clipped vtkPolyData


def rigid_registration(source, target, mode="rigid", max_iter=100):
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

    # apply the transform
    m = vtk.vtkMatrix4x4()
    icp.GetMatrix(m)

    icp_transform_filter = vtk.vtkTransformPolyDataFilter()
    icp_transform_filter.SetInputData(source)
    icp_transform_filter.SetTransform(icp)
    icp_transform_filter.Update()
    registered = icp_transform_filter.GetOutput()

    return registered


def get_point_polydata(polydata):
    points = polydata.GetPoints()
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    return polydata


def add_vertex_cells(polydata):
    """
    Adds vertex cells to a vtkPolyData object that only contains points.
    This allows certain VTK algorithms to work on point clouds that lack connectivity information.

    Parameters:
    - polydata: vtk.vtkPolyData, a point cloud with only point data and no cells.

    Returns:
    - vtk.vtkPolyData, the same point cloud but with added vertex cells.
    """
    points = polydata.GetPoints()
    num_points = points.GetNumberOfPoints()

    # Create an array of vertex cells
    vertices = vtk.vtkCellArray()

    for i in range(num_points):
        vertex = vtk.vtkVertex()
        vertex.GetPointIds().SetId(0, i)
        vertices.InsertNextCell(vertex)

    # Add the vertices to the polydata
    polydata_with_cells = vtk.vtkPolyData()
    polydata_with_cells.SetPoints(points)
    polydata_with_cells.SetVerts(vertices)

    return polydata_with_cells


def simple_evaluation(args):
    pred_root = fr"/Your/Path/to/Data/femur_{args.fold}/outputs/{args.exp_name}/reconstructed_shape_{args.inr_model}"
    gt_affected_root = r"/Your/Path/to/Data/registered/affected"
    gt_unaffected_root = r"/Your/Path/to/Data/registered/unaffected"

    pred_paths = glob(os.path.join(pred_root, '*femur_predicted.vtk')) + glob(
        os.path.join(pred_root, '*femur_predicted.obj'))

    save_dir = pred_root.replace(os.path.basename(pred_root), "evaluation")
    os.makedirs(save_dir, exist_ok=True)
    eval_df = pd.DataFrame()
    input_output_df = pd.DataFrame()

    for pred_path in pred_paths:
        name = os.path.basename(pred_path).split('_')[0]
        gt_affected_path = os.path.join(gt_affected_root, name, "femur_rreg.vtk")
        gt_unaffected_path = os.path.join(gt_unaffected_root, name, "femur_rreg.vtk")

        affected_mesh = VtkHelper.poly_reader(gt_affected_path).GetOutput()
        unaffected_mesh = get_point_polydata(VtkHelper.poly_reader(gt_unaffected_path).GetOutput())
        pred_mesh = get_point_polydata(VtkHelper.poly_reader(pred_path).GetOutput())

        print("data loaded")

        # Cut the mesh
        affected_mesh = clip_polydata(affected_mesh)
        unaffected_mesh = clip_point_cloud(unaffected_mesh)
        pred_mesh = clip_point_cloud(pred_mesh)

        print("data clipped")

        # align the reconstructed surface to the affected ground truth
        registered_pred = rigid_registration(add_vertex_cells(pred_mesh), affected_mesh)
        registered_unaffected = rigid_registration(add_vertex_cells(unaffected_mesh), affected_mesh)

        print("data registered")

        evaluator_affected = Evaluator(registered_pred, affected_mesh)
        evaluator_unaffected = Evaluator(registered_unaffected, affected_mesh)

        p2f_input = evaluator_unaffected.p2f_distance()
        chamferl1_input, chamferl2_input = evaluator_unaffected.chamfer_distance()
        hd_input = evaluator_unaffected.hausdorff_distance()
        hd95_input = evaluator_unaffected.hausdorff_95_distance()
        fscore_input = evaluator_unaffected.fscore()
        emd_input = evaluator_unaffected.earth_mover_distance()

        p2f_p = evaluator_affected.p2f_distance()
        chamferl1_p, chamferl2_p = evaluator_affected.chamfer_distance()
        hd_p = evaluator_affected.hausdorff_distance()
        hd95_p = evaluator_affected.hausdorff_95_distance()
        fscore_p = evaluator_affected.fscore()
        emd_p = evaluator_affected.earth_mover_distance()

        # if assd_input > 1:
        input_output_df.loc[name, "p2f"] = p2f_input
        input_output_df.loc[name, "hd"] = hd_input
        input_output_df.loc[name, "hd95"] = hd95_input
        input_output_df.loc[name, "chamfer_l1"] = chamferl1_input
        input_output_df.loc[name, "chamfer_l2"] = chamferl2_input
        input_output_df.loc[name, "fscore"] = fscore_input
        input_output_df.loc[name, "emd"] = emd_input
        eval_df.loc[name, "p2f"] = p2f_p
        eval_df.loc[name, "hd"] = hd_p
        eval_df.loc[name, "hd95"] = hd95_p
        eval_df.loc[name, "chamfer_l1"] = chamferl1_p
        eval_df.loc[name, "chamfer_l2"] = chamferl2_p
        eval_df.loc[name, "fscore"] = fscore_p
        eval_df.loc[name, "emd"] = emd_p

    eval_df.loc["mean", "p2f"] = eval_df["p2f"].mean()
    eval_df.loc["mean", "hd"] = eval_df["hd"].mean()
    eval_df.loc["mean", "hd95"] = eval_df["hd95"].mean()
    eval_df.loc["mean", "chamfer_l1"] = eval_df["chamfer_l1"].mean()
    eval_df.loc["mean", "chamfer_l2"] = eval_df["chamfer_l2"].mean()
    eval_df.loc["mean", "fscore"] = eval_df["fscore"].mean()
    eval_df.loc["mean", "emd"] = eval_df["emd"].mean()
    os.makedirs(os.path.join(save_dir, "cut_pc"), exist_ok=True)
    eval_df.to_excel(os.path.join(save_dir, "cut_pc", f"{os.path.basename(pred_root)}_evaluation.xlsx"))

    input_output_df.loc["mean", "p2f"] = input_output_df["p2f"].mean()
    input_output_df.loc["mean", "hd"] = input_output_df["hd"].mean()
    input_output_df.loc["mean", "hd95"] = input_output_df["hd95"].mean()
    input_output_df.loc["mean", "chamfer_l1"] = input_output_df["chamfer_l1"].mean()
    input_output_df.loc["mean", "chamfer_l2"] = input_output_df["chamfer_l2"].mean()
    input_output_df.loc["mean", "fscore"] = input_output_df["fscore"].mean()
    input_output_df.loc["mean", "emd"] = input_output_df["emd"].mean()
    input_output_df.to_excel(os.path.join(save_dir, "cut_pc", "input_output_evaluation.xlsx"))


def main():
    parser = argparse.ArgumentParser(description="Evaluate predicted femur surface meshes against ground truth")
    parser.add_argument("--pred_root", type=str, required=True, help="Directory containing predicted '*femur_predicted.vtk' files")
    parser.add_argument("--gt_affected_root", type=str, required=True, help="Directory containing affected ground-truth femur meshes")
    parser.add_argument("--gt_unaffected_root", type=str, required=True, help="Directory containing unaffected baseline femur meshes")
    parser.add_argument("--save_dir", type=str, default=None, help="Output directory for evaluation Excel sheets; defaults to sibling 'evaluation' directory")
    args = parser.parse_args()

    pred_root = args.pred_root
    gt_affected_root = args.gt_affected_root
    gt_unaffected_root = args.gt_unaffected_root

    pred_paths = glob(os.path.join(pred_root, '*femur_predicted.vtk'))

    save_dir = args.save_dir or os.path.join(os.path.dirname(os.path.normpath(pred_root)), "evaluation")
    os.makedirs(save_dir, exist_ok=True)
    eval_df = pd.DataFrame()
    input_output_df = pd.DataFrame()

    for pred_path in pred_paths:
        name = os.path.basename(pred_path).split('_')[0]
        gt_affected_path = os.path.join(gt_affected_root, name, "femur_rreg.vtk")
        gt_unaffected_path = os.path.join(gt_unaffected_root, name, "femur_rreg.vtk")

        affected_mesh = VtkHelper.poly_reader(gt_affected_path).GetOutput()
        unaffected_mesh = get_point_polydata(VtkHelper.poly_reader(gt_unaffected_path).GetOutput())
        pred_mesh = get_point_polydata(VtkHelper.poly_reader(pred_path).GetOutput())

        print("data loaded")

        # Cut the mesh
        affected_mesh = clip_polydata(affected_mesh)
        unaffected_mesh = clip_point_cloud(unaffected_mesh)
        pred_mesh = clip_point_cloud(pred_mesh)

        print("data clipped")

        # align the reconstructed surface to the affected ground truth
        registered_pred = rigid_registration(add_vertex_cells(pred_mesh), affected_mesh)
        registered_unaffected = rigid_registration(add_vertex_cells(unaffected_mesh), affected_mesh)

        print("data registered")

        evaluator_affected = Evaluator(registered_pred, affected_mesh)
        evaluator_unaffected = Evaluator(registered_unaffected, affected_mesh)

        p2f_input = evaluator_unaffected.p2f_distance()
        chamferl1_input, chamferl2_input = evaluator_unaffected.chamfer_distance()
        hd_input = evaluator_unaffected.hausdorff_distance()
        hd95_input = evaluator_unaffected.hausdorff_95_distance()
        fscore_input = evaluator_unaffected.fscore()
        # emd_input = evaluator_unaffected.earth_mover_distance()

        p2f_p = evaluator_affected.p2f_distance()
        chamferl1_p, chamferl2_p = evaluator_affected.chamfer_distance()
        hd_p = evaluator_affected.hausdorff_distance()
        hd95_p = evaluator_affected.hausdorff_95_distance()
        fscore_p = evaluator_affected.fscore()
        # emd_p = evaluator_affected.earth_mover_distance()

        # if assd_input > 1:
        input_output_df.loc[name, "p2f"] = p2f_input
        input_output_df.loc[name, "hd"] = hd_input
        input_output_df.loc[name, "hd95"] = hd95_input
        input_output_df.loc[name, "chamfer_l1"] = chamferl1_input
        input_output_df.loc[name, "chamfer_l2"] = chamferl2_input
        input_output_df.loc[name, "fscore"] = fscore_input
        # input_output_df.loc[name, "emd"] = emd_input
        eval_df.loc[name, "p2f"] = p2f_p
        eval_df.loc[name, "hd"] = hd_p
        eval_df.loc[name, "hd95"] = hd95_p
        eval_df.loc[name, "chamfer_l1"] = chamferl1_p
        eval_df.loc[name, "chamfer_l2"] = chamferl2_p
        eval_df.loc[name, "fscore"] = fscore_p
        # eval_df.loc[name, "emd"] = emd_p

    eval_df.loc["mean", "p2f"] = eval_df["p2f"].mean()
    eval_df.loc["mean", "hd"] = eval_df["hd"].mean()
    eval_df.loc["mean", "hd95"] = eval_df["hd95"].mean()
    eval_df.loc["mean", "chamfer_l1"] = eval_df["chamfer_l1"].mean()
    eval_df.loc["mean", "chamfer_l2"] = eval_df["chamfer_l2"].mean()
    eval_df.loc["mean", "fscore"] = eval_df["fscore"].mean()
    # eval_df.loc["mean", "emd"] = eval_df["emd"].mean()
    os.makedirs(os.path.join(save_dir, "cut_pc"), exist_ok=True)
    eval_df.to_excel(os.path.join(save_dir, "cut_pc", f"{os.path.basename(pred_root)}_evaluation.xlsx"))

    input_output_df.loc["mean", "p2f"] = input_output_df["p2f"].mean()
    input_output_df.loc["mean", "hd"] = input_output_df["hd"].mean()
    input_output_df.loc["mean", "hd95"] = input_output_df["hd95"].mean()
    input_output_df.loc["mean", "chamfer_l1"] = input_output_df["chamfer_l1"].mean()
    input_output_df.loc["mean", "chamfer_l2"] = input_output_df["chamfer_l2"].mean()
    input_output_df.loc["mean", "fscore"] = input_output_df["fscore"].mean()
    # input_output_df.loc["mean", "emd"] = input_output_df["emd"].mean()
    input_output_df.to_excel(os.path.join(save_dir, "cut_pc", "input_output_evaluation.xlsx"))


if __name__ == '__main__':
    main()
