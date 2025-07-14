import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk


class VtkHelper:
    '''
    This is a helper class to handle vtk operations including reading and writing polygons.
    '''

    @staticmethod
    def append_encoded(inlist, new_el, encoder='ascii'):
        if isinstance(new_el, str):
            inlist.append(new_el.encode(encoder))
        elif isinstance(new_el, np.ndarray):
            line = ' '.join([str(el) for el in new_el]) + ' '
            inlist.append(line.encode(encoder))

    @staticmethod
    def poly_writer(polyreader, fpath):
        '''
        This function saves polygon data.
        Inputs:
            polyreader: vtkPolyDataReader object
            fpath     : output file path
        '''
        print(fpath)
        ext = fpath.split(".")[-1].lower()  # ensure extension is always in lower case
        print(ext)

        writers = {
            "vtk": vtk.vtkPolyDataWriter,
            "vtp": vtk.vtkPolyDataWriter,
            "fib": vtk.vtkPolyDataWriter,
            "ply": vtk.vtkPLYWriter,
            "stl": vtk.vtkSTLWriter,
            "xml": vtk.vtkXMLPolyDataWriter,
            "obj": lambda: raise_(ValueError('mni obj or Wavefront obj ?'))
        }
        writer = writers.get(ext, lambda: raise_(ValueError("Extension {} not supported".format(ext))))()

        writer.SetFileName(fpath)
        writer.SetFileTypeToBinary()
        writer.SetInputData(polyreader.GetOutput())
        writer.Update()
        writer.Write()

    @staticmethod
    def legacy_poly_writer(VtkHelper, vertices, faces, fpath):
        '''
        Function to save polygon data in legacy VTK format.
        Inputs:
            vertices: numpy array including vertices (x,y,z)
            faces   : numpy array inluding faces (3, p1_index, p2_index, p3_index)
            fpath     : output file path
        Outputs:
            None
        '''
        ext = fpath.split(".")[-1]
        if ext == "vtk":
            vtk_file = []
            VtkHelper.append_encoded(vtk_file, "# vtk DataFile Version 3.0")
            VtkHelper.append_encoded(vtk_file, "vtk output by custom writer")
            VtkHelper.append_encoded(vtk_file, "ASCII")
            VtkHelper.append_encoded(vtk_file, "DATASET POLYDATA")
            num_vertices = len(vertices)
            num_faces = int(len(faces) / 4)
            VtkHelper.append_encoded(vtk_file, "POINTS %s float" % (num_vertices))
            for i in range(0, num_vertices, 3):
                VtkHelper.append_encoded(vtk_file, np.concatenate(vertices[i:i + 3]))
            VtkHelper.append_encoded(vtk_file, "\r\nPOLYGONS %s %s" %
                                (num_faces, len(faces)))
            for i in range(0, len(faces), 4):
                VtkHelper.append_encoded(vtk_file, faces[i:i + 4])
            VtkHelper.append_encoded(vtk_file, "\r\n".encode('ascii'))
            VtkHelper.append_encoded(vtk_file, "\r\nCELL_DATA %s" % (num_faces))
            VtkHelper.append_encoded(vtk_file, "POINT_DATA %s" % (num_vertices))
            with open(fpath, mode='wb') as f:
                f.writelines(["%s\r\n".encode('ascii') % line for line in vtk_file])
        else:
            raise "extesnion %s not supported. Use PolyWriter" % (ext)

    @staticmethod
    def poly_reader(file_name):
        '''
        This function reads polygon data based on the file type.
        Input:
            file_name: file path
        Output:
            reader: vtk reader object
        '''
        file_extension = file_name.split(".")[-1].lower()

        readers = {
            "vtk": vtk.vtkPolyDataReader,
            "vtp": vtk.vtkPolyDataReader,
            "fib": vtk.vtkPolyDataReader,
            "ply": vtk.vtkPLYReader,
            "stl": vtk.vtkSTLReader,
            "xml": vtk.vtkXMLPolyDataReader,
            "obj": vtk.vtkOBJReader
        }

        reader = readers.get(file_extension,
                             lambda: raise_(ValueError("polydata {} is not supported".format(file_extension))))()
        reader.SetFileName(file_name)
        reader.Update()

        print(file_name, 'Mesh', file_extension, 'Loaded')
        return reader

    @staticmethod
    def write_point_cloud(point_cloud, save_path):
        points = vtk.vtkPoints()
        for point in point_cloud:
            points.InsertNextPoint(point)

        poly_data = vtk.vtkPolyData()
        poly_data.SetPoints(points)
        writer = vtk.vtkPLYWriter()
        writer.SetFileName(save_path)
        writer.SetInputData(poly_data)
        writer.Write()

    @staticmethod
    def read_ply_vtk(filename):
        # Create reader
        reader = VtkHelper.poly_reader(filename)
        # Get the coordinates of points in the mesh
        vertices = np.array(reader.GetOutput().GetPoints().GetData())

        return vertices

    @staticmethod
    def read_vtk_mesh_points(file_path):
        # Create a reader for the .vtk file
        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(file_path)
        reader.Update()  # Read the .vtk file

        # Get the points from the .vtk file
        vtk_points = reader.GetOutput().GetPoints()

        # Check if the file has points
        if not vtk_points:
            return np.array([])  # Return an empty array if no points are found

        # Extract points as an n by 3 NumPy array
        num_points = vtk_points.GetNumberOfPoints()
        points = np.array([vtk_points.GetPoint(i) for i in range(num_points)])

        return points

    @staticmethod
    def replace_points_in_vtk_mesh(mesh, new_points):
        # Create a new vtkPoints object
        points = vtk.vtkPoints()
        for point in new_points:
            points.InsertNextPoint(point)

        # Set the new points in the mesh
        mesh.SetPoints(points)

        return mesh

    @staticmethod
    def decompose_polydata(surface):
        '''
        Function to decompose vtkPolyData object into vertices and faces
        Inputs:
            surface: vtkPolyData object
        Outputs:
            vs: vertices as numpy array
            fc: faces as numpy array
        '''
        if isinstance(surface, vtk.vtkAlgorithm):
            surface = surface.GetOutput()

        vertices = vtk_to_numpy(surface.GetPoints().GetData())
        faces = vtk_to_numpy(surface.GetPolys().GetData())

        return vertices, faces

    @staticmethod
    def create_new_mesh_from_vertices(vertices):
        vtk_points = vtk.vtkPoints()
        vtk_array = numpy_to_vtk(num_array=vertices, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_points.SetData(vtk_array)

        # Create a polydata object
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(vtk_points)

        # Apply a surface reconstruction algorithm
        # Here we use Delaunay 3D for simplicity. For more complex datasets, consider using other algorithms.
        delaunay = vtk.vtkDelaunay3D()
        # delaunay.SetTolerance(1e-4)
        delaunay.SetAlpha(7)
        delaunay.SetInputData(polydata)
        delaunay.Update()

        # Extract the surface
        surface_filter = vtk.vtkDataSetSurfaceFilter()
        surface_filter.SetInputConnection(delaunay.GetOutputPort())
        surface_filter.Update()

        return surface_filter

    @staticmethod
    def smooth_mesh(reader):
        # subdivisionFilter = vtk.vtkLoopSubdivisionFilter()
        # subdivisionFilter.SetInputData(mesh.GetOutput())
        # subdivisionFilter.SetNumberOfSubdivisions(2)  # Adjust the number of subdivisions as needed
        # subdivisionFilter.Update()

        smoothFilter = vtk.vtkSmoothPolyDataFilter()
        smoothFilter.SetInputData(reader.GetOutput())
        smoothFilter.SetNumberOfIterations(15)  # Adjust the number of iterations as needed
        smoothFilter.SetRelaxationFactor(0.1)  # Adjust the relaxation factor as needed
        smoothFilter.FeatureEdgeSmoothingOff()
        smoothFilter.BoundarySmoothingOn()
        smoothFilter.Update()

        return smoothFilter

    @staticmethod
    def clean_polygon(polyreader):
        cleaner = vtk.vtkCleanPolyData()
        cleaner.SetInputData(polyreader.GetOutput())
        cleaner.Update()

        return cleaner

    @staticmethod
    def fill_holes(polyreader, size=300):
        filler = vtk.vtkFillHolesFilter()
        filler.SetInputData(polyreader.GetOutput())
        filler.SetHoleSize(size)
        filler.Update()

        return filler

    @staticmethod
    def normalizer(polyreader):
        normalsFilter = vtk.vtkPolyDataNormals()
        normalsFilter.SetInputData(polyreader.GetOutput())
        normalsFilter.ComputePointNormalsOn()  # To compute normals at each point
        normalsFilter.ComputeCellNormalsOn()  # To compute normals for each cell
        normalsFilter.ConsistencyOn()  # To make normals consistent
        normalsFilter.AutoOrientNormalsOn()  # To automatically orient all normals outward
        normalsFilter.SplittingOff()  # To avoid splitting the mesh at sharp edges
        normalsFilter.Update()

        return normalsFilter


def raise_(ex):
    raise ex
