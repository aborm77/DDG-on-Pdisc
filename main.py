# -*- coding: utf-8 -*-
"""
Main file that allows one to plot K-surfaces and their underlying Chebyshev nets
on the Poincaré disk and sphere. Defaults to plotting the Poincaré disk and the
K-surface as an asymptotic coordinate wireframe.

Implements the geometric operations underlying the discrete K-surface construction
described in:

    Shearman, T. L. and Venkataramani, S. C. (2021). Distributed branch points and
    the shape of elastic surfaces with constant negative curvature. Journal of
    Nonlinear Science, 31(1), 13.

Author: Ari Bormanis
"""
import classes
import mesh
import vis
import math_functions as mf
import numpy as np
import argparse


def _make_tiling_transforms(n):
    """Build the 2n transform functions for a full disk tiling with phi0 = pi/n.

    Even-index copies are pure rotations around the z-axis; odd-index copies
    additionally reflect through the xy-plane (z -> -z) before rotating.
    """
    transforms = []
    for k in range(2 * n):
        angle = k * np.pi / n
        ca, sa = np.cos(angle), np.sin(angle)
        ref = (k % 2 == 1)

        def make_t(ca=ca, sa=sa, ref=ref):
            def t(pts):
                out = pts.copy()
                if ref:
                    out[:, 2] = -out[:, 2]
                x = ca * out[:, 0] - sa * out[:, 1]
                y = sa * out[:, 0] + ca * out[:, 1]
                out[:, 0] = x
                out[:, 1] = y
                return out
            return t

        transforms.append((make_t(), ref))
    return transforms


def _prune_trees(sol_grid, surf_grid, R):
    """NaN-mask every grid point whose geodesic distance from the origin is >= R.

    Walks the Sol_grid and Surf_grid trees in parallel (they share the same
    topology) so the same spatial mask applies to both the Poincaré disk plot
    and the R³ surface/mesh.

    When surf_grid.check=True the normal field was transposed during Surf_grid
    construction, so surf_grid.grid[i, j] corresponds to sol_grid.grid[j, i].
    We account for this by swapping the surface indices in that case.
    """
    for i in range(sol_grid.rows):
        for j in range(sol_grid.cols):
            xy = sol_grid.grid[i, j, :2]
            if not np.any(np.isnan(xy)) and mf.geo_dist(xy) > R:
                sol_grid.grid[i, j, :] = np.nan
                si, sj = (j, i) if surf_grid.check else (i, j)
                surf_grid.grid[si, sj, :] = np.nan
    for bd in (sol_grid.xbd, sol_grid.ybd):
        for k in range(len(bd)):
            xy = bd[k, :2]
            if not np.any(np.isnan(xy)) and mf.geo_dist(xy) > R:
                bd[k, :] = np.nan
    if sol_grid.children is not None:
        for sol_child, surf_child in zip(sol_grid.children, surf_grid.children):
            _prune_trees(sol_child, surf_child, R)

def main():
    parser = argparse.ArgumentParser(
        description='Generate branched discrete K-surfaces.')

    # Geometry / solver
    parser.add_argument('--phi0', '-p', type=float, default=np.pi/3)
    parser.add_argument('--cutoff', '-c', type=float, default=2.1)
    parser.add_argument('--radius', '-R', type=float, default=2.5)
    parser.add_argument('--separation', '-s', type=float, default=0.1)
    parser.add_argument('--bp_algorithm', '-bp', type=str, default='bp1',
                        choices=['bp1', 'bp2'])

    # Energy
    parser.add_argument('--energy', action='store_true',
                        help='compute discrete Willmore energy per quad and color the surface')

    # Pruning
    parser.add_argument('--prune', action='store_true',
                        help='hide all points with geodesic radius >= R')

    # Full tiling
    parser.add_argument('--full', type=int, default=None, metavar='N',
                        help='tile the surface 2N times to fill the hyperbolic disk (use with phi0=pi/N)')

    # Which plots to show (Pdisc and surface are always shown)
    parser.add_argument('--arc', action='store_true',
                        help='also show the spherical arc plot')
    # Pdisc_plot options
    parser.add_argument('--plt_pts', action='store_true')
    parser.add_argument('--no_lines', dest='plt_lines', action='store_false')
    parser.add_argument('--no_bps', dest='plt_bps', action='store_false')
    parser.add_argument('--plt_colors', action='store_true')
    parser.add_argument('--no_bds', dest='plt_bds', action='store_false')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--f_name', type=str, default=None)
    parser.add_argument('--pt_size', type=int, default=10)
    parser.add_argument('--rev', action='store_true')
    parser.set_defaults(plt_lines=True, plt_bps=True, plt_bds=True)

    # Arc_plot options
    parser.add_argument('--no_depth_dis', dest='depth_dis', action='store_false')
    parser.set_defaults(depth_dis=True)

    # Surf_plot options
    parser.add_argument('--plt_surf_mesh', dest='plt_surf', action='store_true',
                        help='show the solid surface mesh')
    parser.add_argument('--no_wireframe', dest='plt_wireframe', action='store_false',
                        help='hide the u/v wireframe lines')
    parser.set_defaults(plt_surf=False, plt_wireframe=True)
    parser.add_argument('--save_surf', dest='save_surf', action='store_true',
                        help='saves the surface, defaults to vtk')
    parser.add_argument('--f_name_surf', type=str, default='test',
                        help='file name for the surface')
    parser.add_argument('--f_type_surf', type=str, default='vtk',
                        help='file name type surface, choices: vkt, vtp, stl, obj')
    parser.set_defaults(save_surf=False)
    parser.add_argument('--load_surf', type=str, default=None,
                        help='path to a saved mesh file to load and plot directly')

    # 3D printing (requires Blender)
    parser.add_argument('--3d', dest='three_d', action='store_true',
                        help='after plotting, save a watertight 3D-printable STL '
                             '(requires Blender)')
    parser.add_argument('--f_name_3d', type=str, default='test',
                        help='file name for the 3D-printable STL, saved to meshes/print_ready/')
    parser.add_argument('--size_3d', type=float, default=100.0,
                        help='largest dimension of the 3D print, in mm')
    parser.add_argument('--thickness_3d', type=float, default=1.5,
                        help='wall thickness of the 3D print, in mm')
    parser.add_argument('--blender', type=str, default=None,
                        help='path to the Blender executable (default: $BLENDER, '
                             'PATH, then standard install locations)')

    args = parser.parse_args()

    if args.three_d:
        # Fail before the (possibly long) pipeline and plots if Blender is missing
        blender = mesh.find_blender(args.blender)
        name_3d = args.f_name_3d[:-4] if args.f_name_3d.lower().endswith('.stl') else args.f_name_3d
        path_3d = f'meshes/print_ready/{name_3d}.stl'

    def save_3d(surf):
        surf.save_print(path_3d, size=args.size_3d,
                        thickness=args.thickness_3d, blender=blender)

    if args.load_surf:
        loaded = mesh.Surf_create.load(args.load_surf)
        vis.Surf_plot(loaded, plt_bps=args.plt_bps,
                      plt_surf=True, plt_wireframe=False, plt_bds=False)
        if args.three_d:
            save_3d(loaded)
        return

    # If you are viewing this in an IDE you can change the main parameters here
    if args.full is None:
        phi0 = args.phi0
    else:
        phi0 = np.pi / args.full
    cutoff = args.cutoff
    R = args.radius
    sep = args.separation
    jeff = classes.Sol_tree(phi0, cutoff, R, sep, energy=args.energy)

    # Interesting params for bp2
    # phi0 = np.pi/6
    # cutoff = 3 * phi0
    # R = 2.5
    # sep = 0.1

    if args.bp_algorithm == 'bp1':
        jeff.bp1()
    else:
        jeff.bp2()

    norman = classes.Norm_tree(jeff)
    sherman = classes.Surf_tree(norman)
    if args.prune:
        _prune_trees(jeff.base, sherman.base, R)

    vis.Pdisc_plot(jeff.base,
                   plt_pts=args.plt_pts, plt_lines=args.plt_lines,
                   plt_bps=args.plt_bps, plt_colors=args.plt_colors,
                   plt_bds=args.plt_bds, save=args.save,
                   f_name=args.f_name, pt_size=args.pt_size, rev=args.rev)

    if args.arc:
        vis.Arc_plot(norman.norms_base,
                     plt_bps=args.plt_bps, plt_bds=args.plt_bds,
                     depth_dis=args.depth_dis)
    if args.save_surf:
        f_path = f'meshes/{args.f_name_surf}.{args.f_type_surf}'
    else:
        f_path = None
    tiling_transforms = _make_tiling_transforms(args.full) if args.full is not None else None
    surf_plot = vis.Surf_plot(sherman.base,
                              plt_bps=args.plt_bps, plt_bds=args.plt_bds,
                              plt_surf=args.plt_surf,
                              plt_wireframe=args.plt_wireframe and not args.energy,
                              save_path=f_path, tiling_transforms=tiling_transforms,
                              sol_grid=jeff.base if args.energy else None,
                              plt_energy=args.energy)
    if args.three_d:
        # surf_plot.surf is the full mesh (pruned/tiled) that was just shown
        save_3d(surf_plot.surf)

if __name__ == '__main__':
    main()
