"""
Prepare thin STL surfaces for 3D printing, headlessly, in Blender.

Ported from batch_print_prep.py in the Mesh-Share repo. This script runs INSIDE
Blender (it imports bpy), so it is normally invoked for you by
`python main.py --3d` via mesh.Surf_create.save_print(). It can also be run by
hand.

For each input .stl it will:
  1. Import the mesh.
  2. Uniformly scale it so its largest dimension == --size (in mm).
  3. Recalculate normals so every face is wound the same way -- Solidify
     needs this to offset the whole surface in one direction.
  4. Add a Solidify modifier so the zero-thickness surface gets a real
     wall thickness of --thickness mm (centered on the surface).
  5. Recalculate normals again, now including the new rim faces.
  6. Export a watertight, print-ready .stl.

This does NOT modify the original files.

--------------------------------------------------------------------------
USAGE (from a normal terminal, NOT inside Blender):

  Single file (output is the exact path to write):
    blender --background --python print_prep.py -- \
        --input "raw.stl" --output "meshes/print_ready/raw.stl" \
        --size 100 --thickness 1.5

  Batch (input and output are folders; writes <name>_print.stl per input):
    blender --background --python print_prep.py -- \
        --input "<folder of source stls>" --output "<folder>" \
        --size 100 --thickness 1.5

Everything AFTER the lone "--" is passed to this script; everything before
it is consumed by Blender itself. On Windows, point at blender.exe, e.g.
"C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe".
--------------------------------------------------------------------------
"""

import bpy
import os
import sys
import glob


# ---- defaults (used if you don't pass CLI args) --------------------------
DEFAULTS = {
    "input":     ".",     # .stl file, or folder to read *.stl from
    "output":    "./print_ready",
    "size":      100.0,   # largest bounding-box dimension, in mm
    "thickness": 1.5,     # wall thickness, in mm
}


def parse_args():
    """Read args after the lone '--' that Blender leaves for the script."""
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    opts = dict(DEFAULTS)
    i = 0
    while i < len(argv):
        key = argv[i].lstrip("-")
        if key in opts and i + 1 < len(argv):
            val = argv[i + 1]
            opts[key] = float(val) if key in ("size", "thickness") else val
            i += 2
        else:
            i += 1
    return opts


def clear_scene():
    """Delete everything so each file starts from an empty scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    # purge orphaned mesh datablocks so memory doesn't grow across files
    for block in list(bpy.data.meshes):
        if block.users == 0:
            bpy.data.meshes.remove(block)


def import_stl(path):
    """Import an STL, tolerant of Blender version differences."""
    if hasattr(bpy.ops.wm, "stl_import"):          # Blender 4.1+
        bpy.ops.wm.stl_import(filepath=path)
    else:                                          # legacy addon
        bpy.ops.import_mesh.stl(filepath=path)
    return bpy.context.selected_objects[0]


def export_stl(path):
    """Export the current selection as STL, tolerant of versions."""
    if hasattr(bpy.ops.wm, "stl_export"):          # Blender 4.1+
        bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True)
    else:                                          # legacy addon
        bpy.ops.export_mesh.stl(filepath=path, use_selection=True)


def recalc_normals(obj):
    """Rewind every face of `obj` to a single consistent orientation."""
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def process(obj, size_mm, thickness_mm):
    """Scale to target size, solidify, and clean up normals."""
    bpy.context.view_layer.objects.active = obj

    # --- uniform scale so the largest dimension == size_mm ---
    max_dim = max(obj.dimensions)
    if max_dim > 0:
        factor = size_mm / max_dim
        obj.scale = (factor, factor, factor)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # --- unify the winding BEFORE solidifying ---
    # Solidify pushes each face along its own normal, so on a surface whose
    # faces disagree about which side is "out" it offsets neighbours in
    # opposite directions. use_even_offset then divides by the corner angle
    # between those normals, which goes near-singular when they oppose and
    # throws vertices astronomically far (measured: a 100mm mesh came out
    # several km across). Meshes built by mapping one patch onto every face
    # arrive with ~50% of faces wound backwards, so this pass is what makes
    # them printable. It is a no-op on already-consistent input.
    # Only agreement matters here, not which side is picked: offset=0.0
    # thickens symmetrically, so a uniformly inside-out mesh solidifies fine.
    recalc_normals(obj)

    # --- give the thin surface a real wall thickness ---
    # use_even_offset is deliberately OFF. It corrects wall thickness at a corner
    # by 1/cos(theta/2), for theta the angle between adjacent face normals -- which
    # is unbounded as theta approaches 180 deg. The perturbed ("rand") surfaces
    # genuinely fold back on themselves at exactly 180 deg in places, so the
    # correction goes singular and throws the mesh hundreds of km across.
    # It buys almost nothing here: these surfaces bend at most ~8 deg per edge, so
    # the correction is ~0.2% -- measured as a 0.30% volume difference on
    # disc_p_R3_n3, with an identical bounding box. Blender's thickness_clamp was
    # tried as a way to keep it: it does NOT work (bounds the blow-up to ~2.5-5x
    # instead of removing it) and slightly degrades the well-behaved meshes.
    solid = obj.modifiers.new(name="Solidify", type="SOLIDIFY")
    solid.thickness = thickness_mm
    solid.offset = 0.0             # thicken symmetrically about the surface
    solid.use_even_offset = False  # see above: singular on 180-degree folds
    bpy.ops.object.modifier_apply(modifier=solid.name)

    # --- and again, to orient the rim faces solidify just created ---
    recalc_normals(obj)


def prep_one(in_path, out_path, size_mm, thickness_mm):
    """Run the full import -> process -> export chain on a single file."""
    clear_scene()
    obj = import_stl(in_path)
    process(obj, size_mm, thickness_mm)
    export_stl(out_path)


def main():
    opts = parse_args()
    in_path = os.path.abspath(opts["input"])
    out_path = os.path.abspath(opts["output"])

    # --- single file: --output is the exact file to write ---
    # Errors propagate so Blender exits nonzero (run with --python-exit-code).
    if os.path.isfile(in_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        print(f"[prep] size={opts['size']}mm thickness={opts['thickness']}mm")
        prep_one(in_path, out_path, opts["size"], opts["thickness"])
        print(f"[ok] {os.path.basename(in_path)}  ->  {out_path}")
        return

    # --- batch: --input and --output are folders ---
    os.makedirs(out_path, exist_ok=True)
    stls = sorted(glob.glob(os.path.join(in_path, "*.stl")))
    if not stls:
        print(f"[batch] No .stl files found in {in_path}")
        return

    print(f"[batch] {len(stls)} file(s) | size={opts['size']}mm "
          f"thickness={opts['thickness']}mm")
    print(f"[batch] output -> {out_path}\n")

    for path in stls:
        name = os.path.basename(path)
        out_file = os.path.join(out_path, os.path.splitext(name)[0] + "_print.stl")
        try:
            prep_one(path, out_file, opts["size"], opts["thickness"])
            print(f"[ok] {name}  ->  {os.path.basename(out_file)}")
        except Exception as e:
            print(f"[FAIL] {name}: {e}")

    print("\n[batch] done.")


if __name__ == "__main__":
    main()
