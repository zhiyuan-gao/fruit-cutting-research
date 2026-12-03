"""Render selected fixed-pose shape specifications from the official USDZ, without simulation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/avocado-peel/fixed-pose-50.yaml"
SAMPLES = {
    "avocado-000": "标准果", "avocado-001": "略细长", "avocado-002": "略短圆",
    "avocado-038": "长宽略增、略扁", "avocado-041": "三轴略增", "avocado-048": "略短、略高",
}
INK, GRAY, PAPER = "#18271e", "#475349", "#f7f7f2"


def render_in_blender(spec_file):
    import bpy
    from mathutils import Vector

    spec = json.loads(spec_file.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=spec["asset"], import_materials=False)
    skin = bpy.data.objects["Peel"]
    matrix = skin.matrix_world.copy()
    skin.parent = None
    skin.matrix_world = matrix
    for obj in list(bpy.data.objects):
        if obj != skin:
            bpy.data.objects.remove(obj, do_unlink=True)
    assert skin.data.uv_layers.get("st") and len(skin.data.vertices) == spec["vertex_count"]
    mat = bpy.data.materials.new("USD peel")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    surface = nodes.get("Principled BSDF")
    surface.inputs["Roughness"].default_value = spec["roughness"]
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(spec["texture"])
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "st"
    mat.node_tree.links.new(uv.outputs["UV"], image.inputs["Vector"])
    mat.node_tree.links.new(image.outputs["Color"], surface.inputs["Base Color"])
    skin.data.materials.clear()
    skin.data.materials.append(mat)

    bpy.ops.mesh.primitive_plane_add(size=3)
    plane = bpy.context.object
    ground = bpy.data.materials.new("Neutral studio surface")
    ground.diffuse_color = (0.50, 0.53, 0.49, 1)
    plane.data.materials.append(ground)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.73, 0.76, 0.72, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.30
    focus = Vector((0, 0, 0.042))

    def point_at(obj):
        obj.rotation_euler = (focus - obj.location).to_track_quat("-Z", "Y").to_euler()

    for name, pos, size, power in [
        ("Window", (-0.13, -0.15, 0.25), 0.15, 1.35),
        ("Rim", (0.10, 0.13, 0.17), 0.12, 0.70),
        ("Fill", (0.14, -0.16, 0.08), 0.16, 0.26),
    ]:
        light = bpy.data.lights.new(name, "AREA")
        light.shape, light.size, light.energy = "DISK", size, power
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = pos
        point_at(obj)
    bpy.ops.object.camera_add(location=(0.048, -0.32, 0.151))
    cam = bpy.context.object
    point_at(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 0.195
    cam.data.clip_start = 0.001
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 18
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 760, 466
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    # Camera, board and lights are expressed relative to the common placement anchor.
    for row in spec["rows"]:
        scale = row["scale_xyz"]
        center, low = spec["center"], spec["low"]
        skin.scale = scale
        skin.location = (-center[0]*scale[0], -center[1]*scale[1], -low[2]*scale[2])
        bpy.context.view_layer.update()
        for actual, expected in zip(skin.dimensions, row["dimensions_mm"]):
            if abs(1000 * actual - expected) > 0.001:
                raise ValueError(f"{row['id']} imported dimensions disagree with the USD")
        scene.render.filepath = str(spec_file.parent / (row["id"] + ".png"))
        bpy.ops.render.render(write_still=True)


def font(size, bold=False):
    from PIL import ImageFont
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


def gallery(rows, work, output):
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (1488, 866), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((34, 15), "固定摆位的六种牛油果", font=font(43, True), fill=INK)
    draw.text((36, 82), "同一正交视角、相同比例    /    长 × 宽 × 高，单位 mm", font=font(23), fill=GRAY)
    for i, row in enumerate(rows):
        x = 36 + (i % 3) * 478
        y = 138 + (i // 3) * 360
        with Image.open(work / (row["id"] + ".png")) as photo:
            sheet.paste(photo.convert("RGB").resize((458, 260), Image.Resampling.LANCZOS,
                       box=(0, (466-760*260/458)/2, 760, (466+760*260/458)/2)), (x, y))
        label_y = y + 267
        draw.text((x, label_y), SAMPLES[row["id"]], font=font(26, True), fill=INK)
        draw.text((x+458, label_y+4), row["id"], font=font(21), fill=GRAY, anchor="ra")
        dims = " × ".join(f"{n:.1f}" for n in row["dimensions_mm"])
        draw.text((x, label_y+40), dims, font=font(22), fill=GRAY)
    sheet.save(output)


def silhouettes(rows, vertices, faces, output):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    # Draw orthographic triangle unions at double resolution. Side views rest
    # on one board line; plan views share one horizontal center.
    sheet = Image.new("RGB", (1440, 629), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((36, 16), "三种果形的真实轮廓", font=font(42, True), fill=INK)
    draw.text((38, 84), "同一比例叠加，保留实际毫米差异", font=font(23), fill=GRAY)
    colors = ("#383f3d", "#007994", "#c05a2c")
    for j, (row, color) in enumerate(zip(rows, colors)):
        x = 750+j*219
        draw.line((x, 93, x+32, 93), fill=color, width=4)
        draw.text((x+40, 73), f"{row['id'][-3:]} {SAMPLES[row['id']]}", font=font(20), fill=color)
    center = (vertices.min(0) + vertices.max(0))/2
    for column, axis in enumerate((1, 2)):
        x0 = 36+column*702
        draw.text((x0, 147), ("俯视  /  长与宽", "侧视  /  长与高")[column], font=font(25, True), fill=INK)
        w, h, ppm = 676, 370, 3.85
        panel = Image.new("RGB", (2*w, 2*h), PAPER)
        for row, color in zip(rows, colors):
            p = (vertices-center) * row["scale_xyz"] * 1000
            x = w/2 + p[:, 0]*ppm
            if column == 0:
                y = h/2 - p[:, axis]*ppm
            else:
                y = h-16 - (p[:, axis]-p[:, axis].min())*ppm
            xy = np.rint(2*np.column_stack((x, y))).astype(int)
            mask = Image.new("L", panel.size, 0)
            md = ImageDraw.Draw(mask)
            for tri in xy[faces].reshape(-1, 6).tolist():
                md.polygon(tri, fill=255)
            edge = np.asarray(mask, dtype=int) - np.asarray(mask.filter(ImageFilter.MinFilter(7)), dtype=int)
            panel.paste(color, (0, 0, *panel.size), Image.fromarray(edge.astype("uint8")))
        sheet.paste(panel.resize((w, h), Image.Resampling.LANCZOS), (x0, 192))
        xb, yb = x0+42, 582
        length = round(20*ppm)
        draw.line((xb, yb, xb+length, yb), fill=INK, width=3)
        for x in (xb, xb+length):
            draw.line((x, yb-5, x, yb+5), fill=INK, width=2)
        draw.text((xb+length+10, yb-16), "20 mm", font=font(19), fill=GRAY)
    sheet.save(output)


def main():
    import numpy as np
    import yaml
    from pxr import Usd, UsdGeom, UsdShade
    from zipfile import ZipFile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "records/avocado-peel-no-mpm")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG.read_text())
    asset = ROOT / config["environment"]["fruit_asset"]
    stage = Usd.Stage.Open(str(asset))
    skin = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/Peel")
    vertices = np.asarray(skin.GetPointsAttr().Get()).astype(float)
    np.testing.assert_allclose(UsdGeom.XformCache().GetLocalToWorldTransform(skin.GetPrim()), np.eye(4))
    faces = np.asarray(skin.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    low, high = vertices.min(0), vertices.max(0)
    by_id = {row["id"]: row for row in config["episodes"]}
    rows = [dict(by_id[key], dimensions_mm=((high-low)*by_id[key]["scale_xyz"]*1000).tolist()) for key in SAMPLES]
    material = UsdShade.MaterialBindingAPI(skin.GetPrim()).ComputeBoundMaterial()[0]
    surface = material.ComputeSurfaceSource()[0]
    tex = surface.GetInput("diffuseColor").GetConnectedSource()[0]
    texture_member = tex.GetInput("file").Get().path
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        texture = work / "rind.png"
        with ZipFile(asset) as package:
            texture.write_bytes(package.read(texture_member))
        spec = work / "scene.json"
        spec.write_text(json.dumps(dict(asset=str(asset), low=low.tolist(), center=((low+high)/2).tolist(),
                       texture=str(texture), roughness=surface.GetInput("roughness").Get(),
                       vertex_count=len(vertices), rows=rows)))
        subprocess.run(["blender", "-b", "-t", "8", "--python-exit-code", "1",
                        "-P", str(Path(__file__).resolve()), "--", str(spec)], check=True)
        gallery(rows, work, args.out / "shape-gallery.png")
    silhouettes(rows[:3], vertices, faces, args.out / "shape-outlines.png")


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        render_in_blender(Path(sys.argv[sys.argv.index("--") + 1]))
    else:
        main()
