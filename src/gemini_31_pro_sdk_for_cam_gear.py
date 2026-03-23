import cadquery as cq

result = (
    cq.Workplane("XY")
    .cylinder(4.0, 20.0)
    .faces(">Z")
    .workplane()
    .hole(5.0)
    .faces(">Z")
    .workplane()
    .polarArray(12.0, 0, 360, 6)
    .hole(7.0)
    .faces(">Z")
    .workplane()
    .polarArray(20.0, 0, 360, 40)
    .hole(2.4)
)

PATH = "/home/kumada/data/cad_query/cam_gear.stl"
cq.exporters.export(result, PATH)
