import cadquery as cq

pts = [
    (0, 0),
    (0, 1.0),
    (5.0, 1.0),
    (5.0, 2.0),
    (8.0, 2.0),
    (8.0, 3.5),
    (16.0, 3.5),
    (24.0, 1.2),
    (76.0, 1.2),
    (84.0, 3.5),
    (92.0, 3.5),
    (92.0, 2.0),
    (95.0, 2.0),
    (95.0, 1.0),
    (100.0, 1.0),
    (100.0, 0),
]
result = cq.Workplane("XY").polyline(pts).close().revolve(360, (0, 0, 0), (1, 0, 0))
PATH = "/home/kumada/data/cad_query/gemini31pro_sdk/axle_shaft.stl"
cq.exporters.export(result, PATH)
