"""
デプス画像群から観察されたカムギア形状を再現するプログラム。

観察された特徴:
- 薄い円盤状の本体（高さに比べて直径が大きい）
- 外周に約40個の歯状の切り込み（小穴が外縁に重なりギザギザを形成）
- 内側リングに6個の大きな貫通穴（等間隔）
- 中心に1個の貫通穴
"""

import cadquery as cq

# === パラメータ（デプス画像の観察から推定） ===
# 本体円盤
DISK_HEIGHT = 4.0
DISK_RADIUS = 20.0

# 中心穴
CENTER_HOLE_DIAMETER = 5.0

# 内側リングの穴（6個）
INNER_HOLE_COUNT = 6
INNER_HOLE_RING_RADIUS = 12.0
INNER_HOLE_DIAMETER = 7.0

# 外周の歯を形成する穴（40個）
# 外縁と重なる位置に配置し、ギザギザの歯形状を作る
OUTER_NOTCH_COUNT = 40
OUTER_NOTCH_RING_RADIUS = 20.0
OUTER_NOTCH_DIAMETER = 2.4

# === モデル構築 ===
result = (
    cq.Workplane("XY")
    # 1. 本体の円盤
    .cylinder(DISK_HEIGHT, DISK_RADIUS)
    # 2. 中心穴
    .faces(">Z")
    .workplane()
    .hole(CENTER_HOLE_DIAMETER)
    # 3. 内側リング: 6個の大きな穴
    .faces(">Z")
    .workplane()
    .polarArray(INNER_HOLE_RING_RADIUS, 0, 360, INNER_HOLE_COUNT)
    .hole(INNER_HOLE_DIAMETER)
    # 4. 外周: 40個の小穴（外縁に重なり歯を形成）
    .faces(">Z")
    .workplane()
    .polarArray(OUTER_NOTCH_RING_RADIUS, 0, 360, OUTER_NOTCH_COUNT)
    .hole(OUTER_NOTCH_DIAMETER)
)

# === STL出力 ===
output_path = "/home/kumada/data/cad_query/claude_code/cam_gear.stl"
cq.exporters.export(result, output_path)
print(f"STL saved: {output_path}")
