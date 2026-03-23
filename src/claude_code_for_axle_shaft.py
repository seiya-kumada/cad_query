"""
デプス画像群から観察されたアクスルシャフト形状を再現するプログラム。

観察された特徴:
- 回転対称体（長軸まわりに360度回転）
- 両端にフランジ状の段付き構造
  - 左端: ステップ状の段差（ユニバーサルジョイント接合部風）
  - 右端: 同様の段付き構造（やや対称的）
- 中央は細長い円筒シャフト
- 端部からシャフトへのテーパー遷移
"""

import cadquery as cq

# === パラメータ ===
TOTAL_LENGTH = 100.0
SHAFT_RADIUS = 1.2

# 左端（複雑なフランジ端）
LEFT_TIP_RADIUS = 1.0
LEFT_STEP1_RADIUS = 2.5
LEFT_FLANGE_RADIUS = 4.0
LEFT_COLLAR_RADIUS = 3.0

# 右端（対称的なフランジ端）
RIGHT_COLLAR_RADIUS = 3.0
RIGHT_FLANGE_RADIUS = 4.0
RIGHT_STEP1_RADIUS = 2.5
RIGHT_TIP_RADIUS = 1.0

# === 半断面プロファイル ===
# (x, r) : x=軸方向位置, r=半径
# .close() で x軸上を通って閉じ、360度回転して立体化
profile_pts = [
    (0, 0),
    # ── 左端: ステップ付きフランジ ──
    (0, LEFT_TIP_RADIUS),        # 左先端面
    (4, LEFT_TIP_RADIUS),        # 先端円筒
    (4, LEFT_STEP1_RADIUS),      # 第1段ステップアップ
    (7, LEFT_STEP1_RADIUS),      # 第1段の長さ
    (7, LEFT_FLANGE_RADIUS),     # フランジ（最大径）
    (13, LEFT_FLANGE_RADIUS),    # フランジ長さ
    (13, LEFT_COLLAR_RADIUS),    # カラーへステップダウン
    (17, LEFT_COLLAR_RADIUS),    # カラー長さ
    (22, SHAFT_RADIUS),          # テーパーでシャフトへ
    # ── 中央シャフト ──
    (78, SHAFT_RADIUS),          # シャフト終端
    # ── 右端: ステップ付きフランジ ──
    (83, RIGHT_COLLAR_RADIUS),   # テーパーでカラーへ
    (87, RIGHT_COLLAR_RADIUS),   # カラー長さ
    (87, RIGHT_FLANGE_RADIUS),   # フランジ（最大径）
    (93, RIGHT_FLANGE_RADIUS),   # フランジ長さ
    (93, RIGHT_STEP1_RADIUS),    # 第1段ステップダウン
    (96, RIGHT_STEP1_RADIUS),    # 第1段の長さ
    (96, RIGHT_TIP_RADIUS),      # 先端へ
    (100, RIGHT_TIP_RADIUS),     # 先端円筒
    (100, 0),                    # 右端面（軸上）
]

# === モデル構築: プロファイルを回転体として生成 ===
result = (
    cq.Workplane("XY")
    .polyline(profile_pts)
    .close()
    .revolve(360, (0, 0, 0), (1, 0, 0))
)

# === STL出力 ===
output_path = "/home/kumada/data/cad_query/claude_code/axle_shaft.stl"
cq.exporters.export(result, output_path)
print(f"STL saved: {output_path}")
