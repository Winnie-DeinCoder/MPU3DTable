import sys
import math
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ----- CONFIG -----
PORT = 'COM7'   # change if needed
BAUD = 115200
WINDOW = 200

ser = serial.Serial(PORT, BAUD, timeout=1)

pitch_buf = deque(maxlen=WINDOW)
roll_buf  = deque(maxlen=WINDOW)
yaw_buf   = deque(maxlen=WINDOW)  # <- yaw buffer
x_idx     = deque(maxlen=WINDOW)

fig = plt.figure(figsize=(12,8))

# Top: time-series lines
ax1 = fig.add_subplot(2,1,1)
(line_pitch,) = ax1.plot([], [], label="Pitch (°)")
(line_roll,)  = ax1.plot([], [], label="Roll (°)")
(line_yaw,)   = ax1.plot([], [], label="Yaw (°)")
ax1.set_xlim(0, WINDOW)
ax1.set_ylim(-180, 180)
ax1.set_xlabel("Samples")
ax1.set_ylabel("Angle (°)")
ax1.set_title("MPU6050 Pitch, Roll & Yaw")
ax1.legend(loc="upper right")

# Bottom: 3D Table
ax2 = fig.add_subplot(2,1,2, projection="3d")
ax2.set_xlim([-8, 8])
ax2.set_ylim([-8, 8])
ax2.set_zlim([-6, 6])
ax2.set_title("3D Table Orientation")

# -------- TABLE GEOMETRY --------
top_w, top_d, top_th = 6.0, 4.0, 0.3
leg_h, leg_w = 4.0, 0.3

def make_cuboid(xc, yc, zc, dx, dy, dz):
    x = dx/2; y = dy/2; z = dz/2
    vertices = [
        [xc-x, yc-y, zc-z], [xc+x, yc-y, zc-z],
        [xc+x, yc+y, zc-z], [xc-x, yc+y, zc-z],
        [xc-x, yc-y, zc+z], [xc+x, yc-y, zc+z],
        [xc+x, yc+y, zc+z], [xc-x, yc+y, zc+z],
    ]
    faces = [
        [vertices[j] for j in [0,1,2,3]],
        [vertices[j] for j in [4,5,6,7]],
        [vertices[j] for j in [0,1,5,4]],
        [vertices[j] for j in [2,3,7,6]],
        [vertices[j] for j in [1,2,6,5]],
        [vertices[j] for j in [4,7,3,0]],
    ]
    return faces

# Table parts
table_parts = []
table_parts += make_cuboid(0,0,0, top_w, top_d, top_th)

offset_x = top_w/2 - leg_w/2
offset_y = top_d/2 - leg_w/2
zc_leg = -(leg_h/2 + top_th/2)
legs_centers = [
    ( offset_x,  offset_y, zc_leg),
    (-offset_x,  offset_y, zc_leg),
    ( offset_x, -offset_y, zc_leg),
    (-offset_x, -offset_y, zc_leg),
]
for cx,cy,cz in legs_centers:
    table_parts += make_cuboid(cx, cy, cz, leg_w, leg_w, leg_h)

table = Poly3DCollection(table_parts, facecolors="saddlebrown", edgecolors="k", alpha=0.9)
ax2.add_collection3d(table)

# -------- ROTATION & TRANSLATION HELPERS --------
def rotation_matrix(pitch, roll, yaw):
    pitch = math.radians(pitch)
    roll  = math.radians(roll)
    yaw   = math.radians(yaw)

    Rx = [
        [1, 0, 0],
        [0, math.cos(pitch), -math.sin(pitch)],
        [0, math.sin(pitch),  math.cos(pitch)]
    ]
    Ry = [
        [math.cos(roll), 0, math.sin(roll)],
        [0, 1, 0],
        [-math.sin(roll), 0, math.cos(roll)]
    ]
    Rz = [
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw),  math.cos(yaw), 0],
        [0, 0, 1]
    ]
    # Combined rotation R = Rz * Ry * Rx
    Rzy = [[sum(a*b for a,b in zip(Rz_row, Ry_col)) for Ry_col in zip(*Ry)] for Rz_row in Rz]
    R = [[sum(a*b for a,b in zip(Rzy_row, Rx_col)) for Rx_col in zip(*Rx)] for Rzy_row in Rzy]
    return R

def apply_rotation(verts, R):
    return [[sum(R[i][j]*v[j] for j in range(3)) for i in range(3)] for v in verts]

def apply_translation(verts, dx=0, dy=0, dz=0):
    return [[v[0]+dx, v[1]+dy, v[2]+dz] for v in verts]

def parse_line(line):
    try:
        parts = line.strip().split(',')
        if len(parts) != 3:
            return None, None, None
        pitch = float(parts[0])
        roll  = float(parts[1])
        yaw   = float(parts[2])
        return pitch, roll, yaw
    except:
        return None, None, None

def init():
    line_pitch.set_data([], [])
    line_roll.set_data([], [])
    line_yaw.set_data([], [])
    return (line_pitch, line_roll, line_yaw, table)

def update(frame):
    # Read sensor data
    for _ in range(5):
        raw = ser.readline().decode(errors="ignore")
        if not raw: break
        pitch, roll, yaw = parse_line(raw)
        if pitch is None: continue
        pitch_buf.append(pitch)
        roll_buf.append(roll)
        yaw_buf.append(yaw)
        x_idx.append(len(x_idx) + 1 if x_idx else 1)

    xs = list(range(len(x_idx)))
    line_pitch.set_data(xs, list(pitch_buf))
    line_roll.set_data(xs, list(roll_buf))
    line_yaw.set_data(xs, list(yaw_buf))
    ax1.set_xlim(max(0, len(xs)-WINDOW), max(WINDOW, len(xs)))

    # Rotate & Translate table
    if pitch_buf and roll_buf and yaw_buf:
        R = rotation_matrix(pitch_buf[-1], roll_buf[-1], yaw_buf[-1])
        rotated_faces = []
        all_vertices = []
        for face in table_parts:
            rotated = apply_rotation(face, R)

            # Map pitch/roll/yaw to X/Y/Z movement
            dx = roll_buf[-1] / 3.0
            dy = -pitch_buf[-1] / 3.0
            dz = yaw_buf[-1] / 3.0

            translated = apply_translation(rotated, dx, dy, dz)
            rotated_faces.append(translated)
            all_vertices.extend(translated)

        table.set_verts(rotated_faces)

        # Dynamically expand axes so table can move beyond initial box
        xs_all = [v[0] for v in all_vertices]
        ys_all = [v[1] for v in all_vertices]
        zs_all = [v[2] for v in all_vertices]
        margin = 2
        ax2.set_xlim([min(xs_all)-margin, max(xs_all)+margin])
        ax2.set_ylim([min(ys_all)-margin, max(ys_all)+margin])
        ax2.set_zlim([min(zs_all)-margin, max(zs_all)+margin])

    return (line_pitch, line_roll, line_yaw, table)

ani = animation.FuncAnimation(fig, update, init_func=init, interval=30, blit=False)
plt.tight_layout()
plt.show()
