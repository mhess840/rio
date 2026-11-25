"""Kassow sort cell. Coordinates are metres about the measured work surface."""
from pathlib import Path
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as R
from camera_hardware import housing
import robosimstudio as rss
from robosimstudio.specs import GripperSpec
from robosimstudio.robots.registry import register_gripper, list_grippers
from robosimstudio.scene.registry import register_cell, list_cells

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
data = json.loads((ASSETS / 'scene.json').read_text())
traj = np.genfromtxt(ROOT / 'ref/demo/sort_traj_0000/trajectory.csv', delimiter=',', names=True)
height = data['table']['height_above_floor_m']
if 'kassow_table' not in list_cells():
    register_cell(rss.CellSpec(name='kassow_table', surface_z=height, half=(.5588,.6096,.025)))
if 'dh_ag95' not in list_grippers():
    register_gripper(GripperSpec(name='dh_ag95',finger_names=('left_outer_knuckle_joint',),
        follower_names=('left_finger_joint','right_finger_joint','left_inner_knuckle_joint',
                        'right_inner_knuckle_joint','right_outer_knuckle_joint'),
        finger_open_q=(0.,),finger_closed_q=(.93,),linear_travel=False,span=.095,
        tcp_offset=(0,0,.212),finger_bodies=(('left_finger',),('right_finger',)),
        pad_thickness=.012,pad_depth=.034,pad_half_span=.0105))
scene = rss.Scene(cell='kassow_table',name='Kassow KR1018 • loses Steckinlay',physics=rss.replace(rss.MUJOCO_500HZ,substeps=40,collision=rss.replace(rss.MUJOCO_500HZ.collision,rigid_gap=.00025)))
robot_data = data['robot']
arm = rss.ArmSpec(name='kassow',joint_names=tuple(robot_data['joint_names']),ee_body_name='end_effector',
                  base_body_name='base',home_q=tuple(traj[f'q{i}_rad'][0] for i in range(7)),home_gripper_q=(.32,))
robot = rss.EmbodimentSpec(name='kr1018_ag95',asset=rss.AssetSpec(path=str(ASSETS/'kr1018.xml')),
                          base_offset=tuple(robot_data['base_pose_work_surface']),arms=(arm,),gripper='dh_ag95',
                          urdf=str(ASSETS/'kr1018_ag95.urdf'))
scene.add(rss.robot(robot))
def slab(name,half,at,color,friction=.65):
    scene.add(rss.slab(name=name,half=half,at=at,color=color,friction=friction))

black=(.09,.09,.10)
grey=(.39,.37,.32)
scene.add(rss.StaticSpec(name='optical_table',asset=rss.AssetSpec(path=str(ASSETS/'table.xml'))))
slab('arm_pedestal',(.13,.14,.45),(-.2032,-.7874,-.429),grey)
for x in (-.49,.49):
    for y in (-.54,.54):
        slab(f'leg_{x}_{y}',(.038,.038,.432),(x,y,-.482),grey)
# The boom meets the rear of the suspended head, clear of the optical axis.
jev_parts=list(housing(data['cameras']['jev']['pose_work_surface']))
head=jev_parts[0][2]
mount_x = head[0] - .036
boom_z = .838
slab('jev_boom',((mount_x+.9144)/2,.009,.009),((mount_x-.9144)/2,head[1],boom_z),black)
slab('jev_head_bracket',(.004,.006,(head[2]-boom_z)/2),
     (mount_x,head[1],(head[2]+boom_z)/2),black)
for part,half,xf,color in jev_parts:
    slab('jev_camera_'+part,half,xf,color)
scene.add(rss.post(name='jev_stand',radius=.014,half_height=.876,at=(-.9144,-.1143,-.038),color=black))

# The tray, re-measured at the cell on 2026-11-24 (sim_corrections_2026-11-24, item 3): outer corners on the
# table and heights above the table top. Wall thicknesses as before.
TRAY_X0, TRAY_X1, TRAY_Y0, TRAY_Y1 = .1778, .4159, -.0635, .2921   # outer edges, work-surface frame [m]
TRAY_WALL_TOP, DIVIDER_TOP, TRAY_FLOOR_Z = .108, .102, .025         # [m] above the table top
DIVIDER_Y = TRAY_Y0 + .197                                          # the pocket divider's middle
tray_x, tray_y = (TRAY_X0 + TRAY_X1) / 2, (TRAY_Y0 + TRAY_Y1) / 2
tray_hx, tray_hy = (TRAY_X1 - TRAY_X0) / 2, (TRAY_Y1 - TRAY_Y0) / 2
slab('tray_floor', (tray_hx, tray_hy, TRAY_FLOOR_Z / 2), (tray_x, tray_y, TRAY_FLOOR_Z / 2), black)
# The front end (photos 2026-11-25, ~/schalen_pics; thickness from the user): one solid rim, 3/4 in thick
# (outer front face to RIM_Y) and up to the rim top; the carton leans on its inner top edge.
FRONT_RIM_T = .01905
for side in (-1, 1):
    slab(f'tray_side_{side}', (.003, tray_hy, TRAY_WALL_TOP / 2), (tray_x + side * (tray_hx - .003), tray_y, TRAY_WALL_TOP / 2), black)
slab('tray_end_-1', (tray_hx - .006, FRONT_RIM_T / 2, TRAY_WALL_TOP / 2), (tray_x, TRAY_Y0 + FRONT_RIM_T / 2, TRAY_WALL_TOP / 2), black)
slab('tray_end_1', (tray_hx - .006, .007, TRAY_WALL_TOP / 2), (tray_x, TRAY_Y1 - .007, TRAY_WALL_TOP / 2), black)
slab('pocket_divider', (tray_hx - .006, .006, DIVIDER_TOP / 2), (tray_x, DIVIDER_Y, DIVIDER_TOP / 2), black)

# How the carton rests in the front pocket (as at the cell): its front face leans on the rim's inner top edge
# (RIM_Y, RIM_Z), its bottom edge stands on the pocket floor, and the grey foam stopper behind the bottom edge
# (divider side) keeps it from sliding back. Where the stopper sits sets the tilt: pushed toward the rim the carton
# stands steeper and further out of the tray, pushed back it lies flatter and lower. The carton is centred on the
# tray, 2.4 mm to -x.
RIM_Z, RIM_Y, CARTON_X = TRAY_WALL_TOP, TRAY_Y0 + FRONT_RIM_T, tray_x - .0024
CARTON_HALF = (.1016, .012, .0762)
# The stopper: an upright block of foam on the floor, its front face against the carton's back bottom edge.
# STOPPER_GAP leaves the contact gap free: flush, the contact pushes the carton steeper than set.
FOAM_HALF, STOPPER_GAP = (.10, .016, .020), .0005


def yaw_slack(yaw_deg):
    """How far a carton turned by yaw_deg stands back from the rim so that its nearer end just touches it."""
    return CARTON_HALF[0] * abs(np.sin(np.radians(yaw_deg)))


def stopper_face_y(tilt_deg, yaw_deg=-1.45):
    """y of the stopper's front face that holds the carton at tilt_deg (work-surface frame)."""
    t = np.radians(tilt_deg)
    return (RIM_Y + yaw_slack(yaw_deg) + (RIM_Z - TRAY_FLOOR_Z) * np.tan(t) + 2 * CARTON_HALF[1] * np.cos(t)
            + STOPPER_GAP)


def tilt_for_stopper(face_y):
    """The tilt [deg] a stopper whose front face is at face_y gives the carton (inverse of stopper_face_y)."""
    lo, hi = 0.0, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stopper_face_y(mid) < face_y else (lo, mid)
    return (lo + hi) / 2


def stopper_rest(tilt_deg, yaw_deg=-1.45):
    """(centre, rotation) of the stopper that holds the carton at tilt_deg, work-surface frame; turned with the
    carton's yaw so it meets the whole bottom edge."""
    return (np.array([CARTON_X, stopper_face_y(tilt_deg, yaw_deg) + FOAM_HALF[1], TRAY_FLOOR_Z + FOAM_HALF[2]]),
            R.from_euler('z', yaw_deg, degrees=True))


def carton_rest(tilt_deg, yaw_deg=-1.45):
    """(centre, rotation) of the carton resting at tilt_deg from vertical, work-surface frame."""
    rot = R.from_euler('z', yaw_deg, degrees=True) * R.from_euler('x', tilt_deg, degrees=True)
    edge = np.array([CARTON_X, RIM_Y + yaw_slack(yaw_deg) + (RIM_Z - TRAY_FLOOR_Z) * np.tan(np.radians(tilt_deg)),
                     TRAY_FLOOR_Z])
    return edge - rot.apply([0., -CARTON_HALF[1], -CARTON_HALF[2]]), rot


START_TILT_DEG = float(os.environ.get('KASSOW_TILT_DEG', '23'))
box_center, tilt = carton_rest(START_TILT_DEG)
slab('foam_rest', FOAM_HALF, (*tuple(stopper_rest(START_TILT_DEG)[0]), *stopper_rest(START_TILT_DEG)[1].as_quat()), black)
box_ref = scene.add(rss.body(
    name='fan_box',
    asset=rss.AssetSpec(path=str(ASSETS/'carton.obj'), texture=str(ASSETS/'carton.png')),
    collider='aabb', mass=.095, friction=.65, at=tuple(box_center), quat=tuple(tilt.as_quat()),
))

# The crate, as measured at the cell (sim_corrections_2026-11-24, items 1-2): front edge at table y 19.5 in
# (was 0.116 m too close to the robot), outer depth 14 5/8 in, back edge on a 10.5 cm support:
# asin(0.105 / 0.3715) = 16.4 deg (was 17.1 = atan(4.5 / 14.625)).
CRATE_DEPTH = .3715
crate_rotation=R.from_euler('x',16.4,degrees=True)
crate_origin=np.array([-.1968,-.1143,.010])
def crate_pose(x,y,z):
    return (*tuple(crate_origin+crate_rotation.apply([x,y,z])),*crate_rotation.as_quat())
hd = CRATE_DEPTH / 2
slab('crate_floor',(.29845,hd,.005),crate_pose(0,hd,0),grey,friction=.24)
for sign in (-1,1):
    slab(f'crate_end_{sign}',(.005,hd,.078),crate_pose(sign*.29345,hd,.078),grey)
    slab(f'crate_side_{sign}',(.28845,.005,.078),crate_pose(0,hd+sign*(hd-.005),.078),grey)
slab('rear_crate_support',(.27,.014,.0525),(-.197,.2357,.0525),grey)
scene.add(rss.StaticSpec(name='corrugated_insert',asset=rss.AssetSpec(path=str(ASSETS/'insert.xml')),
                         xform=crate_pose(0,0,0)))
# A fixed spectator view also streams as an ordinary RGB image in the sidebar.
scene.add(rss.CameraSpec(name='Gesamtansicht', eye=(2.1,-2.1,2.55), look_at=(-.18,-.24,1.05),
                         up=(0,0,1), width=640, height=480, fov_y=39, near=.01, far=8))
for name in ('jev','wrist','overview'):
    camera=data['cameras'][name]
    pose=list(camera['pose_tcp'] if name=='wrist' else camera['pose_work_surface'])
    if name!='wrist':
        pose[2]+=height
    scene.add(rss.CameraSpec(name=name,xform=tuple(pose),parent_frame='end_effector' if name=='wrist' else '',
        fov_y=camera['fov_y_deg'], **{k:camera[k] for k in ('width','height','fx','fy','cx','cy')}))
phone_file=ASSETS/'phone.json'
if phone_file.exists():
    phone=json.loads(phone_file.read_text())
    phone['xform']=tuple(phone['xform'])
    scene.add(rss.CameraSpec(**phone, background=str(ASSETS/'phone_plate.jpg')))

def slot_faces(sim, space):
    """Return the two inward-facing panel surfaces in the world frame."""
    poses = sim.state.body_q.numpy()
    faces = []
    for index, sign in ((space - 1, 1), (space, -1)):
        name = f'wing_{index}_right'
        body = next(i for i, label in enumerate(sim.model.body_label)
                    if label.rsplit('/', 1)[-1] == name)
        point = poses[body, :3]
        rotation = R.from_quat(poses[body, 3:])
        normal = sign * rotation.apply([0, 1, 0])
        faces.append((point + .0018 * normal, normal, rotation))
    return faces


def slot_goal(sim, space):
    faces = slot_faces(sim, space)
    frame_origin = crate_origin + [0,0,height]
    direction = crate_rotation.apply([0,1,0])
    line = frame_origin + crate_rotation.apply([.145,0,.089])
    intercepts = [np.dot(p-line,n) / np.dot(direction,n) for p,n,_ in faces]
    orientation = R.from_quat([r.as_quat() for _,_,r in faces]).mean()
    # Center the carton between both measured walls before descending.
    return line + np.mean(intercepts)*direction, orientation


def placement(sim, space):
    """Check the whole released box against both physical walls of the moving bay."""
    pose = sim['fan_box'].pose
    center = crate_rotation.inv().apply(np.asarray(pose[:3]) - [0,0,height] - crate_origin)
    rotation = R.from_quat(pose[3:])
    relative = crate_rotation.inv() * rotation
    corners = np.asarray(pose[:3]) + rotation.apply([
        [x,y,z] for x in (-.1016,.1016) for y in (-.012,.012) for z in (-.0762,.0762)])
    margins = [float(np.min((corners-p) @ n)) for p,n,_ in slot_faces(sim,space)]
    upright = np.degrees(np.arccos(np.clip(relative.as_matrix()[2,2],-1.,1.)))
    long_axis = np.degrees(np.arccos(np.clip(abs(relative.as_matrix()[0,0]),0.,1.)))
    speed = np.linalg.norm(sim['fan_box'].velocity[:3])
    success = (0.10 < center[0] < .195 and min(margins) > -.002
               and .073 < center[2] < .102 and upright < 22 and long_axis < 20 and speed < .02)
    return dict(space=space, success=bool(success), center_m=center.round(4).tolist(),
                wall_clearance_mm=[round(1000*m,1) for m in margins],
                tilt_deg=round(float(upright),1), speed_m_s=round(float(speed),4))

def replay(sim,space):
    from robosimstudio_real2sim_agent.physics import layout
    rows=layout(sim)
    joints=np.load(ASSETS/f'space_{space}.npy') if space!=1 else np.column_stack([traj[f'q{i}_rad'] for i in range(7)])
    dt=1/sim.request.physics.control_hz
    from insertion import Insertion
    insertion=Insertion(ASSETS/'kr1018.xml',robot.base_offset,height,crate_rotation)
    for t in np.arange(0,traj['t_s'][-1]+1,dt):
        i=np.searchsorted(traj['t_s'],t).clip(0,len(traj)-1)
        target=sim.control.joint_target_q.numpy()
        if t >= 11.3 and insertion.offset is None:
            insertion.goal_point, insertion.goal_rotation = slot_goal(sim,space)
        target[rows['arm']]=insertion.target(t,joints[i],sim.state.joint_q.numpy()[list(sim.arm('kassow').arm_coords)],sim['fan_box'].pose)
        # Rate-limited closure reproduces the measured AG95 response during the pinch.
        width = traj['gripper_measured'][i]
        target[rows['grip']] = .32 + (.7-width)*(.52/.54)
        sim.control.joint_target_q.assign(target)
        sim.step_teleop()
        yield
    print(placement(sim,space),flush=True)

def routine(sim):
    yield from replay(sim,1)
routines={f'Space {i}':(lambda sim,space=i: replay(sim,space)) for i in (1,2,3)}


def settle_insert(sim):
    """Show the loose insert settling after a reset, with the arm at home."""
    sim.reset()
    for _ in range(75):
        sim.step_teleop()
        yield


routines['Inlay setzen lassen'] = settle_insert
