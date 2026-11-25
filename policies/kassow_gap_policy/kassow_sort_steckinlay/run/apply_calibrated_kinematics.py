"""Put the real robot's kinematic calibration (Kassow kincal, RUID 3726823544) and the measured gripper spacer
(17 mm standoffs + 5 mm camera bracket = 22 mm between flange and AG95) into the twin's robot files.

    python run/apply_calibrated_kinematics.py ~/kassow_kr1018_calibrated/model.urdf

kr1018.xml (MJCF, simulation and kin.py), kr1018_ag95.urdf and kassow_kr1018/kr1018.urdf: joint origins from the
calibration; collision hulls, inertias, joint limits and actuators stay. Meshes of the fixed links (link2, link4,
link6, merged into linkJ2/J4/J6 in the MJCF) keep their nominal place (their calibrated turn is <= 0.45 deg).
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

TWIN = Path(__file__).resolve().parents[1]
SPACER = 0.022
cal = {j.get('name'): j for j in ET.parse(sys.argv[1]).getroot().findall('joint')}


def origin(name):
    o = cal[name].find('origin')
    return (np.array([float(v) for v in o.get('xyz').split()]), R.from_euler('xyz', [float(v) for v in o.get('rpy').split()]))


def compose(a, b):
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def fmt(v):
    return ' '.join(f'{x:.9g}' for x in v)


def wxyz(r):
    x, y, z, w = r.as_quat()
    return fmt([w, x, y, z])


# --- MJCF -------------------------------------------------------------------------------------------------------
bodies = {'link1': origin('joint0'), 'linkJ2': origin('joint1'), 'link3': compose(origin('jointPL2'), origin('joint2')),
          'linkJ4': origin('joint3'), 'link5': compose(origin('jointPL4'), origin('joint4')),
          'linkJ6': origin('joint5'), 'end_effector': compose(origin('jointPL6'), origin('joint6'))}
path = TWIN / 'assets' / 'kr1018.xml'
tree = ET.parse(path)
root = tree.getroot()
for b in root.iter('body'):
    if b.get('name') in bodies:
        p, r = bodies[b.get('name')]
        b.set('pos', fmt(p))
        b.set('quat', wxyz(r))
ee = next(b for b in root.iter('body') if b.get('name') == 'end_effector')
if ee.get('spacer') is None and not any(g.get('name') == 'ag95_spacer' for g in ee.iter('geom')):
    for g in ee.findall('geom'):
        if g.get('mesh', '').startswith(('base_link', 'gripper_body')):
            p = np.array([float(v) for v in (g.get('pos') or '0 0 0').split()]) + [0, 0, SPACER]
            g.set('pos', fmt(p))
    for b in ee.findall('body'):
        p = np.array([float(v) for v in (b.get('pos') or '0 0 0').split()]) + [0, 0, SPACER]
        b.set('pos', fmt(p))
    inertial = ee.find('inertial')
    p = np.array([float(v) for v in inertial.get('pos').split()]) + [0, 0, SPACER * 0.83 / 1.164]  # gripper's share
    inertial.set('pos', fmt(p))
    at = list(ee).index(next(g for g in ee.findall('geom') if g.get('mesh', '').startswith('base_link')))
    for k, attrs in enumerate([
        dict(name='ag95_spacer_visual', type='cylinder', size=f'0.036 {SPACER / 2}', pos=f'0 0 {SPACER / 2}',
             contype='0', conaffinity='0', group='1', rgba='0.15 0.15 0.15 1', density='0'),
        dict(name='ag95_spacer', type='cylinder', size=f'0.036 {SPACER / 2}', pos=f'0 0 {SPACER / 2}', group='3',
             rgba='0.15 0.15 0.15 1', density='0')]):
        g = ET.Element('geom', attrs)
        g.tail = ee.findall('geom')[0].tail
        ee.insert(at + k, g)
tree.write(path)

# --- URDFs ------------------------------------------------------------------------------------------------------
for path in (TWIN / 'assets' / 'kr1018_ag95.urdf', TWIN / 'assets' / 'kassow_kr1018' / 'kr1018.urdf'):
    tree = ET.parse(path)
    for j in tree.getroot().findall('joint'):
        if j.get('name') in cal and j.get('name').startswith('joint') and j.get('name') != 'joint_world':
            o = j.find('origin')
            p, r = origin(j.get('name'))
            o.set('xyz', fmt(p))
            o.set('rpy', fmt(r.as_euler('xyz')))
        if j.get('name') == 'gripper_base_joint':
            j.find('origin').set('xyz', f'0 0 {SPACER}')
    tree.write(path, xml_declaration=True, encoding='utf-8')
print('done')
