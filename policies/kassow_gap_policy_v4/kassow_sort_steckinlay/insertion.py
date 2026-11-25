"""Align the physically held carton with a slot during the last part of the demonstration."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

class Insertion:
    def __init__(self, asset, mount, surface_z, crate_rot):
        self.model=mj.MjModel.from_xml_path(str(asset))
        self.state=mj.MjData(self.model)
        self.flange=self.model.body('end_effector').id
        self.mount=R.from_quat(mount[3:])
        self.origin=np.array(mount[:3])+[0,0,surface_z]
        self.normal=crate_rot.apply([0,0,1])
        self.offset=None

    def pose(self,q):
        self.state.qpos[:7]=q
        mj.mj_kinematics(self.model,self.state)
        return (self.origin+self.mount.apply(self.state.xpos[self.flange]),
                self.mount*R.from_matrix(self.state.xmat[self.flange].reshape(3,3)))

    def target(self,t,q,actual_q,carton):
        if t<11.3:
            return q
        if self.offset is None:
            point,rot=self.pose(actual_q)
            self.offset=rot.inv().apply(np.array(carton[:3])-point)
            self.relative=rot.inv()*R.from_quat(carton[3:])
        rot=self.goal_rotation*self.relative.inv()
        goal=self.goal_point-rot.apply(self.offset)
        # Clear the cardboard first, then descend along the crate normal and release.
        clearance=np.interp(t,[11.3,12.8,14.12,14.95,16.1],[.18,.17,0,0,.085])
        goal=goal+clearance*self.normal
        u=np.clip((t-11.3)/1.55,0,1)
        w=u*u*(3-2*u)
        p0,r0=self.pose(q)
        p=p0+w*(goal-p0)
        desired=R.from_rotvec(w*(rot*r0.inv()).as_rotvec())*r0
        jpos=np.zeros((3,self.model.nv))
        jrot=jpos.copy()
        q=q.copy()
        for _ in range(10):
            at,orientation=self.pose(q)
            error=np.r_[self.mount.inv().apply(p-at),self.mount.inv().apply((desired*orientation.inv()).as_rotvec())]
            if np.linalg.norm(error)<2e-5:
                break
            mj.mj_comPos(self.model,self.state)
            mj.mj_jacBody(self.model,self.state,jpos,jrot,self.flange)
            jac=np.vstack((jpos,jrot))[:,:7]
            q+=jac.T@np.linalg.solve(jac@jac.T+.0002*np.eye(6),error)
        return q
