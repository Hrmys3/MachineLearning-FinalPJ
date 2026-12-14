from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.linalg import solve
from mlpj.pusht.coverage import target_coverage

def mat(rot,pos):
    m=np.eye(4);m[:3,:3]=rot;m[:3,3]=pos;return m
def arr(s):return np.fromstring(s,sep=' ')
def rot(q):return R.from_quat(np.roll(q,-1)).as_matrix()
def wrap(x):return np.arctan2(np.sin(x),np.cos(x))
class Expert:
    def __init__(self,up):
        root=ET.parse(up/'Assets/Robots/x5/X5A.urdf');self.axes=[];self.orig=[]
        for i in range(1,7):
            el=root.find(f"joint[@name='joint{i}']");o=el.find('origin')
            self.orig.append(mat(R.from_euler('xyz',arr(o.get('rpy'))).as_matrix(),arr(o.get('xyz'))))
            self.axes.append(arr(el.find('axis').get('xyz')))
        self.base=None;self.phase='approach';self.count=0;self.offset=np.zeros(2);self.tiplen=.15757
    def fk(self,q):
        m=np.eye(4);pts=[];axes=[]
        for o,a,v in zip(self.orig,self.axes,q):
            m=m@o;pts.append(m[:3,3].copy());axes.append(m[:3,:3]@a);m=m@mat(R.from_rotvec(a*v).as_matrix(),[0,0,0])
        return m,np.array(pts),np.array(axes)
    def act(self,i,obs,snap,original):
        q=np.asarray(obs['left_arm_joint_state']).flatten();ee=np.asarray(obs['left_ee_pose']).flatten();E=rot(ee[3:]);m,pts,axes=self.fk(q)
        if self.base is None:self.base=mat(E,ee[:3])@np.linalg.inv(m)
        if i<30:return original
        objects=snap()['objects'];t,g=(np.array(objects[k]) for k in ('t','target_t'))
        yaw=lambda p:np.arctan2(rot(p[3:])[1,0],rot(p[3:])[0,0])
        angle=yaw(t);angerr=wrap(yaw(g)-angle);u=np.array([np.cos(angle),np.sin(angle)]);v=np.array([-u[1],u[0]])
        tip=ee[:3]+E[:,0]*self.tiplen
        goalvec=g[:2]-t[:2];cov=target_coverage(t,g)
        ga=yaw(g);U=np.array([np.cos(ga),np.sin(ga)]);V=np.array([-U[1],U[0]])
        if self.phase=='approach':
            # Start each stroke in free space behind two known outline faces.
            du,dv=U@goalvec,V@goalvec
            if abs(du)>=.6*abs(dv) and du>0:
                self.n=U;self.y=V;self.arm=-.040*U;self.aperture=.015
            elif abs(dv)>.001:
                sign=np.sign(dv);self.n=sign*V
                b1=-.030*U-sign*.030*V;b2=.014*U-sign*.010*V
                self.y=(b2-b1)/np.linalg.norm(b2-b1);self.arm=(b1+b2)/2;self.aperture=np.linalg.norm(b2-b1)/2
            else:
                self.n=-U;self.y=V;self.arm=.04*U;self.aperture=.004
            self.anchor=t[:2]+self.arm
            self.end=self.n@goalvec
            self.shift=-.024
            self.phase='above';self.count=0
        y=np.r_[self.y,0];x=np.array([0,0,-1]);desired=np.column_stack((x,y,np.cross(x,y)))
        if np.dot(E[:,1],y)<0:desired[:,1:]*=-1
        target=self.anchor+self.shift*self.n
        z=.823 if self.phase in ('above','up','home') else .770
        if self.phase=='above' and np.linalg.norm(tip[:2]-target)<.002 and abs(tip[2]-z)<.002 and E[:,1]@desired[:,1]>.998 and -E[2,0]>.998:self.phase='lower'
        if self.phase=='lower' and tip[2]<.772:self.phase='stroke'
        if self.phase=='stroke':
            self.shift+=.0018;self.count+=1
            if self.n@goalvec<.0015 or self.shift>self.end+.015 or self.count>=105:
                self.phase='up'
        if self.phase=='up' and tip[2]>.820:
            self.phase='home' if cov>.83 and np.linalg.norm(goalvec)<.0055 and abs(angerr)<np.deg2rad(6) else 'approach'
        dp=np.r_[target,z]-tip;dr=R.from_matrix(desired@E.T).as_rotvec()
        dp*=min(1,(.002 if self.phase=='lower' else .008)/max(np.linalg.norm(dp),1e-9));dr*=min(1,.09/max(np.linalg.norm(dr),1e-9))
        world_axes=axes@self.base[:3,:3].T;world_pts=pts@self.base[:3,:3].T+self.base[:3,3]
        J=np.vstack((np.cross(world_axes,tip-world_pts).T,world_axes.T*.18));dq=J.T@solve(J@J.T+np.eye(6)*.00005,np.r_[dp,dr*.18],assume_a='pos')
        a=q+np.clip(dq,-.065,.065)
        if self.phase=='home':a=q+np.clip(-q,-.045,.045)
        if i%10==0:print('EXPERT',i,self.phase,tip.round(4),t[:2].round(4),round(np.degrees(angerr),2),round(cov,3),flush=True)
        original['left_arm_joint_state']=a.tolist();original['left_ee_joint_state']=[1. if self.phase=='home' else (self.aperture+.010)/.054]
        return original
