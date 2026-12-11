"""Visual, object-frame stroke selection using fitted demonstration effects and damped IK."""
import numpy as np
from scipy.spatial.transform import Rotation

from table_pose import TablePose, rot2, wrist_frame, wrap
from tip_xy import TipXYLimit


class PushPolicy:
    def __init__(self, model, urdf, compact_transit=False, *, act_prior_scale=0.15, retract_yaw_gate=False):
        if act_prior_scale not in (0.0, 0.15):
            raise ValueError("act_prior_scale must be 0 or 0.15")
        self.act_prior_scale = act_prior_scale
        self.retract_yaw_gate = retract_yaw_gate
        self.compact_transit = compact_transit
        self.model=model
        self.feedback=str(model["skill_mode"])=="feedback"
        if retract_yaw_gate and str(model["skill_mode"]) != "diverse":
            raise ValueError("the retract yaw experiment requires the diverse policy")
        self.vision=TablePose(model)
        self.robot=TipXYLimit(urdf,.05)
        self.reset()

    def reset(self):
        self.phase='observe';self.block=None;self.pad=None
        self.side='left';self.base={};self.cooldown={};self.strokes=0
        self.last_score=[0.,0.];self.t=0;self.age=0;self.last_mode=-1

    def observe(self,t,images,state):
        self.state=state
        wrists=[state[s+'_ee_pose'] for s in ('left','right')]
        if self.pad is None and t%4==0:
            p,score=self.vision.detect(images,wrists,'pad')
            self.last_score[1]=score
            if score>.51:self.pad=p
        if t%4==0 or self.block is None:
            p,score=self.vision.detect(images,wrists,'block',self.block)
            self.last_score[0]=score
            if score>.48:self.block=p
        self.t=t

    def plan(self):
        R=rot2(self.block[2])
        error=np.r_[R.T@(self.pad[:2]-self.block[:2]),wrap(self.pad[2]-self.block[2])*.043]
        if np.linalg.norm(error[:2])<.0045 and abs(error[2])<.043*.095:
            self.phase='home';return
        bank=self.model['push_bank']
        effects=bank[:,8:].copy();effects[:,2]*=.043
        lengths=np.clip((effects@error)/(np.sum(effects**2,axis=1)+1e-8),.006,.13)
        predicted=effects*lengths[:,None]
        cost=np.linalg.norm(error-predicted,axis=1)
        for i,until in self.cooldown.items():
            if self.strokes<until:cost[i]+=.055
        idx=int(np.argmin(cost))
        if self.feedback:
            from contact_feedback import select
            idx, length = select(self)
            lengths[idx] = length
        self.last_mode=idx
        row=bank[idx]
        self.direction=R@row[2:4]
        self.jaw=R@row[4:6]
        if np.linalg.norm(self.jaw)<.5:self.jaw=np.array([-self.direction[1],self.direction[0]])
        self.jaw/=np.linalg.norm(self.jaw)
        self.contact=self.block[:2]+R@row[:2]
        self.start=self.contact-.020*self.direction
        self.last_xy=self.start.copy()
        self.length=float(lengths[idx]);self.height=float(np.clip(row[6],.766,.774))
        self.grip=float(np.clip(row[7],0,1))
        midpoint=self.contact+.4*self.length*self.direction
        self.side='left' if midpoint[0]<0 else 'right'
        self.begin=self.block.copy();self.travel=0.;self.strokes+=1
        self.change('above')

    def near_center_yaw_ok(self):
        if self.feedback:
            return abs(wrap(self.block[2]-self.pad[2])) < .09
        if self.retract_yaw_gate:
            return abs(wrap(self.block[2]-self.pad[2])) < .095
        return True

    def change(self,phase):
        self.phase=phase;self.age=0

    def targets(self,base):
        self.age+=1
        if self.phase=='observe' and self.block is not None and self.pad is not None:self.plan()
        out=np.empty_like(base)
        for side,start in [('left',0),('right',7)]:
            q=np.array(self.state[side+'_arm_joint_state'])
            m=wrist_frame(self.state[side+'_ee_pose'])
            pos,rot,origins,axes=self.robot.fk(q)
            if side not in self.base:self.base[side]=m[:3,:3]@rot.T
            world=self.base[side]
            tip=m[:3,3]+m[:3,0]*.15757
            if side!=self.side or self.phase in ('home','observe'):
                out[:,start:start+6]=q+np.clip(-q,-.065,.065)
                out[:,start+6]=1
                continue
            if self.phase in ('above','lower'):
                xy=self.start
            else:
                xy=self.start+self.direction*self.travel
            if self.feedback:
                if self.phase=='push':
                    from contact_feedback import next_push_target
                    xy=next_push_target(self,tip)
                if self.phase=='retract':
                    xy=self.last_xy
            clearance = .809 if self.compact_transit else .835
            z=clearance if self.phase in ('above','retract') else self.height
            target=np.r_[xy,z]
            jaw=np.r_[self.jaw,0.]
            if jaw@m[:3,1]<0:jaw=-jaw
            down=np.array([0.,0.,-1.])
            ori=np.column_stack([down,jaw,np.cross(down,jaw)])
            dp=target-tip;dr=Rotation.from_matrix(ori@m[:3,:3].T).as_rotvec()
            if self.phase=='above' and np.linalg.norm(dp)<.004 and np.linalg.norm(dr)<.1:self.change('lower')
            elif self.phase=='lower' and np.linalg.norm(dp)<.003:self.change('push')
            elif self.phase=='push':
                self.travel+=.002
                if ((not self.feedback and self.travel>=self.length+.020) or self.age>160 or
                        (self.block is not None and np.linalg.norm(self.block[:2]-self.pad[:2])<.004
                         and self.near_center_yaw_ok())):
                    self.change('retract')
            elif self.phase=='retract' and tip[2]>clearance-.011:
                if np.linalg.norm(self.block[:2]-self.begin[:2])<.004:self.cooldown[self.last_mode]=self.strokes+3
                self.change('observe')
            if self.age>95 and self.phase in ('above','lower'):
                self.cooldown[self.last_mode]=self.strokes+3
                self.change('retract')
            step_limit = .003 if self.phase == 'lower' else .009
            if self.compact_transit and min(tip[2], z) > .787:
                step_limit = .013
            elif self.compact_transit and self.phase == 'lower' and tip[2] > .787:
                step_limit = .006
            dp*=min(1,step_limit/max(np.linalg.norm(dp),1e-8))
            dr*=min(1,.12/max(np.linalg.norm(dr),1e-8))
            # Regularize each of the three pre-existing ACT commands toward the
            # object-frame Cartesian constraint, with bounded joint-space prior.
            jt=world@np.cross(axes,pos+rot[:,0]*.15757-origins).T
            jac=np.vstack((jt,.18*world@np.array(axes).T))
            prior=np.clip(base[:,start:start+6]-q,-.06,.06)
            pinv=jac.T@np.linalg.solve(jac@jac.T+.00006*np.eye(6),np.eye(6))
            update=(pinv@np.r_[dp,.18*dr])+(prior@(np.eye(6)-pinv@jac).T)*self.act_prior_scale
            out[:,start:start+6]=np.clip(q+np.clip(update,-.08,.08),*[np.array(self.robot.bounds)[:,i] for i in (0,1)])
            out[:,start+6]=self.grip
        info=dict(phase=self.phase,arm=self.side,mode=self.last_mode,strokes=self.strokes,
                  block=None if self.block is None else self.block.tolist(),pad=None if self.pad is None else self.pad.tolist(),
                  score=self.last_score)
        return out,info
