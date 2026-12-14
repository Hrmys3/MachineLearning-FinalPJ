"""Development variant that permits a visually confirmed exit from home."""
import math

import numpy as np

from mlpj.pusht.coverage import target_coverage
from push_skill_policy import PushPolicy
from table_pose import wrap


def projected_pose(xy_yaw):
    x,y,yaw=xy_yaw
    return (x,y,0,math.cos(yaw/2),0,0,math.sin(yaw/2))


class RecoverableHomePolicy(PushPolicy):
    def reset(self):
        super().reset()
        self.wrist_streak=0
        self.recovery=None

    def observe(self,t,images,state):
        prior=self.block
        super().observe(t,images,state)
        self.recovery=None
        if self.phase!="home":
            self.wrist_streak=0
            return
        if t%4:
            return
        wrist_key="cam_right_wrist"
        wrists=[state[s+"_ee_pose"] for s in ("left","right")]
        estimate,score=self.vision.detect({wrist_key:images[wrist_key]},wrists,"block",prior)
        coverage=None
        if score>.48:
            coverage=target_coverage(projected_pose(estimate),projected_pose(self.pad))
        self.wrist_streak=self.wrist_streak+1 if coverage is not None and coverage<.78 else 0
        distance=float(np.linalg.norm(self.block[:2]-self.pad[:2]))
        yaw=abs(float(wrap(self.block[2]-self.pad[2])))
        trigger=bool(self.wrist_streak>=3 and self.last_score[0]>.48 and (distance>=.0045 or yaw>=.095))
        self.recovery=dict(right_wrist_score=float(score),right_wrist_coverage=coverage,
                           streak=self.wrist_streak,full_center_m=distance,full_yaw_rad=yaw,triggered=trigger)
        if trigger:
            self.change("observe")
            self.wrist_streak=0

    def targets(self,base):
        targets,info=super().targets(base)
        if self.recovery is not None:
            info["home_recovery"]=self.recovery
        return targets,info
