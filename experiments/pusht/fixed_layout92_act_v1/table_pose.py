"""Calibrated full-table T and pad detection from RGB, without layout metadata."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from visual_retarget import wrist_frame, OUTLINE

PAD = np.array([[-.042,-.034],[-.042,.034],[-.022,.034],[-.022,.01],[.042,.01],[.042,-.01],[-.022,-.01],[-.022,-.034]])
CAMS = ('cam_head','cam_left_wrist','cam_right_wrist')
ORIGIN = np.array([-.57,-.39])
RES = .002
SIZE = (570,220)


def rot2(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


class TablePose:
    def __init__(self,model):
        self.model=model
        self.templates={}
        for kind,outline in [('block',OUTLINE),('pad',PAD)]:
            bank=[]
            for a in np.deg2rad(np.arange(-180,180,5)):
                mask=np.zeros((55,55),np.uint8)
                cv2.fillPoly(mask,[np.rint(outline @ rot2(a).T/RES+27).astype(np.int32)],1)
                bank.append((a,mask,int(mask.sum())))
            self.templates[kind]=bank

    def masks(self,images,poses,kind):
        transforms=[self.model['head_camera']]+[wrist_frame(p)@e for p,e in zip(poses,self.model['wrist_cal'])]
        plane=np.column_stack(([RES,0,0],[0,RES,0],np.r_[ORIGIN,.780 if kind=='block' else .7655]))
        result=[]
        for key,k,ext in zip(CAMS,self.model['cam_k'],transforms):
            if key not in images:
                continue
            im=images[key].astype(np.int16)
            r,g,b=im.transpose(2,0,1)
            if kind=='block':
                mask=(r>185)&(r-g>65)&(r-b>32)
            else:
                mask=(r>65)&(r<166)&(r-g>=4)&(r-g<26)&(abs(g-b)<12)
            mat=plane.copy()
            mat[:,2]-=ext[:3,3]
            h=k@np.diag([1,-1,-1])@ext[:3,:3].T@mat
            warp=cv2.warpPerspective(mask.astype(np.uint8),h,SIZE,flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
            if key!='cam_head':
                yy,xx=np.ogrid[:SIZE[1],:SIZE[0]]
                warp[h[2,0]*xx+h[2,1]*yy+h[2,2]<=0]=0
            result.append(warp)
        return result

    def detect(self,images,poses,kind,prior=None):
        views=self.masks(images,poses,kind)
        union=np.maximum.reduce(views)
        _,_,stats,_=cv2.connectedComponentsWithStats(union)
        boxes=[s for s in stats[1:] if s[4]>35 and max(s[2:4])<100]
        best=None; high=0.
        for x,y,w,h,_ in sorted(boxes,key=lambda s:-s[4])[:5]:
            x0=max(0,x-28);y0=max(0,y-28)
            crop=union[y0:y+h+28,x0:x+w+28]
            if min(crop.shape)<55:continue
            integral=cv2.integral(crop,sdepth=cv2.CV_32S)
            count=integral[55:,55:]-integral[:-55,55:]-integral[55:,:-55]+integral[:-55,:-55]
            for yaw,mask,area in self.templates[kind]:
                inter=cv2.matchTemplate(crop,mask,cv2.TM_CCORR)
                iou=inter/(area+count-inter+1e-5)
                _,score,_,loc=cv2.minMaxLoc(iou)
                pos=ORIGIN+(np.array(loc)+[x0+27,y0+27])*RES
                if prior is not None:
                    score-=min(.25,1.5*np.linalg.norm(pos-prior[:2]))+.015*abs(wrap(yaw-prior[2]))
                if score>high:high=score;best=np.r_[pos,yaw]
        return best,high
