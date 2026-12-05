"""Estimate T displacement from calibrated RGB during free-space repositioning."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

OUTLINE = np.array([[-.04,-.03],[-.04,.03],[-.02,.03],[-.02,.01],[.04,.01],[.04,-.01],[-.02,-.01],[-.02,-.03]])
ORIGIN = np.array([-.65, -.45])
RESOLUTION = .002
PLANE_Z = .780


def wrist_frame(ee):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat(np.roll(ee[3:], -1)).as_matrix()
    mat[:3, 3] = ee[:3]
    return mat


class VisualRetarget:
    def __init__(self, model):
        self.model = model
        self.templates = []
        for deg in range(-180, 180, 5):
            angle = Rotation.from_euler('z', deg, degrees=True).as_matrix()[:2,:2]
            outline = OUTLINE @ angle.T / RESOLUTION + 26
            mask = np.zeros((53, 53), dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(outline).astype(np.int32)], 1)
            self.templates.append((np.deg2rad(deg), mask, mask.sum()))
        self.reset()

    def reset(self):
        self.offset = np.zeros(3)
        self.samples = []
        self.segment = -1

    def estimate(self, images, ee):
        union = np.zeros((240, 260), dtype=np.uint8)
        extrinsics = (self.model['head_camera'], wrist_frame(ee) @ self.model['wrist_camera'])
        plane = np.column_stack(([RESOLUTION,0,0],[0,RESOLUTION,0],np.r_[ORIGIN,PLANE_Z]))
        yy, xx = np.indices(union.shape)
        for i, (key, pose) in enumerate(zip(('cam_head','cam_left_wrist'), extrinsics)):
            pixels = images[key].astype(np.int16)
            red = ((pixels[...,0]>190) & (pixels[...,0]-pixels[...,1]>70) &
                   (pixels[...,0]-pixels[...,2]>35)).astype(np.uint8)
            transform = plane.copy()
            transform[:,2] -= pose[:3,3]
            homography = self.model['intrinsics'][i] @ np.diag([1,-1,-1]) @ pose[:3,:3].T @ transform
            warped = cv2.warpPerspective(red, homography, (260,240),
                                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            warped[homography[2,0]*xx+homography[2,1]*yy+homography[2,2]<=0] = 0
            union |= warped
        best = -1
        count = union.sum()
        for yaw, mask, area in self.templates:
            response = cv2.matchTemplate(union, mask, cv2.TM_CCORR)
            _, overlap, _, xy = cv2.minMaxLoc(response)
            score = overlap / (count+area-overlap+1e-8)
            if score > best:
                best = score
                pose = np.r_[ORIGIN+(np.array(xy)+26)*RESOLUTION, yaw]
        return pose, float(best)

    def update(self, step, images, ee):
        offset, confidence = self.segment_offset(step, images, ee)
        if 'depth_steps' in self.model:
            if step == 0:
                self.depth = float(self.model['depth_mean'])
            matches = np.flatnonzero(self.model['depth_steps'] == step)
            if len(matches):
                i = matches[0]
                pose, confidence = self.estimate(images, ee)
                if confidence >= .5:
                    self.depth = float(self.model['depth_mean'] + self.model['depth_gains'][i]
                                       * (pose[1]-self.model['depth_centers'][i]))
            offset = np.r_[offset, self.depth]
        return offset, confidence

    def segment_offset(self, step, images, ee):
        confidence = None
        for i,(start,freeze,end) in enumerate(self.model['windows']):
            if start <= step <= end:
                if self.segment != i:
                    self.reset()
                    self.segment = i
                if step <= freeze and (step-start)%3 == 0:
                    pose,confidence = self.estimate(images, ee)
                    if confidence >= .5:
                        error = pose-self.model['reference_pose'][i]
                        error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
                        self.samples.append(error)
                        self.offset = np.clip(np.median(self.samples[-5:],axis=0),
                                              [-.03,-.03,-.25],[.03,.03,.25])
                return self.offset.copy(), confidence
        return np.zeros(3), confidence
