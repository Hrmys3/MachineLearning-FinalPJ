"""Replanarize demonstrated push effects at candidate contacts on the T boundary."""
import numpy as np

from table_pose import OUTLINE, rot2, wrap


def fit_mobility(examples):
    # Closed fingers approximate a point pusher. An eccentric contact adds torque.
    x=examples[examples[:,7]<.1]
    d=x[:,2:4]
    torque=(x[:,0]*d[:,1]-x[:,1]*d[:,0])/.04
    inputs=np.column_stack((d,torque))
    outputs=x[:,8:]*[1,1,.04]
    weights=np.ones(len(x))
    for _ in range(4):
        coef=np.linalg.solve(inputs.T@(weights[:,None]*inputs)+.001*np.eye(3),
                             inputs.T@(weights[:,None]*outputs))
        weights=1/np.maximum(1,np.linalg.norm(inputs@coef-outputs,axis=1)/.3)
    return coef, float(np.median(x[:,6])), len(x)


def boundary_bank(coef,height):
    modes=[]
    for p,q in zip(OUTLINE,np.roll(OUTLINE,-1,axis=0)):
        edge=q-p
        normal=np.array([edge[1],-edge[0]])/np.linalg.norm(edge)
        for fraction in (.12,.3,.5,.7,.88):
            point=p+fraction*edge
            for tilt in (-.32,0.,.32):
                direction=rot2(tilt)@normal
                anchor=point-.007*direction
                torque=(anchor[0]*direction[1]-anchor[1]*direction[0])/.04
                effect=np.r_[direction,torque]@coef
                jaw=np.array([-direction[1],direction[0]])
                modes.append(np.r_[anchor,direction,jaw,height,0.,effect[:2],effect[2]/.04])
    return np.stack(modes)


def select(policy):
    R=rot2(policy.block[2])
    error=np.r_[R.T@(policy.pad[:2]-policy.block[:2]),wrap(policy.pad[2]-policy.block[2])]
    bank=policy.model['push_bank']
    # Compare the same short predicted stroke in the current object frame.
    # Include rotation in the translation integral for a curved path.
    effects=bank[:,8:]
    dist=np.linalg.norm(error[:2])
    yaw_weight=.045 if dist>.06 else .064
    best=(np.inf,0,.01)
    bounds=np.minimum(.22,.65/np.maximum(.001,abs(effects[:,2])))
    for u in (.05,.1,.2,.4,.65,.85,1.):
        L=np.maximum(.003,u*bounds)
        a=effects[:,2]*L
        sinc=np.sinc(a/np.pi);cosc=.5*a*np.sinc(a/(2*np.pi))**2
        dx=L*(sinc*effects[:,0]-cosc*effects[:,1])
        dy=L*(cosc*effects[:,0]+sinc*effects[:,1])
        score=np.hypot(np.hypot(error[0]-dx,error[1]-dy),yaw_weight*wrap(error[2]-a))
        # Prefer well-supported broad contacts when effects are comparable.
        score+=np.where(np.arange(len(bank))<3,0,.001)
        for i,until in policy.cooldown.items():
            if policy.strokes<until:score[i]+=.04
        idx=score.argmin()
        if score[idx]<best[0]:best=(score[idx],int(idx),float(L[idx]))
    return best[1:]


def next_push_target(policy,tip):
    r=policy.model['push_bank'][policy.last_mode]
    R=rot2(policy.block[2])
    direction=R@r[2:4]
    dis=policy.block[:2]-policy.begin[:2]
    progress=np.dot(dis,policy.direction)
    anchor=policy.block[:2]+R@r[:2]
    lateral=anchor-tip[:2]
    lateral-=np.dot(lateral,direction)*direction
    forward=policy.start+policy.travel*policy.direction
    # Track the moving contact instead of penetrating indefinitely if the
    # observed block stops. The near surface is visible only intermittently.
    if policy.travel>.018:
        forward=tip[:2]+direction*.004+np.clip(lateral,-.002,.002)
        lead=(forward-anchor)@direction
        forward-=max(0,lead-.008)*direction
    if policy.age>18 and (progress>policy.length*np.linalg.norm(r[8:10]) or
                          (np.linalg.norm(policy.block[:2]-policy.pad[:2])<.0038 and
                           abs(wrap(policy.block[2]-policy.pad[2]))<.09) or
                          abs(wrap(policy.block[2]-policy.begin[2]))>.64):
        policy.change('retract')
    policy.last_xy=forward
    return forward
