"""Connect Four on the table with three arms: the shared arm's two looks at the rack, the most air first (on paper).

    python -m edwin_sim.twolooks_rack waiting.json looks.json      # waiting: {"1": [[x, y]...], "2": ..., "4": ...}

Not ``twolooks look``: that one tries a grid of cameras 0.30 m up and more, beside the board, and finds none for the rack.
The ones that work are lower and farther out, so this one starts from poses of the arm and walks to better ones.
A pose counts when the rack's 8 corners are in the picture, the picture is level within 8 deg, the camera at most 65 deg
steep and at least 20 deg off the rack's edge-on line, nothing of any arm and no disc on the table in front of the face, and
``twolooks.Side.refuse`` has nothing against it.
"""
import json, math, sys, time, numpy as np, mujoco
from edwin_sim import twolooks as T, lookpose as P, lookfind as F, layout_gen3_lite as L
from edwin_sim.gen3lite import rotz
from edwin_real import model as M
SHARE=.15
def main():
    W=json.load(open(sys.argv[1])); out={}
    for side in ("right","left"):
        t0=time.time(); rng=np.random.default_rng(2); S=T.Side("connect4",side,W); f=S.face; pl=S.pl; air=S.air
        n=np.r_[f[:,:2].mean(0)-np.array([L.D_ARM,0]),0]; n/=np.linalg.norm(n); mid=f.mean(0); pos,yaw=L.arm_base_pose(2)
        a,b,c=f[0],f[1],f[2]; cells=np.array([a+(c-a)*u+(b-a)*v for u in (np.arange(7)+.5)/7 for v in (np.arange(6)+.55)/6.2])+n*.002
        def cam(Q):
            R,p=M.frames(Q); return p[:,5]+R[:,5]@S.lens_h, R[:,5]@S.Tc
        def quick(Q):
            l,R=cam(Q); v=l-mid; sq=(v@n)/np.linalg.norm(v,axis=1); st=np.degrees(np.arctan2(l[:,2],np.linalg.norm(l[:,:2]-[L.D_ARM,0],axis=1)))
            bad=np.maximum(0,abs(R[:,2,0])-.139)*3+np.maximum(0,st-65)/30+np.maximum(0,.34-sq)*3
            hold=np.array([P.in_picture(R[i],l[i],S.board,F.KEEP).mean() for i in range(len(Q))])
            sh=np.array([F.size_in_picture(R[i],l[i],f) if hold[i]==1 else 0 for i in range(len(Q))])
            return -(bad+(1-hold)+np.maximum(0,SHARE-sh)*2), l,R,sq,st,sh
        def front(q,l):
            """face points with a folded arm or a disc in front."""
            pl._pose(q,T.GRIP_OPEN); L0=pos+rotz(yaw)@l; k=0
            for p in pos+cells@rotz(yaw).T:
                v=p-L0
                for g,w in pl.what.items():
                    if w not in ("arm","piece") or pl.d.geom_xpos[g][2]<-1: continue
                    r=np.linalg.norm(np.cross(pl.d.geom_xpos[g]-L0,v))/np.linalg.norm(v)
                    if r>pl.m.geom_rbound[g] and pl.m.geom_rbound[g]>0: continue
                    d=mujoco.mj_rayMesh(pl.m,pl.d,g,L0,v,None) if pl.m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH else mujoco.mju_rayGeom(pl.d.geom_xpos[g],pl.d.geom_xmat[g],pl.m.geom_size[g],L0,v,pl.m.geom_type[g],None)
                    if 0<=d<1: k+=1; break
            return k
        def full(q,l):
            if S.refuse(q,l): return -1
            S.one.fingers(T.GRIP_OPEN)
            if S.one.hidden(q,l,cells).any() or front(q,l): return -1
            return air.fast(q,T.GRIP_OPEN,.15)
        o=quick(S.Q)[0]; pool=S.Q[np.argsort(-o)[:600]]
        for step in (.2,.12,.08):                                  # into the allowed region
            for _ in range(5):
                X=np.vstack([pool,pool[rng.integers(len(pool),size=3000)]+rng.normal(0,step,(3000,6))]); X=X[(abs(X)<=S.lim).all(1)]
                o=quick(X)[0]; pool=X[np.argsort(-o)[:600]]
        o,l,*_=quick(pool); good=[(full(q,l[i]),q) for i,q in enumerate(pool) if o[i]>=-1e-9]; good=[g for g in good if g[0]>0]
        print(side,"in the allowed region",int((o>=-1e-9).sum()),"free",len(good),f"{time.time()-t0:.0f} s",flush=True)
        good.sort(key=lambda g:-g[0]); good=good[:60]
        for step in (.2,.12,.08,.05,.03,.015):
            for _ in range(3):
                if not good: break
                K=np.array([g[1] for g in good]); X=K[rng.integers(len(K),size=500)]+rng.normal(0,step,(500,6)); X=X[(abs(X)<=S.lim).all(1)]
                o,l,*_=quick(X); good+=[(full(q,l[i]),q) for i,q in enumerate(X) if o[i]>=-1e-9]
                good=sorted((g for g in good if g[0]>0),key=lambda g:-g[0])[:60]
            if time.time()-t0>500: break
        res=[]
        for a_,q in good:
            if any(np.max(abs(q-np.array(r["q"])))<.15 for r in res): continue
            _,l,R,sq,st,sh=quick(q[None]); trip,why=S.trip(q)
            if not trip: print("  no way:",round(1000*a_),why[:100]); continue
            A=air(q); r=dict(q=q.tolist(),air=A[0],nearest=A[1],share=float(sh[0]),square=float(sq[0]),steep=float(st[0]),lens=(1000*(l[0]-[L.D_ARM,0,0])).round().tolist(),
                 up=bool(R[0][2,1]>0),seconds_there=trip[0],air_on_the_way=trip[2][0],nearest_on_the_way=trip[2][1],tilt=math.degrees(math.asin(R[0][2,0])),strain=float(P.strain(q)))
            S.one.fingers(T.GRIP_OPEN); seen={}
            for k,s in T.everything(S.t).items():
                if k[1] not in "24" or S.t.places[k].kind!="slot": continue
                g=np.linspace(-1,1,5); h=np.array([s.size[0]/2,s.size[0]/2,s.size[1]/2]); p=np.array([[x,y,z] for x in g for y in g for z in (-1,1) if math.hypot(x,y)<=1.01])*h
                p=(p@s.R.T+s.pos-pos)@rotz(yaw); seen[k]=round(float((P.in_picture(R[0],l[0],p,F.KEEP)&~S.one.hidden(q,l[0],p)).mean()),2)
            r["seen"]={k:v for k,v in seen.items() if v>.05}; res.append(r)
            print(" ",side,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k!="q"},flush=True)
            if len(res)>=5: break
        out[side]=res
        print(f"{side} {time.time()-t0:.0f} s",flush=True)
        json.dump(out,open(sys.argv[2],"w"),indent=1)

if __name__ == "__main__":
    main()
