"""Native Taichi closest-point and ray queries on a CPU-built, threaded triangle BVH."""
import numpy as np
import taichi as ti
V=ti.types.vector(3,ti.f32)
I=ti.types.vector(3,ti.i32)

def build_mesh(verts, faces, *, return_order=False):
    tri=verts[faces].astype('f4')
    lower=tri.min(1); upper=tri.max(1); centers=(lower+upper)*.5
    lo=[]; hi=[]; links=[]; ids=[]
    def visit(order):
        node=len(lo)
        lo.append(lower[order].min(0));hi.append(upper[order].max(0))
        links.append([0,0,0])
        if len(order)<=4:
            links[node][:2]=[len(ids),len(ids)+len(order)]
            ids.extend(order)
        else:
            axis=int(np.ptp(centers[order],axis=0).argmax())
            sorted_ids=order[np.argsort(centers[order,axis],kind='stable')]
            mid=len(order)//2
            visit(sorted_ids[:mid]);visit(sorted_ids[mid:])
        links[node][2]=len(lo)
    visit(np.arange(len(faces)))
    result = np.asarray(lo,'f4'),np.asarray(hi,'f4'),np.asarray(links,'i4'),tri[ids]
    return (*result, np.asarray(ids)) if return_order else result

@ti.func
def nearest(p, a, b, c):
    ab=b-a; ac=c-a
    d1=ab.dot(p-a);d2=ac.dot(p-a);d3=ab.dot(p-b);d4=ac.dot(p-b)
    d5=ab.dot(p-c);d6=ac.dot(p-c)
    vc=d1*d4-d3*d2; vb=d5*d2-d1*d6; va=d3*d6-d5*d4
    s,t=0.,0.
    if d1<=0 and d2<=0: pass
    elif d3>=0 and d4<=d3: s=1.
    elif vc<=0 and d1>=0 and d3<=0: s=d1/(d1-d3)
    elif d6>=0 and d5<=d6: t=1.
    elif vb<=0 and d2>=0 and d6<=0: t=d2/(d2-d6)
    elif va<=0 and d4>=d3 and d5>=d6:
        t=(d4-d3)/((d4-d3)+(d5-d6)); s=1.-t
    else:
        inv=1./(va+vb+vc);s=vb*inv;t=vc*inv
    u=1.-s-t
    w=1.-u-s
    return (1.-s-w)*a+s*b+w*c

@ti.func
def intersect(p, ray, a, b, c):
    # Positive determinant is an entry through an outward-facing triangle.
    ab=b-a; ac=c-a; h=ray.cross(ac);det=ab.dot(h)
    t=1.e30
    if ti.abs(det)>1e-24:
        s=p-a; u=s.dot(h)/det; q=s.cross(ab); v=ray.dot(q)/det
        if u>=0. and v>=0. and u+v<=1.:
            hit=ac.dot(q)/det
            if hit>=0.:t=hit
    return t,det

@ti.data_oriented
class Mesh:
    def __init__(self, verts, faces, blade_face_count=None):
        lo,hi,links,tris,order=build_mesh(verts,faces,return_order=True)
        self.has_housing = blade_face_count is not None
        if self.has_housing:
            self.is_blade = ti.field(ti.i32, len(order))
            self.is_blade.from_numpy((order < blade_face_count).astype("i4"))
        self.node_count=len(lo)
        self.lo=ti.Vector.field(3,ti.f32,shape=len(lo)); self.lo.from_numpy(lo)
        self.hi=ti.Vector.field(3,ti.f32,shape=len(hi)); self.hi.from_numpy(hi)
        self.links=ti.Vector.field(3,ti.i32,shape=len(links)); self.links.from_numpy(links)
        self.a=ti.Vector.field(3,ti.f32,shape=len(tris));self.a.from_numpy(tris[:,0].copy())
        self.b=ti.Vector.field(3,ti.f32,shape=len(tris));self.b.from_numpy(tris[:,1].copy())
        self.c=ti.Vector.field(3,ti.f32,shape=len(tris));self.c.from_numpy(tris[:,2].copy())

    @ti.func
    def ray(self,p,ray,limit):
        tbest=limit; sign=0
        inv=V([1./(ray[k] if ti.abs(ray[k])>1e-20 else 1e-20) for k in ti.static(range(3))])
        node=0
        while node<self.node_count:
            a=(self.lo[node]-p)*inv;b=(self.hi[node]-p)*inv
            link=self.links[node]
            if ti.max(0.,ti.min(a,b).max())>ti.min(tbest,ti.max(a,b).min()):
                node=link[2]
            else:
                if link[1]!=0:
                    for j in range(link[0],link[1]):
                        t,det=intersect(p,ray,self.a[j],self.b[j],self.c[j])
                        if t<tbest:
                            tbest=t;sign=1 if det>0. else -1
                node+=1
        return sign,tbest

    @ti.func
    def query(self,p,reach):
        node=0; best=reach*reach; face=-1; point=ti.Vector.zero(ti.f32,3)
        while node<self.node_count:
            delta=p-ti.math.clamp(p,self.lo[node],self.hi[node])
            link=self.links[node]
            if delta.norm_sqr()>best:
                node=link[2]
            else:
                if link[1]!=0:
                    for j in range(link[0],link[1]):
                        a=self.a[j]; b=self.b[j]; c=self.c[j]
                        ab=b-a; ac=c-a
                        if ab.cross(ac).norm()>1e-6*(ab.norm_sqr()+ac.norm_sqr()+(b-c).norm_sqr()):
                            near=nearest(p,a,b,c); dist=(near-p).norm_sqr()
                            if dist<best:
                                best=dist; face=j;point=near
                node+=1
        sign=1.
        if face>=0 and (p>=self.lo[0]).all() and (p<=self.hi[0]).all():
            votes=0
            for axis in range(3):
                direction=ti.Vector.zero(ti.f32,3);direction[axis]=1.
                normal,_=self.ray(p,direction,1e20)
                votes+=int(normal<0)
            if votes>=2:sign=-1.
        return face,point,sign
