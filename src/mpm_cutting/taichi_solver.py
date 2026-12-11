"""CUDA Taichi implementation of the full-particle, single-stroke TLMPM/MUSL peeling case."""
import numpy as np
import taichi as ti
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .ti_geometry import Mesh,V

def field(data,n=None,dtype=ti.f32):
    shape=data.shape if n is None else data.shape[:-1]
    f=ti.field(dtype,shape) if n is None else ti.Vector.field(n,dtype,shape=shape)
    f.from_numpy(np.ascontiguousarray(data))
    return f

def vec(n,dim=3):return ti.Vector.field(dim,ti.f32,shape=n)

@ti.func
def zero():return ti.Vector.zero(ti.f32,3)

@ti.func
def unit(x):
    v=zero()
    if x.norm_sqr()>0:v=x/x.norm()
    return v

@ti.func
def rotate(q,x,sign):
    axis=V([q[0],q[1],q[2]])
    return x*(2*q[3]*q[3]-1)+axis*(2*axis.dot(x))+axis.cross(x)*q[3]*2*sign

@ti.func
def elastic_rotation(F):
    u,_,v=ti.svd(F,ti.f32)
    return u@v.transpose()

@ti.func
def tangent(u,old,n,rel,jn,mass,dt,static,sliding,gk,gc):
    vt=rel-n.dot(rel)*n
    axis=old.cross(n);cos=old.dot(n)
    carried=zero()
    if cos>-.999999:
        carried=u+axis.cross(u)+axis.cross(axis.cross(u))/(1.+cos)
        carried-=carried.dot(n)*n
    spring=gk*mass/dt;drag=2*gc*ti.sqrt(gk)*mass
    jt=-spring*carried-drag*vt; mode=0
    if jt.norm()<=static*jn:carried+=dt*vt
    else:
        direction=unit(jt)
        if vt.norm_sqr()>0:direction=-unit(vt)
        jt=sliding*jn*direction;carried=-(jt+drag*vt)/spring;mode=1
    if static==0.:jt=zero();carried=zero()
    return jt,carried,mode

@ti.func
def hit(start,end,a,b,c):
    direction=end-start; u=b-a; v=c-a; h=direction.cross(v); det=u.dot(h)
    valid=False
    if ti.abs(det)>=1e-19:
        s=start-a; bu=s.dot(h)/det; q=s.cross(u); bv=direction.dot(q)/det;t=v.dot(q)/det
        valid=bu>=-1e-5 and bv>=-1e-5 and bu+bv<=1.00001 and -1e-5<=t<=1.00001
    return valid

@ti.data_oriented
class TaichiPeel:
    def __init__(self,src,d,intervals=1642,arch=ti.cuda,trace_inversions=False,cut_stencil=False,filter_contact_first=True,support_map=None,compensated_advection=False):
        ti.init(arch=arch,cpu_max_num_threads=2,enable_fallback=False,default_fp=ti.f32,fast_math=False,default_gpu_block_dim=256,device_memory_GB=1.0)
        self.sync=ti.sync
        with np.load(d/'initial.npz') as a:
            for k in ['pic','dt','keff','pitch','xmin','radius','volume','half_band','friction','static_tool','static_pair','gamma_k','gamma_c','normal_scale','exclusion']:
                setattr(self,k,float(a[k]))
            self.original_nodes=int(a['original_nodes']);self.raw_index=a['index'];self.raw_anchor=a['anchor']
            self.index=field(self.raw_index,dtype=ti.i32);self.anchor=field(self.raw_anchor,dtype=ti.i32)
            self.weight=field(a['weight']);self.grad=field(a['gradient'],3);self.prop=field(a['prop'],3)
            self.offset=field(a['offsets'],dtype=ti.i32);self.ids=field(a['index_cells'],dtype=ti.i32)
            self.blade=field(a['blade'],2);self.wrist=tuple(a['wrist']);self.gravity=tuple(a['gravity'])
        with np.load(src/'stroke.npz') as a:
            xyz=a['rest'].astype('f4');self.edges_np=a['edges'].astype('i4')
            self.mesh=Mesh(a['verts'],a['faces'],int(a['blade_face_count']) if 'blade_face_count' in a else None)
        self.count=N=len(xyz);self.nodes=len(self.raw_anchor);self.cells=self.offset.shape[0]-1
        self.trace_inversions=trace_inversions
        self.filter_contact_first = filter_contact_first
        self.has_support = support_map is not None
        self.compensated_advection = bool(compensated_advection)
        if self.compensated_advection:
            if not self.has_support:
                raise ValueError("Detached-particle advection requires the kitchen contact model")
            self.position_remainder = vec(N)
        if self.has_support:
            with np.load(support_map) as surface:
                self.support_y = field(surface["height_m"])
                self.support_xz = tuple(surface["origin_xz_m"])
                self.support_pitch = float(surface["pitch_m"])
                self.floor_y = float(surface["floor_y_m"])
            self.support_primary = ti.field(ti.i32, ())
            self.support_friction = 0.30
        self.cut_stencil = cut_stencil
        if cut_stencil:
            from mpm_cutting.cut_stencil import CutStencil
            self.stencil = CutStencil(self.raw_index, self.raw_anchor, self.original_nodes, self.edges_np)
            self.reference_index = field(self.raw_index, dtype=ti.i32)
            self.split_near = ti.field(ti.i32, N)
        if trace_inversions:
            self.inversion_tick=ti.field(ti.i32,N)
            self.inversion_J=ti.field(ti.f32,N)
            self.inversion_x=vec(N)
            self.inversion_tool_normal=vec(N)
            self.inversion_piece=ti.field(ti.i32,N)
        self.spatial=tuple(np.maximum(8,np.ceil(np.ptp(xyz,axis=0)/(2.1*self.radius)).astype(int)+2))
        self.bins=int(np.prod(self.spatial));self.spread=int(np.ceil(2*.002108/self.pitch))
        self.edges=field(self.edges_np,2,ti.i32)
        self.rest=field(xyz,3); self.x=field(xyz,3);self.v=vec(N)
        self.F=ti.Matrix.field(3,3,ti.f32,shape=N);self.stress=ti.Matrix.field(3,3,ti.f32,shape=N)
        self.side=ti.field(ti.i32,N);self.piece=ti.field(ti.i32,N)
        self.labels=np.zeros(N,'i4');self.edges_old=np.ones(len(self.edges_np),bool)
        self.broken=ti.field(ti.i32,len(self.edges_np));self.engaged=ti.field(ti.i32,self.blade.shape)
        self.blade_cut_endpoint = ti.field(ti.i32, N)
        self.neighbor_of_blade_cut = ti.field(ti.i32, N)
        self.opened_bonds = ti.field(ti.i32, len(self.edges_np))
        self.before=vec(N);self.after=vec(N);self.net=vec(N);self.work=ti.field(ti.f32,N)
        self.tool_u=vec(N);self.tool_n=vec(N);self.jpair=vec(N)
        self.pcount=ti.field(ti.i32,(2,N));self.partner=ti.field(ti.i32,(2,N,32))
        self.pair_n=vec((2,N,32)); self.pair_u=vec((2,N,32));self.max_count=ti.field(ti.i32,())
        self.head=ti.field(ti.i32,self.bins);self.members=ti.field(ti.i32,(self.bins,128));self.bin_peak=ti.field(ti.i32,())
        self.max_v=ti.field(ti.f32,());self.counter=ti.field(ti.i32,())
        # Use exactly the same trace length for memory accounting; copy only the current interval to CPU.
        self.substeps = round(0.002 / self.dt)
        if not np.isclose(self.substeps*self.dt, 0.002, rtol=0., atol=1e-9):
            raise ValueError("Expected an integer number of substeps per 2 ms command")
        self.topology_period = max(1, round(0.000256 / self.dt))
        if self.mesh.has_housing:
            self.housing_contacts = ti.field(ti.i32, shape=intervals)
            self.housing_normal_impulse = ti.field(ti.f32, shape=intervals)
        steps=intervals*self.substeps
        self.force=vec(steps);self.moment=vec(steps);self.minimum=ti.field(ti.f32,steps)
        self.energy=vec(steps,2);self.clamp=vec(steps);self.parts=vec(steps,4)
        self.stick=ti.Vector.field(4,ti.i32,shape=steps); self.fr_energy=vec(steps,4)
        self.tool_work=ti.field(ti.f32,steps);self.friction_loss=ti.field(ti.f32,steps)
        self.pair_sum=ti.field(ti.f32,steps)
        self.center_gap=ti.field(ti.f32,steps);self.segment_gap=ti.field(ti.f32,steps)
        self.crossings=ti.field(ti.i32,steps);self.inside=ti.field(ti.i32,steps)
        self.bankmass=ti.field(ti.f32,self.nodes*3); self.mom=vec(self.nodes*3)
        self.imp=vec(self.nodes*3);self.gv=vec(self.nodes*3);self.gd=vec(self.nodes*3)
        self.pose=vec(self.substeps+1);self.q=vec(self.substeps+1,4);self.omega=vec(self.substeps);self.forward=ti.field(ti.f32,self.substeps)
        self.probe=ti.Vector.field(7,ti.f32,shape=self.substeps)
        self.tick=0
        if cut_stencil:
            self.stencil.update(self.edges_old)
            self.index.from_numpy(self.stencil.slots)
            self.anchor.from_numpy(self.stencil.anchor)
            self.split_near.from_numpy(self.stencil.near)
        self.initialize()
        # Compile before the timing boundary; compiling the kernel does not execute it.
        self.step._primal.ensure_compiled(self)
        ti.sync()

    @ti.kernel
    def initialize(self):
        for i in self.F:self.F[i]=ti.Matrix.identity(ti.f32,3)
        self.minimum.fill(10.);self.center_gap.fill(.02);self.segment_gap.fill(.02)

    @ti.func
    def hash(self,cell):
        extent=ti.Vector(self.spatial)
        a=cell%extent
        return (a[0]*extent[1]+a[1])*extent[2]+a[2]

    @ti.func
    def has_separate_grid(self, i, k):
        separate = False
        if ti.static(self.cut_stencil):
            if self.split_near[i] or self.split_near[k]:
                a, b = 0, 0
                while a < 27 and b < 27:
                    n, m = self.reference_index[i, a], self.reference_index[k, b]
                    if n == m and self.index[i, a] != self.index[k, b]:
                        separate = True
                        break
                    if n <= m: a += 1
                    if m <= n: b += 1
        else:
            separate = self.side[i] * self.side[k] == 2
        return separate

    @ti.func
    def pairs(self,i,k,old,new,count,step):
        d=self.x[i]-self.x[k]
        overlap=2.*self.radius-d.norm()
        n=unit(d);rel=self.v[i]-self.v[k]
        overlap-=self.dt*ti.min(0.,rel.dot(n))
        accepted=False
        if ti.static(self.filter_contact_first):
            # Taichi can eagerly evaluate boolean operands. Only overlapping pairs
            # need the expensive comparison of their crack-side grid indices.
            if overlap>0.:
                accepted=self.piece[i]!=self.piece[k] or (self.rest[i]-self.rest[k]).norm()>self.exclusion
                if not accepted:
                    accepted=self.has_separate_grid(i,k)
        else:
            accepted=overlap>0. and (self.has_separate_grid(i,k) or self.piece[i]!=self.piece[k] or (self.rest[i]-self.rest[k]).norm()>self.exclusion)
        if accepted:
            slot=count;count+=1
            if slot<32:
                u=zero();prev=zero()
                if n.norm_sqr()==0.: n=unit(self.rest[i]-self.rest[k])
                for j in range(self.pcount[old,i]):
                    if self.partner[old,i,j]==k:
                        u=self.pair_u[old,i,j];prev=self.pair_n[old,i,j];break
                m1=self.prop[i][0];m2=self.prop[k][0];mass=m1*m2/(m1+m2)
                jn=self.normal_scale*mass*overlap/self.dt
                jt,u,mode=tangent(u,prev,n,rel,jn,mass,self.dt,self.static_pair,.20,self.gamma_k,self.gamma_c)
                self.partner[new,i,slot]=k;self.pair_u[new,i,slot]=u;self.pair_n[new,i,slot]=n
                ti.atomic_add(self.jpair[i],jn*n+jt);ti.atomic_add(self.jpair[k],-jn*n-jt)
                ti.atomic_add(self.pair_sum[step],jn);ti.atomic_add(self.stick[step][2+mode],1)
                ti.atomic_add(self.fr_energy[step][1],-jt.dot(rel))
                ti.atomic_add(self.fr_energy[step][3],.5*self.gamma_k*mass*u.norm_sqr()/(self.dt*self.dt))
        return count

    @ti.func
    def material_contact(self,i):
        step=self.counter[None];old=step%2;new=1-old
        h=2.1*self.radius
        reach=2*self.radius+self.dt*(self.v[i].norm()+self.max_v[None])
        lo=ti.cast(ti.floor((self.x[i]-reach)/h),ti.i32)
        hi=ti.min(ti.cast(ti.floor((self.x[i]+reach)/h),ti.i32),lo+ti.Vector(self.spatial)-1)
        count=0
        for a,b,c in ti.ndrange((lo[0],hi[0]+1),(lo[1],hi[1]+1),(lo[2],hi[2]+1)):
            bucket=self.hash(ti.Vector([a,b,c]))
            for slot in range(ti.min(self.head[bucket],128)):
                k=self.members[bucket,slot]
                if k>i: count=self.pairs(i,k,old,new,count,step)
        self.pcount[new,i]=ti.min(count,32);ti.atomic_max(self.max_count[None],count)

    @ti.func
    def edge_at(self,x):
        col=(x-self.xmin)/self.pitch;i=ti.math.clamp(int(ti.floor(col)),0,self.blade.shape[0]-2)
        t=ti.math.clamp(col-i,0.,1.)
        return self.blade[i]*(1.-t)+self.blade[i+1]*t

    @ti.func
    def support_height(self, x):
        i = ti.cast(ti.floor((x[0] - self.support_xz[0])/self.support_pitch + 0.5), ti.i32)
        j = ti.cast(ti.floor((x[2] - self.support_xz[1])/self.support_pitch + 0.5), ti.i32)
        y = self.floor_y
        if 0 <= i < self.support_y.shape[0] and 0 <= j < self.support_y.shape[1]:
            y = self.support_y[i, j]
        return y + self.radius

    @ti.func
    def support_impulse(self, x, velocity, mass):
        gap = x[1] - self.support_height(x)
        impulse = zero()
        if gap + self.dt * velocity[1] <= 0.0:
            normal = mass * ti.max(0.0, -velocity[1] + ti.min(0.25, ti.max(-gap, 0.0) / self.dt))
            tangent_velocity = V([velocity[0], 0.0, velocity[2]])
            impulse = -unit(tangent_velocity) * ti.min(mass * tangent_velocity.norm(), self.support_friction * normal)
            impulse[1] = normal
        return impulse

    @ti.func
    def prepare(self,i):
        step=self.counter[None];k=step%self.substeps
        q=self.q[k];center=self.pose[k];x=self.x[i];v=self.v[i]
        local=rotate(q,x-center,-1.);axis=rotate(q,V([0.,0.,1.]),1.)
        vel=(self.pose[k+1]-center)/self.dt; om=self.omega[k]
        face,surf,sign=self.mesh.query(local,3.*self.radius+self.dt*(v-vel-om.cross(x-center)).norm())
        jtool=zero();active=0;mass=self.prop[i][0]
        if face>=0:
            distance=(local-surf).norm();n=unit(local-surf)*sign
            if distance<1e-9:n=unit((self.mesh.b[face]-self.mesh.a[face]).cross(self.mesh.c[face]-self.mesh.a[face]))
            n=rotate(q,n,1.);arm=rotate(q,surf,1.);kv=vel+om.cross(arm);rel=v-kv
            predicted=distance*sign-self.radius+self.dt*ti.min(0.,rel.dot(n))
            jn=self.normal_scale*mass*ti.max(-predicted,0.)/self.dt
            if jn>0.:
                active=1
                jt,u,mode=tangent(self.tool_u[i],self.tool_n[i],n,rel,jn,mass,self.dt,self.static_tool,self.friction,self.gamma_k,self.gamma_c)
                self.tool_u[i]=u;self.tool_n[i]=n
                ti.atomic_add(self.stick[step][mode],1)
                ti.atomic_add(self.fr_energy[step][0],-jt.dot(rel))
                ti.atomic_add(self.fr_energy[step][2],.5*self.gamma_k*mass*u.norm_sqr()/(self.dt*self.dt))
                jtool=jn*n+jt;e=self.edge_at(local[0]);front=e[1]-local[2]
                at_edge=0.<=front<2.*self.radius and ti.abs(local[1]-e[0])<self.half_band
                if ti.static(self.mesh.has_housing):
                    at_edge = at_edge and self.mesh.is_blade[face] != 0 and self.xmin <= local[0] <= self.xmin+self.pitch*(self.blade.shape[0]-1)
                    if self.mesh.is_blade[face] == 0:
                        ti.atomic_add(self.housing_contacts[step//self.substeps],1)
                        ti.atomic_add(self.housing_normal_impulse[step//self.substeps],jn)
                raw=jtool.dot(axis);speed=rel.dot(axis)
                if self.forward[k]<0. and speed>0. and at_edge:
                    j=ti.max(0.,-raw)
                    allowed=ti.min(j,ti.max(0.,self.keff*self.volume**(2./3.)-self.work[i])/speed)
                    jtool+=(j-allowed)*axis;self.work[i]+=allowed*speed
                normal=-jn*n.dot(axis);ef=normal if at_edge else 0.
                ti.atomic_add(self.parts[step],ti.Vector([ef,normal-ef,-jt.dot(axis),raw-jtool.dot(axis)]))
                ti.atomic_add(self.force[step],-jtool)
                ti.atomic_add(self.moment[step],(arm-rotate(q,ti.Vector(self.wrist),1.)).cross(-jtool))
                ti.atomic_add(self.tool_work[step],jtool.dot(kv));ti.atomic_add(self.friction_loss[step],-jt.dot(rel))
        if active==0:self.tool_u[i]=zero();self.tool_n[i]=zero()
        self.net[i]=jtool+self.jpair[i]+mass*self.dt*ti.Vector(self.gravity)
        if ti.static(self.has_support):
            if self.piece[i] != self.support_primary[None]:
                self.net[i] += self.support_impulse(x, v, mass)
        F=self.F[i];t=F.transpose()
        cof=ti.Matrix.cols([t[1,:].cross(t[2,:]),t[2,:].cross(t[0,:]),t[0,:].cross(t[1,:])])
        self.stress[i]=2.*self.prop[i][1]*(F-elastic_rotation(F))+self.prop[i][2]*(F.determinant()-1.)*cof

    @ti.func
    def scatter(self,tid,momentum_only:ti.template()):
        cell,b=tid//32,tid%32
        if b<27:
            prev=-1;mass=0.;mom=zero();imp=zero()
            for h in range(self.offset[cell],self.offset[cell+1]):
                i=self.ids[h];node=3*self.index[i,b]+self.side[i]
                if node!=prev and prev>=0:
                    ti.atomic_add(self.mom[prev],mom);mom=zero()
                    if ti.static(not momentum_only):
                        ti.atomic_add(self.bankmass[prev],mass);ti.atomic_add(self.imp[prev],imp)
                        mass=0.;imp=zero()
                prev=node
                w=self.weight[i,b];wm=w*self.prop[i][0];mom+=wm*self.v[i]
                if ti.static(not momentum_only):
                    mass+=wm;imp+=w*self.net[i]-self.dt*self.volume*(self.stress[i]@self.grad[i,b])
            if prev>=0:
                ti.atomic_add(self.mom[prev],mom)
                if ti.static(not momentum_only):
                    ti.atomic_add(self.bankmass[prev],mass);ti.atomic_add(self.imp[prev],imp)

    @ti.func
    def compatible(self,arr:ti.template(),start,c,total):
        m=self.bankmass[start+c];value=arr[start+c]
        for b in ti.static(range(3)):
            if b!=c and (b==0 or c==0):
                value+=(m*arr[start+b]-self.bankmass[start+b]*arr[start+c])/total
        return value

    @ti.func
    def update_grid(self,node):
        start=3*node;total=self.bankmass[start]+self.bankmass[start+1]+self.bankmass[start+2]
        for c in ti.static(range(3)):
            i=start+c;m=self.bankmass[i]
            if m>0.:
                mom=self.compatible(self.mom,start,c,total);imp=self.compatible(self.imp,start,c,total)
                v=(mom+imp)/m;dv=imp/m
                if self.anchor[node]!=0:
                    ti.atomic_add(self.clamp[self.counter[None]],-m*v)
                    dv-=v;v=zero()
                self.gv[i]=v;self.gd[i]=dv

    @ti.func
    def blended_velocity(self, particle, velocity):
        pic = zero()
        delta = zero()
        for b in ti.static(range(27)):
            node = 3 * self.index[particle, b] + self.side[particle]
            weight = self.weight[particle, b]
            pic += weight * self.gv[node]
            delta += weight * self.gd[node]
        return (1. - self.pic) * (velocity + delta) + self.pic * pic

    @ti.func
    def gather(self,i):
        step=self.counter[None];k=step%self.substeps
        vpic=zero();grad=ti.Matrix.zero(ti.f32,3,3)
        for b in range(27):
            node=3*self.index[i,b]+self.side[i]
            vpic+=self.weight[i,b]*self.gv[node]
            grad+=self.imp[node].outer_product(self.grad[i,b])
        self.F[i]+=self.dt*grad
        old=self.x[i];x=old+self.dt*vpic
        if ti.static(self.compensated_advection):
            if self.piece[i] != self.support_primary[None]:
                # Large translations can round different material points' tiny
                # increments to different float32 ULPs over millions of steps.
                exact = ti.cast(old, ti.f64) + ti.cast(self.position_remainder[i], ti.f64) + ti.cast(self.dt * vpic, ti.f64)
                x = ti.cast(exact, ti.f32)
                self.position_remainder[i] = ti.cast(exact - ti.cast(x, ti.f64), ti.f32)
        if ti.static(self.has_support):
            if self.piece[i] != self.support_primary[None]:
                height = self.support_height(x)
                if x[1] < height:
                    old_height = self.support_height(old)
                    if height > old_height + self.radius and old[1] < height - self.radius:
                        # A particle arriving below the top hits the vertical step.
                        x[0], x[2] = old[0], old[2]
                        self.v[i][0], self.v[i][2] = 0.0, 0.0
                        if ti.static(self.compensated_advection):
                            self.position_remainder[i][0], self.position_remainder[i][2] = 0.0, 0.0
                        height = old_height
                    if x[1] < height:
                        x[1] = height
                        self.v[i][1] = ti.max(self.v[i][1], 0.0)
                        if ti.static(self.compensated_advection):
                            self.position_remainder[i][1] = 0.0
        self.x[i]=x
        a=rotate(self.q[k],old-self.pose[k],-1.);b=rotate(self.q[k+1],x-self.pose[k+1],-1.)
        self.before[i]=a;self.after[i]=b
        dist=.02;face,near,sgn=self.mesh.query(b,.02)
        if face>=0:
            dist=sgn*(near-b).norm()
            if sgn<0:ti.atomic_add(self.inside[step],1)
        motion=b-a;length=motion.norm()
        # An intersection can occur only within this step's chord length of the surface.
        if length>1e-10 and ti.abs(dist)<=length+1e-7:
            ray_s,ray_t=self.mesh.ray(a,motion/length,length)
            if ray_s>0 and ray_t>1e-9:ti.atomic_add(self.crossings[step],1)
        ti.atomic_min(self.center_gap[step],dist);ti.atomic_min(self.segment_gap[step],dist-length)
        if ti.static(not self.cut_stencil):
            if self.forward[k]<0 and self.side[i]==0:
                e=self.edge_at(b[0]);lat=b[1]-e[0];sweep=ti.max(b[2]-a[2],0.)
                col=ti.math.clamp(int((b[0]-self.xmin)/self.pitch),0,self.blade.shape[0]-1)
                age=step+1-self.engaged[col]
                if self.engaged[col]>0 and age*sweep<=2*self.radius and self.xmin<=b[0]<self.xmin+self.pitch*(self.blade.shape[0]-1):
                    if ti.abs(lat)<self.half_band and e[1]<=b[2]<e[1]+3*self.radius+sweep:
                        self.side[i]=2 if lat>=0. else 1
        F=self.F[i];j=F.determinant();ti.atomic_min(self.minimum[step],j)
        if ti.static(self.trace_inversions):
            if j<=0. and self.inversion_tick[i]==0:
                self.inversion_tick[i]=step+1
                self.inversion_J[i]=j
                self.inversion_x[i]=x
                self.inversion_tool_normal[i]=self.tool_n[i]
                self.inversion_piece[i]=self.piece[i]
        strain=F-elastic_rotation(F)
        energy=self.volume*(self.prop[i][1]*(strain*strain).sum()+.5*self.prop[i][2]*(j-1.)**2)
        ti.atomic_add(self.energy[step],ti.Vector([.5*self.prop[i][0]*self.v[i].norm_sqr(),energy]))

    @ti.func
    def cut_edge(self,i):
        step=self.counter[None]
        if self.broken[i]==0 and self.forward[step%self.substeps]<0:
            xy=self.edges[i]
            a=self.before[xy[0]];b=self.before[xy[1]];c=self.after[xy[0]];d=self.after[xy[1]]
            if ti.min(a[1],b[1],c[1],d[1])<=0. and ti.max(a[1],b[1],c[1],d[1])>=0.:
                low=ti.min(a[0],b[0],c[0],d[0]);high=ti.max(a[0],b[0],c[0],d[0])
                lo=ti.max(0,int(ti.floor((low-self.xmin)/self.pitch))-1)
                hi=ti.min(self.blade.shape[0]-2,int(ti.floor((high-self.xmin)/self.pitch))+1)
                for k in range(lo,hi+1):
                    x=self.xmin+k*self.pitch
                    p=V([x,self.blade[k][0],self.blade[k][1]])
                    q=V([x+self.pitch,self.blade[k+1][0],self.blade[k+1][1]])
                    if hit(p,q,a,b,c) or hit(p,q,c,b,d):
                        for col in range(ti.max(0,k-self.spread),ti.min(self.blade.shape[0],k+self.spread+1)):
                            ti.atomic_max(self.engaged[col],step+1)
                        ti.atomic_max(self.blade_cut_endpoint[xy[0]], 1)
                        ti.atomic_max(self.blade_cut_endpoint[xy[1]], 1)
                        self.broken[i]=step+1;break

    @ti.kernel
    def step(self):
        for i in range(self.nodes*3):
            self.bankmass[i]=0.;self.mom[i]=zero();self.imp[i]=zero()
        for b in range(self.bins):self.head[b]=0
        self.max_v[None]=0.
        for i in range(self.count):
            cell=ti.cast(ti.floor(self.x[i]/(2.1*self.radius)),ti.i32)
            bucket=self.hash(cell);slot=ti.atomic_add(self.head[bucket],1)
            ti.atomic_max(self.bin_peak[None],slot+1)
            if slot<128:self.members[bucket,slot]=i
            self.jpair[i]=zero();ti.atomic_max(self.max_v[None],self.v[i].norm())
        for i in range(self.count):self.material_contact(i)
        for i in range(self.count):self.prepare(i)
        for t in range(self.cells*32):self.scatter(t,False)
        for n in range(self.nodes):self.update_grid(n)
        for n in range(self.nodes*3):self.mom[n]=zero()
        for i in range(self.count):
            self.v[i] = self.blended_velocity(i, self.v[i])
        for t in range(self.cells*32):self.scatter(t,True)
        for i in range(self.nodes*3):
            start=i//3*3; remap=zero()
            if self.bankmass[i]>0 and self.anchor[i//3]==0:
                total=self.bankmass[start]+self.bankmass[start+1]+self.bankmass[start+2]
                remap=self.compatible(self.mom,start,i%3,total)/self.bankmass[i]
            self.imp[i]=remap
        for i in range(self.count):self.gather(i)
        for i in range(self.edges.shape[0]):self.cut_edge(i)
        self.counter[None]+=1

    @ti.kernel
    def collect(self,start:ti.i32):
        for k in range(self.substeps):
            i=start+k
            f=self.force[i];m=self.moment[i]
            self.probe[k]=ti.Vector([f[0],f[1],f[2],m[0],m[1],m[2],self.minimum[i]])

    @ti.kernel
    def resolve_cut_openings(self, tick: ti.i32):
        # Only direct blade intersections are witnesses. An indirectly opened
        # bond cannot seed a chain of breaks away from the incision.
        for i in range(self.edges.shape[0]):
            a, b = self.edges[i][0], self.edges[i][1]
            if self.blade_cut_endpoint[a]:
                ti.atomic_max(self.neighbor_of_blade_cut[b], 1)
            if self.blade_cut_endpoint[b]:
                ti.atomic_max(self.neighbor_of_blade_cut[a], 1)
        for i in range(self.edges.shape[0]):
            a, b = self.edges[i][0], self.edges[i][1]
            direct = self.blade_cut_endpoint[a] or self.blade_cut_endpoint[b]
            opposite = self.side[a] * self.side[b] == 2
            nearby = self.neighbor_of_blade_cut[a] or self.neighbor_of_blade_cut[b]
            if self.broken[i] == 0 and (direct or (opposite and nearby)):
                dX = self.rest[b] - self.rest[a]
                spacing = dX.norm()
                expected = ti.max(spacing, (self.F[a] @ dX).norm(), (self.F[b] @ dX).norm())
                if (self.x[b] - self.x[a]).norm() > expected + spacing:
                    self.broken[i] = tick
                    self.opened_bonds[i] = 1

    def topology(self):
        if not self.cut_stencil:
            self.resolve_cut_openings(self.tick)
        intact=self.broken.to_numpy()==0
        if np.array_equal(self.edges_old,intact):return
        changed = np.flatnonzero(self.edges_old != intact)
        if self.cut_stencil:
            self.stencil.update(intact, changed)
            self.index.from_numpy(self.stencil.slots)
            self.anchor.from_numpy(self.stencil.anchor)
            self.split_near.from_numpy(self.stencil.near)
        self.edges_old=intact
        edges=self.edges_np[intact]
        graph=coo_matrix((np.ones(len(edges),bool),(edges[:,0],edges[:,1])),shape=(self.count,self.count))
        labels=connected_components(graph,directed=False)[1].astype('i4')
        if self.has_support:
            self.support_primary[None] = int(np.bincount(labels).argmax())
        if np.array_equal(labels,self.labels):return
        if self.cut_stencil:
            self.piece.from_numpy(labels)
            self.labels = labels
            return
        minor=labels!=np.bincount(labels).argmax();grid=self.raw_index.copy()
        values,inverse=np.unique(labels[minor,None].astype('i8')*self.original_nodes+grid[minor],return_inverse=True)
        private = np.arange(self.original_nodes, min(self.original_nodes+len(values), self.nodes))
        if len(private) < len(values):
            # Detached components each need their own (component, reference node) slot.
            # Background slots untouched by the main component can serve the overflow.
            unused = np.ones(self.original_nodes, dtype=bool)
            unused[grid[~minor]] = False
            extra = np.flatnonzero(unused)[:len(values)-len(private)]
            private = np.concatenate((private, extra))
            if len(private) < len(values):
                raise ValueError(f"Need {len(values)} private nodes; only {len(private)} slots available")
        grid[minor] = private[inverse.reshape(grid[minor].shape)]
        anchor = self.raw_anchor.copy()
        anchor[private] = self.raw_anchor[values % self.original_nodes]
        self.index.from_numpy(grid);self.anchor.from_numpy(anchor);self.piece.from_numpy(labels)
        self.labels=labels

    def advance(self,p0,r0,p1,r1,can_cut):
        start=self.tick;n=self.substeps;u=np.linspace(0.,1.,n+1)
        pos=p0+u[:,None]*(p1-p0);rv=(r1*r0.inv()).as_rotvec()
        rot=Rotation.from_rotvec(u[:,None]*rv)*r0
        vel=(p1-p0)/(n*self.dt)
        forward=np.minimum(0.,rot[:-1].inv().apply(vel)[:,2]) if can_cut else np.zeros(n)
        self.pose.from_numpy(pos.astype('f4'));self.q.from_numpy(rot.as_quat().astype('f4'))
        self.omega.from_numpy(np.tile(rv/(n*self.dt),(n,1)).astype('f4'))
        self.forward.from_numpy(forward.astype('f4'))
        for _ in range(n):
            self.step(); self.tick+=1
            if self.tick%self.topology_period==0:self.topology()
        self.collect(start)
        data=self.probe.to_numpy().astype(float)
        j=data[:,6].min()
        if not np.all(np.isfinite(data)) or j<=0 or self.max_count[None]>32 or self.bin_peak[None]>128:
            raise FloatingPointError(f"invalid interval {self.tick}, min J {j}, pairs {self.max_count[None]}, bucket {self.bin_peak[None]}")
        ref=pos[:-1]+rot[:-1].apply(np.asarray(self.wrist))
        w=np.r_[data[:,:3].sum(0),(data[:,3:6]+np.cross(ref-p1,data[:,:3])).sum(0)]/(n*self.dt)
        return w,j

    def positions(self):return self.x.to_numpy()
    def cuts(self):return self.broken.to_numpy()
