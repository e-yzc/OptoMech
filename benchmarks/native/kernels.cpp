// Unchecked internal benchmark ABI. The harness owns and sizes all contiguous buffers.
#include <cmath>
#include <cstdint>
#include <cstddef>
using I = int64_t;
using F = const double*;
using A = const I*;
using N = size_t;

extern "C" int om_nearest(F pos,N,F dirs,N,F sf,N,F boxes,N,A tree,N nt,A order,N,
                          double inf,double* dist,N len,I* ids,N) {
    I hint = -1;
    for (N i=0; i<len; ++i) {
        if (i%32==0) hint = -1;
        double best = inf;
        I id = -1;
        const N j = 3*i;
        for (I node=-1; node<I(nt/3);) {
            I start=0, size=1;
            if (node < 0) {
                if (hint < 0) { node=0; continue; }
            } else {
                double lo=0, hi=best+1e-9;
                for (int axis=0; axis<3; ++axis) {
                    const double l=boxes[6*node+axis]-pos[j+axis];
                    const double h=boxes[6*node+axis+3]-pos[j+axis];
                    const double d=dirs[j+axis];
                    if (d==0) {
                        if (l>0 || h<0) hi=-1;
                    } else {
                        const double inv=1/d;
                        const double near=(d>0 ? l : h)*inv, far=(d>0 ? h : l)*inv;
                        if (near>lo) lo=near;
                        if (far<hi) hi=far;
                    }
                }
                if (lo>hi) { node=tree[3*node+2]; continue; }
                start=tree[3*node];
                size=tree[3*node+1];
            }
            for (I m=start; m<start+size; ++m) {
                const I obj = node<0 ? hint : order[m];
                if (node>=0 && obj==hint) continue;
                const F s=sf+64*obj;
                if (dirs[j+2]==0) continue;
                const double t=(s[2]-pos[j+2])/dirs[j+2];
                if (t>1e-9 && (t<best || (t==best && obj<id))) {
                    const double x=pos[j]-s[0]+t*dirs[j], y=pos[j+1]-s[1]+t*dirs[j+1];
                    if (x*x+y*y<=s[14]*s[14]) { best=t; id=obj; }
                }
            }
            ++node;
        }
        dist[i]=best; ids[i]=hint=id;
    }
    return 1;
}

extern "C" int om_turn(F v,N,F a,N,F b,N,A count,N len,A status,N,A hit,N,
                       const uint8_t* tir,N,A si,N ns,I* total,N,double* dst,N) {
    for (N i=0; i<len; ++i) {
        const I k=hit[i];
        const N j=3*i;
        const bool reflected=tir[i] || (k>=0 && N(k)<ns/15 && (status[i]==0 || status[i]==12)
                                       && (si[15*k]==1 || si[15*k]==10));
        total[i]=count[i]+reflected;
        double x=v[j], y=v[j+1], z=v[j+2], u=b[j], w=b[j+1], r=b[j+2];
        if (reflected) { u-=a[j]; w-=a[j+1]; r-=a[j+2]; }
        double scale=x*u+y*w+z*r;
        if (reflected) {
            double mm=u*u+w*w+r*r;
            scale=mm>0 ? 2*scale/mm : 0;
        }
        x-=scale*u; y-=scale*w; z-=scale*r;
        const double norm=std::sqrt(x*x+y*y+z*z);
        dst[j]=norm>0 ? x/norm : v[j];
        dst[j+1]=norm>0 ? y/norm : v[j+1];
        dst[j+2]=norm>0 ? z/norm : v[j+2];
    }
    return 1;
}

extern "C" int om_field(F pts,N len,F q,N,F p,N,F opl,N n,F mat,N,F c,N,
                        double k,double* e,N,double* de,N) {
    for (N j=0; j<len/2; ++j) {
        double er=0,ei=0,xr=0,xi=0,yr=0,yi=0;
        for (N i=0; i<n; ++i) {
            const N a=2*i,m=8*i;
            const double x=pts[2*j]-q[a], y=pts[2*j+1]-q[a+1];
            const double gx=mat[m]*x+mat[m+2]*y, hx=mat[m+1]*x+mat[m+3]*y;
            const double gy=mat[m+2]*x+mat[m+6]*y, hy=mat[m+3]*x+mat[m+7]*y;
            const double phase=k*((opl[i]+p[a]*x+p[a+1]*y)+0.5*(gx*x+gy*y));
            const double amp=std::exp(-k*(0.5*(hx*x+hy*y)));
            const double re=amp*std::cos(phase), im=amp*std::sin(phase);
            const double tr=c[a]*re-c[a+1]*im, ti=c[a]*im+c[a+1]*re;
            er+=tr; ei+=ti;
            xr+=tr*(gx+p[a])-ti*hx; xi+=tr*hx+ti*(gx+p[a]);
            yr+=tr*(gy+p[a+1])-ti*hy; yi+=tr*hy+ti*(gy+p[a+1]);
        }
        e[2*j]=er; e[2*j+1]=ei;
        de[4*j]=-k*xi; de[4*j+1]=k*xr;
        de[4*j+2]=-k*yi; de[4*j+3]=k*yr;
    }
    return 1;
}
