"""Find rational witnesses for the width-one bounds. No floating-point
calculation in this file is trusted. See verify.py for the proof checker."""
from math import log, exp, sqrt, log1p, inf, log2
from scipy.optimize import minimize_scalar, brentq
from pathlib import Path
import json
import sys
import time
from verify import N, NEWTON, SUB, CASES, STEPS, check_leaf


def optimal_z(a,t,poly):
    terms=[(j, c/t**d) for j,d,c in poly]
    def eq(z):
        return sum((j-16*a)*c*z**j for j,c in terms)-16*a
    z=brentq(eq,1e-15,1e8,xtol=1e-16)
    return z, log1p(sum(c*z**j for j,c in terms))/16

def delta(a,b,r):
    # Solve (1-b)u/(1+u)+bu/(r+u)=a stably.
    l=r*(1-b)+b-a*(1+r)
    s=sqrt(l*l+4*(1-a)*a*r)
    return 2*a*r/(l+s) if l>=0 else (s-l)/(2*(1-a))

def scan(a,b,t,q,mode):
    G=15//int(log2(q)) if q>1 else 0
    upper=1-1e-7
    eps=1e-8
    if mode=='run':
        upper=min(.5,1-t)
        if t<.25: upper=min(upper, 2*t/(1+sqrt(1-4*t)))
        eps=1e-6
    if upper<1e-10: return inf,None
    def f(w,ret=False):
        if mode=='run':
            c=t/(1-w)
            r=min(w/(1+sqrt(1-w*w)),max(0,1-sqrt(2*t/(1-c*w))))
            phi=(1-c*w)*r+c*(2-w)-2*t/(1-r)
            R=(w*phi+2**-255+w**17/(1-w))/(1-eps)
        else:
            slack=eps if mode=='gap' else 0
            d=max(w*t/(1-slack-w),w/(q*(1-slack)-(q-1)*w))
            ps=max(d+t,d+(1-d)/(2*q))
            pl=max(d+t,d+(1-d)/q)
            R=w*d if mode=='direct' else w*w*ps/(1-slack)
            if mode=='gap':
                for _ in range(8):
                    u=delta(a,b,R)
                    R1=w*w*(ps+(pl-ps)*(R/(R+u))**G)/(1-slack)
                    if R1-R<1e-14*R: break
                    R=R1
        if R<=0: return inf
        u=delta(a,b,R)
        x=w*u/R
        y=(1+u)*R/(R+u)
        if ret:
            return [mode,w,u]
        return log1p(u)-a*log(x)-b*log(y)
    ans=minimize_scalar(f,bounds=(1e-11,upper),method='bounded',options={'xatol':1e-10})
    return ans.fun,f(ans.x,True)

def points(rect):
    l,r,b,t=rect
    p=[(i,j) for i in [l,r] for j in [b,t] if i<=2*j]
    p.extend((i,i/2) for i in [l,r] if b<=i/2<=t)
    p.extend((2*j,j) for j in [b,t] if l<=2*j<=r)
    return sorted(set(p))

def witness(q,e,rect,mode):
    corners=points(rect)
    a=sum(p[0] for p in corners)/len(corners)/N
    b=sum(p[1] for p in corners)/len(corners)/N
    a=min(a,1-1e-8)
    poly=NEWTON if q else SUB
    def obj(logt,ret=False):
        t=exp(logt)
        z,Q=optimal_z(a,t,poly)
        l1,w1=scan(a,b,t,max(q,1),mode)
        l2,w2=scan(b,e/N,t,max(q,1),mode)
        if ret: return [t,z,w1,w2]
        return Q-a*log(z)+l1+l2
    bounds=(-16, -1e-8)
    if mode=='run': bounds=(-5,-.001)
    ans=minimize_scalar(obj,bounds=bounds,method='bounded', options={'xatol':1e-7})
    return obj(ans.x,True)

def cover(q,e,methods=None,filename=None):
    tree=[]
    seen={}
    start=time.monotonic()
    def split(rect):
        if not points(rect): return
        l,r,b,t=rect
        best=inf
        for mode in methods or (['pair','run'] if q<=1 else ['direct'] if q>=32 else ['direct','gap']):
            w=witness(q,e,rect,mode)
            v=check_leaf(q,e,rect,w)
            if v<best: best,choice=v,w
            if v<=-88: break
        if best<=-88:
            tree.append([rect,choice])
            m=choice[2][0]
            seen[m]=seen.get(m,0)+1
            return
        if l==r and b==t:
            raise ValueError((q,rect,best,choice))
        # Split the axis with greater variation of the entropy tangent.
        if (r-l)**2*(t+b) >= (t-b)**2*(l+r):
            m=(l+r)//2
            split((l,m,b,t))
            split((m+1,r,b,t))
        else:
            m=(b+t)//2
            split((l,r,b,m))
            split((l,r,m+1,t))
    split((32,min(N,4*e),16,min(N,2*e)))
    print(q,e,len(tree),seen,round(time.monotonic()-start,2),'seconds',flush=True)
    Path(__file__).with_name('candidate-'+(filename or f'q{q}.json')).write_text(json.dumps(tree,separators=(',',':'))+'\n')

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg in ('direct','pair'):
            cover(1, STEPS[arg][0], [arg], arg+'.json')
        else:
            q=int(arg)
            cover(q,CASES[q][0])
