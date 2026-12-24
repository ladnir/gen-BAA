"""Independent width-one distance checker. Requires Python 3.10+ only.
All scan inequalities use fractions. Log bounds use correctly rounded
Decimal.ln with guard digits and directed rational endpoints."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from math import comb, isqrt
from pathlib import Path
import json
import sys

N = 2**21
SHORT_LIMIT = 2**45
NEWTON = [(j,j-8,comb(16,j)) for j in range(9,17)]
SUB = [(5,1,7),(6,1,77),(7,1,28),(8,1,154),(8,2,84),
       (9,1,772),(9,2,511),(10,2,3045),(10,3,154),
       (11,3,3514),(11,4,7),(12,4,1785)] + NEWTON[4:]
# index zero denotes subset sums. All other keys are Newton alphabet sizes.
CASES = {0:(263402,2694),1:(245366,4964),2:(299892,5786),4:(390594,6375),
         8:(471859,6937),16:(554172,7439),32:(610795,7934),
         64:(637219,8431),128:(640050,8925),256:(640134,9351)}
STEPS = {'direct':(138412,5614), 'pair':(209715,5184)}

def require(b,msg):
    if not b: raise ValueError(msg)

SCALE=10**14
@lru_cache(maxsize=50000)
def log_int(n):
    # For the checked inputs 0 <= ln(n) < 10^10. The 40-digit
    # Decimal result differs by <10^-29, well below 1/SCALE.
    require(n>0 and n.bit_length()<10**9,'log domain')
    with localcontext() as ctx:
        ctx.prec=40
        return int(Decimal(n).ln()*SCALE)

def up(x):
    return log_int(x.numerator)-log_int(x.denominator)+3

def down(x):
    return -up(1/F(x))

def choose_cost(a,b,s):
    sigma=isqrt(min(b,N-a))+1
    val=up(F(16*sigma+4,3))
    for j in [s,N-s]:
        if j: val+=j*up(F(j,N))
    return val

def run_cost(w,t):
    require(w<=F(1,2) and w<=t/(1-w)<=1,'run domain')
    eps=F(1,10**6)
    c=t/(1-w)
    # Overestimate r_w, then exactly check the maximum of the quadratic.
    lower=F(isqrt(int((1-w*w)*10**40)),10**20)
    rho=w/(1+lower)
    require(0<rho<1 and w*(1+rho*rho)<=2*rho,'cycle')
    a=1-c*w
    r=min(rho,max(0,1-F(isqrt(int(2*t/a*10**40)),10**20)))
    H=a*r+c*(2-w)-2*t/(1-r)+F(1,10**18)
    vertex=(1-2*c+H)/(2*a)
    for u in [0,rho,min(rho,max(0,vertex))]:
        require(c*w-H+(1-2*c+H)*u-a*u*u<=0,'envelope')
    return (w*H+F(1,2**255)+w**17/(1-w))/(1-eps)

def scan(q,t,data,last):
    mode,w,u=data
    w,u=F(str(w)),F(str(u))
    require(0<w<1 and u>0,'markers')
    lam=1+u
    if mode=='run':
        require(q==1,'plain only')
        R=run_cost(w,t)
    else:
        require(mode in ['direct','pair','gap'],'operator')
        slack=F(1,10**8) if mode=='gap' else 0
        require(w<1-slack,'feedback')
        d=max(w*t/(1-slack-w),w/(q*(1-slack)-(q-1)*w))
        ps=max(d+t,d+(1-d)/(2*q))
        pl=max(d+t,d+(1-d)/q)
        require(w*pl<=(1-slack)*d,'nonzero feedback')
        R=w*d if mode=='direct' else w*w*ps/(1-slack)
        if mode=='pair':
            require(q==1,'pair')
        elif mode=='gap':
            require(q>1,'short gaps')
            k=0
            while q**(3*(k+1))<=SHORT_LIMIT: k+=1
            def needed(r):
                return w*w*(ps+(pl-ps)*(r/(r+u))**k)/(1-slack)
            # Rational fixed-point iteration is only a way to find R.
            # The final inequality is checked independently.
            for _ in range(40):
                R=F(int(needed(R)*10**22)+2,10**22)
                if R>=needed(R): break
            require(R>=needed(R),'short gap witness')
    x=w*u/R
    y=lam*R/(R+u)
    require(x>0 and 0<y<lam and (not last or y<=1),'output extraction')
    B=x/(lam-y)
    require(B*y==w,'scan parameterization')
    if mode=='run':
        require(y<=1,'small pools')
        terminal=lam/u+x*y/u*lam/((lam-y)*(1-w))
        small=lam/u*sum((x*(1+y)/u)**j for j in range(17))
        C=max(terminal,small)*10**6
        power=16
    elif mode=='gap':
        C=max(lam/u*(1+w),lam/(lam-y)*y/d)/slack
        power=1
    else:
        C=max(1,y/d)
        power=0
        if mode=='pair':
            C=max(C,1/(B*ps))
            power=1
    return up(C)+N*up(lam),down(x),down(y),power

def check_leaf(q,e,rect,witness):
    a,b,c,d=rect
    t,z,s1,s2=witness
    t,z=F(str(t)),F(str(z))
    require(0<t<=1 and z>0,'source')
    Q=1+sum(v*z**j/t**k for j,k,v in (NEWTON if q else SUB))
    l1,x1,y1,p1=scan(max(q,1),t,s1,False)
    l2,x2,y2,p2=scan(max(q,1),t,s2,True)
    const=(up(t)+N//16*up(Q)+l1+l2-e*y2+p1*up(b)+p2*up(d)
           +up((b-a+1)*(d-c+1)))
    def cost(s,h):
        return (const-s*(down(z)+x1)-h*(y1+x2)
            +choose_cost(a,b,s)+choose_cost(c,d,h))
    pts={(i,j) for i in [a,b] for j in [c,d] if i<=2*j}
    pts.update((i,F(i,2)) for i in [a,b] if 2*c<=i<=2*d)
    pts.update((2*j,j) for j in [c,d] if a<=2*j<=b)
    require(pts,'empty cell')
    v=max(cost(i,j) for i,j in pts)
    # Return a rigorous integer ceiling in bits.
    return -((-v)//(up(2) if v<0 else down(2)))

def check_cover(rects,e):
    # Sweep vertical strips. At each left edge the smallest required h is
    # smallest in the strip, and the active rectangles are constant.
    hi=min(4*e,N)
    top=min(2*e,N)
    cuts={32,hi+1}
    for a,b,c,d in rects:
        require(all(type(i)==int for i in [a,b,c,d]),'integer rectangle')
        require(32<=a<=b<=hi and 16<=c<=d<=top,'rectangle range')
        cuts.update([a,b+1])
    for s in sorted(cuts)[:-1]:
        h=(s+1)//2
        for c,d in sorted((c,d) for a,b,c,d in rects if a<=s<=b):
            require(c<=h,'missing profile')
            h=max(h,d+1)
        require(h>top,'missing high weight')

def sparse(q,e):
    tau=max(q,1)
    g=F(1,tau)
    delta=F(e,N)
    L=1+F(isqrt(int(g*(1-delta)/delta*10**40)),10**20)
    require(L*(L-1)>=g,'tail moment')
    t=delta*L+g*(1-delta)/(L-1)
    require(t<1,'gap convergence')
    b=t/(1-t)
    coeff=[1]
    ans=F(0)
    for s in range(1,32):
        c=sum(((N//16+1)*j-s)*u*tau**k*coeff[s-j]
              for j,k,u in (NEWTON if q else SUB) if j<=s)
        require(c%s==0,'source recurrence')
        coeff.append(c//s)
        moment=sum(comb(N,i)*comb(s-i,i)*g**i*b**(s-i)
                   for i in range(s//2+1))
        ans+=coeff[s]*moment/comb(N,s)/tau
    return ans

def verify(q):
    step = q in STEPS
    filename = (q if step else f'q{q}')+'.json'
    e,goal = STEPS[q] if step else CASES[q]
    rows=json.loads(Path(__file__).with_name(filename).read_text(),parse_float=str)
    if step:
        require(all(w[2][0]==q==w[3][0] for _,w in rows),'method')
        q=1
    if q>=32:
        require(all(w[2][0]=='direct'==w[3][0] for _,w in rows),
                'direct proof needed for the small-prime guarantee')
    check_cover([r for r,w in rows],e)
    exps=[check_leaf(q,e,r,w) for r,w in rows]
    require(max(exps)<0,'trivial leaf')
    dense=sum(F(2)**max(i,-160) for i in exps)
    small=sparse(q,e)
    total=small+dense
    require(100*up(total)<-goal*up(2),'failure bound')
    if q == 1 and not step:
        require(10**6*up(small) < -49647382*up(2), 'Newton sparse exponent')
        require(10**5*up(total) < -4964738*up(2), 'Newton total exponent')
    bits=(-100*up(total))//up(2)
    print(f'{q:3} e={e} cells={len(rows)} max={max(exps)} '
          f'sparse < 2^-{(-100*up(small))//up(2)/100:.2f} '
          f'dense < 2^-{(-100*up(dense))//up(2)/100:.2f} total < 2^-{bits/100:.2f}')

if __name__=='__main__':
    for q in sys.argv[1:] or [*STEPS,*CASES]:
        verify(q if q in STEPS else int(q))
