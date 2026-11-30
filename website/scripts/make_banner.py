import numpy as np
from PIL import Image, ImageDraw, ImageFilter
rng=np.random.default_rng(11)
W,H=2400,820
rub=np.asarray(Image.open('rub.png').convert('RGB'),float)/255
euc=np.asarray(Image.open('euc.png').convert('RGB'),float)/255
Pn=np.load('pn.npy')
canvas=np.zeros((H,W,3))
# background: deep navy with soft centre glow
yy,xx=np.mgrid[0:H,0:W]
g=np.exp(-(((xx-W/2)/700)**2+((yy-H/2)/420)**2))
canvas+=np.array([0.02,0.035,0.07])+g[...,None]*np.array([0.04,0.07,0.13])
# faint stars
for _ in range(500):
    x,y=rng.integers(0,W),rng.integers(0,H); canvas[y,x]+=rng.random()*0.5
def place(img,x0,scale,fade_side):
    im=Image.fromarray((img*255).astype(np.uint8)); w,h=int(im.width*scale),int(im.height*scale)
    a=np.asarray(im.resize((w,h),Image.LANCZOS if fade_side=='L' else Image.NEAREST),float)/255
    y0=(H-h)//2
    u=np.linspace(0,1,w)[None,:]; v=np.linspace(0,1,h)[:,None]
    edge=np.clip(np.minimum(v,1-v)/0.18,0,1)
    if fade_side=='R': al=np.clip(u/0.12,0,1)*np.clip((1-u)/0.28,0,1)
    else: al=np.clip((1-u)/0.12,0,1)*np.clip(u/0.28,0,1)
    al=(al*edge)**1.2
    return a,al,x0,y0,w,h
cell=9
parts=[]  # x,y,size,color,alpha
def disperse(a,al,x0,y0,w,h,side,tint):
    out=a*al[...,None]
    for j in range(0,h-cell,cell):
        for i in range(0,w-cell,cell):
            u=i/w
            t=(u-0.63)/0.37 if side=='R' else (0.37-u)/0.37
            if t<=0: continue
            c=a[j:j+cell,i:i+cell].reshape(-1,3).mean(0); b=c.max()
            if b<0.05 and rng.random()>0.03: continue
            if rng.random()<t**1.3*0.9:
                d=rng.random()**1.4*(640*t+120)
                tt=min(d/640,1)
                cy=H/2; y=y0+j; x=x0+i
                xn=x+d if side=='R' else x-d
                yn=y+(cy-y)*0.55*tt+rng.normal(0,14*tt)
                col=np.clip(c*1.6+tint*(0.12+0.25*tt),0,1)
                if b<0.05: col=tint*0.5
                parts.append((xn,yn,cell*(1-0.55*tt),col,(1-0.6*tt)*min(1,0.35+b*3)))
                out[j:j+cell,i:i+cell]*=0.25
    canvas[y0:y0+h,x0:x0+w]+=out
GOLD=np.array([1.0,0.72,0.25]); CYAN=np.array([0.3,0.75,1.0])
R=place(rub,30,1.22,'R'); disperse(*R,'R',GOLD)
E=place(euc,W-30-int(672*1.22),1.22,'L'); disperse(*E,'L',CYAN)
# centre token mosaic
th,tw=Pn.shape[:2]; s=6; cw,ch=tw*s,th*s; cx0,cy0=(W-cw)//2,(H-ch)//2
for j in range(th):
    for i in range(tw):
        r=np.hypot((i-tw/2)/(tw/2),(j-th/2)/(th/2))
        keep=np.clip((1.05-r)/0.35,0,1)
        if rng.random()>keep: 
            continue
        c=Pn[j,i]; col=np.clip((c-np.array([0.05,0.08,0.14]))*1.15+np.array([0.05,0.09,0.16]),0,1)
        x,y=cx0+i*s,cy0+j*s
        if r>0.75 and rng.random()<0.5:
            ang=np.arctan2(j-th/2,i-tw/2); d=rng.random()*90; x+=np.cos(ang)*d; y+=np.sin(ang)*d
        parts.append((x,y,s-1,col,0.95))
layer=Image.new('RGB',(W,H),(0,0,0)); dr=ImageDraw.Draw(layer)
for x,y,sz,col,al in parts:
    c=tuple(int(255*v*al) for v in col); dr.rectangle([x,y,x+sz,y+sz],fill=c)
L=np.asarray(layer,float)/255
# flow / attention arcs
arc=Image.new('RGB',(W,H),(0,0,0)); da=ImageDraw.Draw(arc)
def bez(p0,p1,p2,n=80):
    t=np.linspace(0,1,n)[:,None]; return (1-t)**2*p0+2*(1-t)*t*p1+t**2*p2
br=Pn.max(2); ys,xs=np.where(br>np.percentile(br,97)); idx=rng.choice(len(ys),60)
nodes=np.c_[cx0+xs[idx]*s,cy0+ys[idx]*s].astype(float)
for k in range(70):
    a,b=nodes[rng.integers(60)],nodes[rng.integers(60)]
    m=(a+b)/2+rng.normal(0,70,2); pts=bez(a,m,b)
    col=GOLD if rng.random()<0.5 else CYAN
    da.line([tuple(p) for p in pts],fill=tuple(int(255*v*0.35) for v in col),width=1)
for k in range(46):
    left=k%2==0; n=nodes[rng.integers(60)]
    src=np.array([rng.uniform(420,820) if left else rng.uniform(W-820,W-420), rng.uniform(H*0.2,H*0.8)])
    m=np.array([(src[0]+n[0])/2, src[1]+rng.normal(0,90)]); pts=bez(src,m,n)
    col=GOLD if left else CYAN
    da.line([tuple(p) for p in pts],fill=tuple(int(255*v*0.30) for v in col),width=1)
for n in nodes: da.ellipse([n[0]-2,n[1]-2,n[0]+3,n[1]+3],fill=(255,255,255))
A=np.asarray(arc,float)/255
glowA=np.asarray(arc.filter(ImageFilter.GaussianBlur(6)),float)/255
glowL=np.asarray(layer.filter(ImageFilter.GaussianBlur(10)),float)/255
img=canvas+L*0.9+0.3*glowL+A+1.3*glowA
img=np.clip(img,0,1)**0.95
Image.fromarray((img*255).astype(np.uint8)).save('art.jpg',quality=90)
