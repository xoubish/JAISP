import numpy as np, torch, sys
from astropy.wcs import WCS
from astropy.io.fits import Header
from scipy.ndimage import map_coordinates
from PIL import Image
D='/home/shemmati/Work/Projects/JAISP/data/'
T='tile_x01280_y01024_tract5063_patch_24'
cx,cy,hw,hh=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
r=np.load(D+'rubin_tiles_all/'+T+'.npz',allow_pickle=True)
e=np.load(D+'euclid_tiles_all_q1/'+T+'_euclid.npz',allow_pickle=True)
F=torch.load(D+'cached_features_v11_q1/'+T+'_aug0.pt',map_location='cpu',weights_only=False)['features'].numpy()
wr=WCS(Header(r['wcs_hdr'].item())); we=WCS(Header.fromstring(str(e['wcs_VIS'])))
def sig(a):
    a=np.array(a,float); bad=~np.isfinite(a)|(a==0); a[bad]=np.median(a[~bad]); m=np.median(a); s=1.4826*np.median(np.abs(a-m)); return (a-m)/s
def lup(x,Q,top): return np.clip(np.arcsinh(Q*np.clip(x,0,None))/np.arcsinh(Q*top),0,1)
y0,y1,x0,x1=cy-hh,cy+hh,cx-hw,cx+hw
yy,xx=np.mgrid[y0:y1,x0:x1]
ra,dec=we.all_pix2world(xx,yy,0); rx,ry=wr.all_world2pix(ra,dec,0)
b=list(r['bands'])
Rub=np.dstack([lup(map_coordinates(sig(r['img'][b.index(k)]),[ry,rx],order=0),0.10,700) for k in 'irg'])
from scipy.ndimage import median_filter, binary_dilation
def clean(k):
    a=sig(e['img_'+k])[y0:y1,x0:x1].copy(); m=median_filter(a,31); bad=binary_dilation((a<m-8)|(a<-6)|((m>5)&(a<0.4*m)),iterations=3); a[bad]=m[bad]; return a
cH,cJ,cV=clean('H'),clean('J'),clean('VIS')
ok=cH>8; rat=np.median(cJ[ok]/cH[ok]); badJ=binary_dilation((cH>4)&(cJ<0.75*rat*cH),iterations=3); cJ[badJ]=rat*cH[badJ]
Euc=np.dstack([lup(k,0.07,260) for k in [cH,cJ,cV]])
# features: PCA over whole tile -> RGB
C,Hf,Wf=F.shape; X=F.reshape(C,-1).T; X=X-X.mean(0)
U,S,Vt=np.linalg.svd(X[::7],full_matrices=False)
P=(X@Vt[:3].T).reshape(Hf,Wf,3)
s=Hf/e['img_VIS'].shape[0]
fy0,fy1,fx0,fx1=[int(round(v*s)) for v in (y0,y1,x0,x1)]
Pc=P[fy0:fy1,fx0:fx1]
med=np.median(P.reshape(-1,3),axis=0); V=Pc-med
mag=np.linalg.norm(V,axis=2); top=np.percentile(np.linalg.norm(P.reshape(-1,3)-med,axis=1),99.7)
allm=np.linalg.norm(P.reshape(-1,3)-med,axis=1); b0=np.percentile(allm,60)
br=np.clip((mag-b0)/(top-b0),0,1)**0.6
dirn=V/(mag[...,None]+1e-9)
M=np.array([[0.25,0.75,1.0],[1.0,0.55,0.2],[0.75,0.35,1.0]])  # palette per component
col=np.clip(0.55+0.45*dirn@M*1.0,0,1)
Pn=np.clip(np.array([0.05,0.08,0.14])+col*br[...,None]*1.1,0,1)
np.save('pn.npy',Pn)
S_=1.6
def save(a,n): Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).resize((int(2*hw*S_),int(2*hh*S_)),Image.NEAREST if n!='euc' else Image.LANCZOS).save(n+'.png')
save(Rub,'rub'); save(Euc,'euc')
# token mosaic
h,w=int(2*hh*S_),int(2*hw*S_); th,tw=Pn.shape[:2]
out=np.zeros((h,w,3)); 
ys=np.linspace(0,h,th+1).astype(int); xs=np.linspace(0,w,tw+1).astype(int)
for j in range(th):
  for i in range(tw):
    out[ys[j]+1:ys[j+1]-0,xs[i]+1:xs[i+1]-0]=Pn[j,i]
Image.fromarray((out*255).astype(np.uint8)).save('tok.png')
c=Image.new('RGB',(3*w+40,h),(29,53,87))
for k,n in enumerate(['rub','tok','euc']): c.paste(Image.open(n+'.png'),(k*(w+20),0))
c.save('trip.jpg',quality=88); print(Pn.shape,w,h)
