import numpy as np
from astropy.wcs import WCS
from astropy.io.fits import Header
from scipy.ndimage import map_coordinates, zoom
from PIL import Image
D='/home/shemmati/Work/Projects/JAISP/data/'
T='tile_x02048_y02560_tract5063_patch_5'
r=np.load(D+'rubin_tiles_sep_subset40/'+T.replace('_tract','_tract')+'.npz',allow_pickle=True)
e=np.load(D+'euclid_tiles_sep_subset40/'+T+'_euclid.npz',allow_pickle=True)
wr=WCS(Header(r['wcs_hdr'].item())); we=WCS(Header.fromstring(str(e['wcs_VIS'])))
def sig(a):
    a=np.nan_to_num(a); m=np.median(a); s=1.4826*np.median(np.abs(a-m)); return (a-m)/s
def lup(x,Q=0.04,top=400): return np.clip(np.arcsinh(Q*np.clip(x,0,None))/np.arcsinh(Q*top),0,1)
y0,y1=400,750
H,W=1084,1084
yy,xx=np.mgrid[y0:y1,0:W]
ra,dec=we.all_pix2world(xx,yy,0); rx,ry=wr.all_world2pix(ra,dec,0)
bands=list(r['bands'])
Rub=np.dstack([lup(map_coordinates(sig(r['img'][bands.index(b)]),[ry,rx],order=0),Q=0.12,top=200) for b in 'irg'])
Euc=np.dstack([lup(sig(e['img_'+b][y0:y1]),Q=0.06,top=250) for b in ['H','J','VIS']])
f=2400/W
Rub=zoom(Rub,(f,f,1),order=0); Euc=zoom(Euc,(f,f,1),order=1)
h,w,_=Euc.shape
# token zone
B=26
avg=0.5*(Rub+Euc)
tok=np.zeros_like(avg)
rng=np.random.default_rng(3)
hi=np.array([0.42,0.85,1.0]); vi=np.array([0.62,0.45,1.0])
for j in range(0,h,B):
  for i in range(0,w,B):
    c=avg[j:j+B,i:i+B].reshape(-1,3).mean(0)
    c=np.clip(c**0.8*1.3,0,0.85)
    base=0.10+0.25*rng.random()
    col=np.clip(c+base*(vi if rng.random()<0.5 else hi)*0.6,0,1)
    if rng.random()<0.06: col=np.clip(col+0.35*hi,0,1)
    tok[j+2:j+B-2,i+2:i+B-2]=col
xs=np.linspace(0,1,w)
def sm(t): t=np.clip(t,0,1); return t*t*(3-2*t)
img=np.where((xs<0.5)[None,:,None],Euc,Rub).copy()
# soft cross-fade underneath
wR=sm((xs-0.42)/0.16)[None,:,None]; img=(1-wR)*Euc+wR*Rub
rng2=np.random.default_rng(7)
for j in range(0,h,B):
  for i in range(0,w,B):
    xc=(i+B/2)/w
    p=sm((xc-0.18)/0.2)*sm((0.84-xc)/0.2)
    if rng2.random()<p:
      img[j:j+B,i:i+B]=img[j:j+B,i:i+B]*0.15
      img[j+2:j+B-2,i+2:i+B-2]=tok[j+2:j+B-2,i+2:i+B-2]
img=img[:,60:]
Image.fromarray((np.clip(img,0,1)*255).astype(np.uint8)).save('banner.jpg',quality=88)
print(img.shape)
