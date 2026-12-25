"""4x anime image upscaler (6-block RRDBNet). The RealESRGAN_x4plus_anime_6B.pth weights are only read if already on this computer."""
import os, numpy as np, torch
from torch import nn
from torch.nn import functional as Fn
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PT = os.path.join(_A, 'weights', 'RealESRGAN_x4plus_anime_6B.pth')
PT = PT if os.path.isfile(PT) else None


class RDB(nn.Module):
    def __init__(s,n=64,g=32):
        super().__init__()
        for i in range(5): setattr(s,f'conv{i+1}',nn.Conv2d(n+i*g,g if i<4 else n,3,1,1))
    def forward(s,x):
        o=[x]
        for i in range(4): o.append(Fn.leaky_relu(getattr(s,f'conv{i+1}')(torch.cat(o,1)),.2))
        return x+.2*s.conv5(torch.cat(o,1))
class RRDB(nn.Module):
    def __init__(s): super().__init__(); s.rdb1,s.rdb2,s.rdb3=RDB(),RDB(),RDB()
    def forward(s,x): return x+.2*s.rdb3(s.rdb2(s.rdb1(x)))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); c=lambda a,b:nn.Conv2d(a,b,3,1,1); s.conv_first=c(3,64); s.body=nn.Sequential(*[RRDB() for _ in range(6)]); s.conv_body,s.conv_up1,s.conv_up2,s.conv_hr,s.conv_last=c(64,64),c(64,64),c(64,64),c(64,64),c(64,3)
    def forward(s,x):
        f=s.conv_first(x); f=f+s.conv_body(s.body(f)); l=lambda y:Fn.leaky_relu(y,.2); u=lambda y:Fn.interpolate(y,scale_factor=2); f=l(s.conv_up1(u(f))); f=l(s.conv_up2(u(f))); return s.conv_last(l(s.conv_hr(f)))
_n=None
def upscale(a,t=256,p=16):
    """a uint8 HxWx3 -> 4x"""
    global _n; dv='cuda' if torch.cuda.is_available() else 'cpu'
    if PT is None: raise FileNotFoundError('RealESRGAN weights')
    if _n is None: _n=Net(); _n.load_state_dict(torch.load(PT,map_location='cpu',weights_only=True)['params_ema']); _n=_n.eval().to(dv).half() if dv=='cuda' else _n.eval()
    H,W=a.shape[:2]; b=np.pad(a,((p,p),(p,p),(0,0)),'edge'); o=np.zeros((H*4,W*4,3),'u1')
    for y in range(0,H,t):
        for x in range(0,W,t):
            h,w=min(t,H-y),min(t,W-x); q=torch.from_numpy(b[y:y+h+2*p,x:x+w+2*p].copy()).to(dv).permute(2,0,1)[None]/255.
            with torch.no_grad(): r=_n(q.half() if dv=='cuda' else q)[0].float().clamp(0,1).permute(1,2,0).cpu().numpy()
            o[y*4:(y+h)*4,x*4:(x+w)*4]=(r[p*4:(p+h)*4,p*4:(p+w)*4]*255).round()
    return o
