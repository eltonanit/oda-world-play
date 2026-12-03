import numpy as np, cv2, json
from ultralytics import SAM
img = cv2.imread('carica.jpg'); H, W = img.shape[:2]
chi = {  # dal fondo al davanti: scatola e punti dentro
 'franky': ((10,290,430,580), [(285,380),(300,470),(110,430)]),
 'brook':  ((360,265,615,540), [(490,370),(490,480),(490,300)]),
 'jinbe':  ((590,310,868,780), [(745,400),(780,520),(810,700)]),
 'zoro':   ((0,410,255,730), [(190,480),(90,640),(180,600)]),
 'sanji':  ((530,430,705,650), [(615,500),(590,600)]),
 'robin':  ((175,495,355,745), [(290,570),(270,680)]),
 'usopp':  ((0,625,265,1010), [(140,720),(60,900),(160,830)]),
 'nami':   ((495,575,815,870), [(680,660),(620,760)]),
 'luffy':  ((115,535,615,1005), [(450,680),(300,790),(460,890),(450,580)]),
 'chopper':((555,765,850,1012), [(700,880),(720,810)]),
}
m = SAM('sam_b.pt'); vista = img.copy(); rng = np.random.default_rng(3)
for n, (box, pts) in chi.items():
    r = m(img, bboxes=[list(box)], points=[[list(p) for p in pts]], labels=[[1]*len(pts)], verbose=False)[0]
    k = r.masks.data[0].cpu().numpy().astype(np.uint8)
    if k.shape != (H, W): k = cv2.resize(k, (W, H), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f'm_{n}.png', k*255)
    col = rng.integers(60, 255, 3).tolist()
    vista[k > 0] = (0.45*vista[k > 0] + 0.55*np.array(col)).astype(np.uint8)
    c, _ = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(vista, c, -1, (255,255,255), 2)
    print(n, int(k.sum()))
cv2.imwrite('vista.jpg', vista[200:1050])
