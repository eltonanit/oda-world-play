# Cielo che si muove sul manifesto di caricamento: maschera del cielo (senza personaggi, logo, isole) e due nuvole a mattonella.
import cv2, numpy as np, glob, os
from ultralytics import SAM
from PIL import Image
img = cv2.imread('out/fondo.jpg'); H, W = img.shape[:2]
unione = np.zeros((H, W), np.uint8)
for f in glob.glob('m_*.png'): unione |= (cv2.imread(f, 0) > 127).astype(np.uint8)
m = SAM('sam_b.pt')
r = m(img, bboxes=[[95, 885, 765, 1205]], points=[[[430, 1080], [430, 960], [250, 1090], [620, 1090], [430, 1165], [300, 1020], [560, 1020]]], labels=[[1] * 7], verbose=False)[0]
logo = r.masks.data[0].cpu().numpy().astype(np.uint8)
if logo.shape != (H, W): logo = cv2.resize(logo, (W, H), interpolation=cv2.INTER_NEAREST)
# tutto quello che nel riquadro del logo non e' blu cielo e' logo (contorni neri, teschio, corda)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
blu = ((hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 1] > 110) & (hsv[..., 2] > 60)).astype(np.uint8)
riq = np.zeros((H, W), np.uint8); riq[880:1210, 90:770] = 1
logo = logo | (riq & (1 - blu))
logo = cv2.morphologyEx(logo, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(logo)
logo = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
cv2.floodFill(inv := (1 - logo).astype(np.uint8), None, (0, 0), 2); logo = (inv != 2).astype(np.uint8)   # buchi chiusi
logo = cv2.dilate(logo, np.ones((9, 9), np.uint8))
fuori = cv2.dilate(unione, np.ones((7, 7), np.uint8)) | logo
a = np.ones((H, W), np.float32)
yy = np.arange(H, dtype=np.float32)[:, None]
a *= np.clip((1195 - yy) / 190, 0, 1) ** 1.2          # verso l'orizzonte torna il cielo dipinto (tramonto, isole)
a *= 1 - cv2.GaussianBlur(fuori.astype(np.float32), (0, 0), 2.2)
a[fuori > 0] = 0
masc = np.zeros((H, W, 4), np.uint8); masc[..., 3] = (a * 255).astype(np.uint8); masc[..., :3] = 255
Image.fromarray(masc).resize((W // 2, H // 2), Image.LANCZOS).save('out/cielo-maschera.png', optimize=True)
vista = img.copy().astype(np.float32); vista = vista * (1 - a[..., None]) + np.array([255, 0, 255]) * a[..., None]
cv2.imwrite('cielo-vista.jpg', cv2.resize(vista.astype(np.uint8), (W // 2, H // 2)))

def rumore(w, h, beta, seme, sx=1.0):
    rng = np.random.default_rng(seme)
    f = np.fft.fft2(rng.standard_normal((h, w)))
    fx = np.fft.fftfreq(w)[None, :] * w * sx; fy = np.fft.fftfreq(h)[:, None] * h
    k = np.sqrt(fx * fx + fy * fy); k[0, 0] = 1
    n = np.real(np.fft.ifft2(f / k ** beta)); n -= n.mean(); n /= n.std()
    return n
def liscio(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def nuvole(w, h, seme, soglia, toni, nome, beta=1.75, sx=0.55, q=82):
    n = rumore(w, h, beta, seme, sx)
    alfa = liscio(n, soglia, soglia + 0.16)
    luce = n - np.roll(n, -14, axis=0) + 0.35 * (n - soglia)     # chiaro in alto, ombra sotto
    t = liscio(luce, -0.25, 0.55)
    t = np.round(t * 3) / 3                                       # a tinte piatte, come il disegno
    t = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.2)
    c0, c1 = np.array(toni[0], np.float32), np.array(toni[1], np.float32)
    rgb = c0 + (c1 - c0) * t[..., None]
    out = np.dstack([rgb, alfa * 255]).astype(np.uint8)
    Image.fromarray(out, 'RGBA').save(f'out/{nome}.webp', quality=q, method=6)
    print(nome, os.path.getsize(f'out/{nome}.webp') // 1024, 'KB', 'copertura', round(float(alfa.mean()), 2))
nuvole(1024, 512, 11, 0.62, ((150, 190, 240), (255, 255, 255)), 'nuvole', beta=1.5, sx=0.6)
nuvole(1024, 512, 29, -0.15, ((14, 18, 48), (92, 100, 156)), 'temporale', beta=1.62, sx=0.55)
print('maschera', os.path.getsize('out/cielo-maschera.png') // 1024, 'KB')
