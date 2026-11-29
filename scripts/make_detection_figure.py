"""Run the trained YOLO26n model on the six example photos of the paper's Figure 1 and draw its detections.

Usage: python scripts/make_detection_figure.py figures/Fig1.png weights/best.pt figures/detections_example.jpg
"""
import sys
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

FIG1, WEIGHTS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CONF = 0.388   # the confidence threshold with the best F1 on validation (figures/Fig7.png)
CROPS = [("Spalling", (36, 173, 359, 496)), ("Scaling", (380, 173, 703, 496)), ("Rust stain", (721, 173, 1044, 496)),
         ("Exposed reinforcement", (36, 580, 359, 903)), ("Efflorescence", (380, 580, 703, 903)), ("Crack", (721, 580, 1044, 903))]
NAMES = {"Exposed_reinforcement": "Exposed reinforcement", "Ruststrain": "Rust stain", "Scaling": "Scaling",
         "Spalling": "Spalling", "crack": "Crack", "efflorescence": "Efflorescence"}
COL = {"Exposed reinforcement": (230, 57, 70), "Rust stain": (247, 127, 0), "Scaling": (58, 134, 255),
       "Spalling": (131, 56, 236), "Crack": (255, 214, 10), "Efflorescence": (45, 198, 83)}
T, PAD = 600, 10
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
small = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
m = YOLO(WEIGHTS)
fig = Image.open(FIG1).convert("RGB")
canvas = Image.new("RGB", (3 * T + 4 * PAD, 2 * T + 3 * PAD), "white")
for i, (title, box) in enumerate(CROPS):
    tile = fig.crop(box).resize((T, T), Image.LANCZOS)
    r = m.predict(tile, conf=CONF, imgsz=640, verbose=False)[0]
    d = ImageDraw.Draw(tile)
    dets = sorted(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()), key=lambda x: -((x[2][2]-x[2][0])*(x[2][3]-x[2][1])))
    placed, seen = [], set()
    for c, p, (x0, y0, x1, y1) in dets:
        name = NAMES[m.names[int(c)]]
        x0, y0, x1, y1 = max(3, x0), max(3, y0), min(T - 3, x1), min(T - 3, y1)
        d.rectangle([x0, y0, x1, y1], outline=COL[name], width=5)
    for c, p, (x0, y0, x1, y1) in dets:
        name = NAMES[m.names[int(c)]]; col = COL[name]
        x0, y0, x1, y1 = max(3, x0), max(3, y0), min(T - 3, x1), min(T - 3, y1)
        lab = f"{p:.2f}" if name in seen else f"{name} {p:.2f}"; seen.add(name)
        w = d.textlength(lab, font=small) + 14
        x0 = min(x0, T - w - 3)
        for ly in ([y0 - 32] if y0 >= 40 else []) + [y0 + 4, y1 - 34]:
            rect = (x0, ly, x0 + w, ly + 30)
            if not any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in placed):
                break
        placed.append(rect)
        d.rectangle(rect, fill=col)
        d.text((x0 + 7, rect[1] + 3), lab, fill="black" if name in ("Crack", "Rust stain") else "white", font=small)
    canvas.paste(tile, (PAD + (i % 3) * (T + PAD), PAD + (i // 3) * (T + PAD)))
    print(title, [(NAMES[m.names[int(c)]], round(p, 2)) for c, p, _ in dets])
canvas.save(OUT, quality=92)
