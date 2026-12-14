import os
import re
import sys
import json
from difflib import SequenceMatcher
import cv2
import numpy as np

# 1. Wajib di-set SEBELUM import paddle / paddleocr untuk mematikan PIR + oneDNN bug
#    (diselaraskan persis dengan HybridKTMOcrPipeline Fase 5).
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import paddle

# 2. paddle.set_flags DIPANGGIL SEBELUM import PaddleOCR (diselaraskan dengan Fase 5).
try:
    paddle.set_flags({"FLAGS_use_mkldnn": False, "FLAGS_enable_pir_api": False})
except Exception:
    pass

from paddleocr import PaddleOCR
from ultralytics import YOLO


class StandaloneKTMExtractor:
    FIELD_NAMES = ["kampus", "nim", "nama", "jurusan", "masa_berlaku"]

    def __init__(self, weights_path="best_ktm_yolo26n.pt", schema_path="ktm_schema_config.json",
                 card_conf: float = 0.35, field_conf: float = 0.20):
        with open(schema_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.classes = self.cfg["classes"]
        self.class_to_id = {c: i for i, c in enumerate(self.classes)}
        self.prodi_list = self.cfg["prodi_polinema"]
        self.card_conf = card_conf
        self.field_conf = field_conf
        self.detector = YOLO(weights_path)

        # Konfigurasi PaddleOCR identik dengan HybridKTMOcrPipeline Fase 5.
        try:
            self.ocr = PaddleOCR(
                lang="en",
                ocr_version="PP-OCRv4",
                device="cpu",
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        except TypeError:
            # Fallback untuk PaddleOCR 2.x
            self.ocr = PaddleOCR(
                use_angle_cls=False,
                lang="en",
                use_gpu=False,
                enable_mkldnn=False,
                show_log=False,
            )

    @staticmethod
    def _prep_crop(crop_bgr, field_name):
        """Upscaling, CLAHE, dan border padding -- identik dengan
        HybridKTMOcrPipeline._preprocess_crop_for_ocr() di Fase 5."""
        if crop_bgr is None or crop_bgr.size == 0:
            return crop_bgr

        h, w = crop_bgr.shape[:2]
        target_h = 64 if field_name in ("nim", "masa_berlaku") else 56
        if h < target_h:
            scale = target_h / max(1, h)
            crop_bgr = cv2.resize(
                crop_bgr,
                (max(16, int(round(w * scale))), target_h),
                interpolation=cv2.INTER_CUBIC,
            )

        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        # clipLimit CLAHE identik Fase 5: 3.0 untuk nim/jurusan/nama, 2.2 lainnya.
        clip = 3.0 if field_name in ("nim", "jurusan", "nama") else 2.2
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4))
        l_enh = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

        # Padding identik Fase 5: (top, bottom, left, right) = (14, 14, 20, 20).
        return cv2.copyMakeBorder(enhanced, 14, 14, 20, 20, borderType=cv2.BORDER_REPLICATE)

    def _ocr_crop(self, crop_bgr):
        """Ekstraksi teks & skor rata-rata -- kompatibel PaddleOCR 2.x & 3.x,
        identik dengan HybridKTMOcrPipeline._run_paddle_single_crop() di Fase 5."""
        if crop_bgr is None or crop_bgr.size == 0:
            return "", 0.0

        texts, scores = [], []
        try:
            if hasattr(self.ocr, "predict"):
                res = self.ocr.predict(crop_bgr)
                for item in res or []:
                    rec_texts = item.get("rec_texts", []) if isinstance(item, dict) else getattr(item, "rec_texts", [])
                    rec_scores = item.get("rec_scores", []) if isinstance(item, dict) else getattr(item, "rec_scores", [])
                    for t, s in zip(rec_texts, rec_scores):
                        if str(t).strip():
                            texts.append(str(t).strip())
                            scores.append(float(s))
            else:
                res = self.ocr.ocr(crop_bgr, cls=False)
                if res and res[0]:
                    for line in res[0]:
                        txt, conf = line[1][0], float(line[1][1])
                        if str(txt).strip():
                            texts.append(str(txt).strip())
                            scores.append(conf)
        except Exception as e:
            print(f"[WARN] PaddleOCR error pada crop: {e}")

        joined_text = " ".join(texts).strip()
        mean_conf = float(np.mean(scores)) if scores else 0.0
        return joined_text, mean_conf

    def _postprocess(self, fname, raw_text):
        """Normalisasi & koreksi domain -- identik dengan
        HybridKTMOcrPipeline.postprocess_field() di Fase 5."""
        txt = re.sub(r"\s+", " ", (raw_text or "").strip()).upper()
        if not txt:
            return ""

        if fname == "kampus":
            sim = SequenceMatcher(None, txt, "POLITEKNIK NEGERI MALANG").ratio()
            return "POLITEKNIK NEGERI MALANG" if sim >= 0.55 else txt

        if fname == "nim":
            tr = str.maketrans({
                "O": "0", "Q": "0", "D": "0",
                "I": "1", "L": "1", "|": "1",
                "Z": "2", "S": "5", "G": "6",
                "T": "7", "B": "8", "g": "9",
            })
            digits = re.sub(r"[^0-9]", "", txt.translate(tr))
            m = re.search(r"\d{2}[34]\d{7}", digits)
            if m:
                return m.group(0)
            return digits[:10] if len(digits) >= 8 else digits

        if fname == "masa_berlaku":
            tr = str.maketrans({
                "O": "0", "Q": "0", "D": "0",
                "I": "1", "L": "1",
                "Z": "2", "S": "5", "B": "8",
            })
            cleaned = txt.translate(tr)
            m = re.search(r"(0[1-9]|1[0-2])\s*[/\-]\s*(\d{2})", cleaned)
            if m:
                return f"{m.group(1)}/{m.group(2)}"
            digits = re.sub(r"[^0-9]", "", cleaned)
            if len(digits) == 4 and 1 <= int(digits[:2]) <= 12:
                return f"{digits[:2]}/{digits[2:]}"
            return cleaned

        if fname == "jurusan":
            cleaned = re.sub(r"[^A-Z0-9\-\.\s]", "", txt).strip()
            best_p, best_s = cleaned, 0.0
            for cand in self.prodi_list:
                s = SequenceMatcher(None, cleaned, cand.upper()).ratio()
                if s > best_s:
                    best_s, best_p = s, cand
            return best_p if best_s >= 0.58 else cleaned

        if fname == "nama":
            cleaned = re.sub(r"[^A-Z\s\.\'\-]", "", txt)
            return re.sub(r"\s+", " ", cleaned).strip()

        return txt

    def extract(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")
        H, W = img.shape[:2]
        card_id = self.class_to_id["kartu_ktm"]

        s1 = self.detector.predict(img, conf=self.card_conf, verbose=False)[0]
        cx1, cy1, cx2, cy2 = 0, 0, W, H
        if s1.boxes is not None and len(s1.boxes) > 0:
            best_a = -1.0
            for b in s1.boxes:
                if int(b.cls.item()) == card_id:
                    x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
                    if (x2 - x1) * (y2 - y1) > best_a:
                        best_a = (x2 - x1) * (y2 - y1)
                        cx1, cy1 = max(0, int(x1 - 0.02 * (x2 - x1))), max(0, int(y1 - 0.02 * (y2 - y1)))
                        cx2, cy2 = min(W, int(x2 + 0.02 * (x2 - x1))), min(H, int(y2 + 0.02 * (y2 - y1)))

        card_crop = img[cy1:cy2, cx1:cx2]
        s2 = self.detector.predict(card_crop, conf=self.field_conf, iou=0.45, verbose=False)[0]
        dets = {}
        if s2.boxes is not None:
            for b in s2.boxes:
                cid = int(b.cls.item())
                if cid != card_id and cid < len(self.classes):
                    cname = self.classes[cid]
                    conf = float(b.conf.item())
                    if cname not in dets or conf > dets[cname][0]:
                        fx1, fy1, fx2, fy2 = b.xyxy[0].cpu().numpy()
                        dets[cname] = (conf, (
                            max(0, int(cx1 + fx1 - 0.03 * (fx2 - fx1))),
                            max(0, int(cy1 + fy1 - 0.05 * (fy2 - fy1))),
                            min(W, int(cx1 + fx2 + 0.03 * (fx2 - fx1))),
                            min(H, int(cy1 + fy2 + 0.05 * (fy2 - fy1))),
                        ))

        result = {}
        for fname in self.FIELD_NAMES:
            if fname not in dets:
                result[fname] = ""
                continue
            bx1, by1, bx2, by2 = dets[fname][1]
            raw, _ = self._ocr_crop(self._prep_crop(img[by1:by2, bx1:bx2], fname))
            result[fname] = self._postprocess(fname, raw)
        return result


if __name__ == "__main__":
    img_arg = sys.argv[1] if len(sys.argv) > 1 else "ktm.jpg"
    extractor = StandaloneKTMExtractor()
    print(json.dumps(extractor.extract(img_arg), indent=2, ensure_ascii=False))
