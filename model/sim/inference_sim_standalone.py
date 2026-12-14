# === inference_sim_standalone.py ===
# Auto-digenerate dari notebook ocr-sim-v2 (CELL 8A + CELL 8B).
import os
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"

import re
import math
import json
import difflib
import sys
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from paddleocr import PaddleOCR


class SIMImagePreprocessor:
    """Modular image preprocessing untuk YOLO Stage-2 dan PaddleOCR 3.x."""

    def __init__(
        self,
        target_roi_height: int = 64,
        tiny_roi_height: int = 84,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: tuple[int, int] = (8, 8),
        sharpen_amount: float = 0.65,
        max_deskew_angle: float = 10.0,
    ):
        self.target_roi_height = target_roi_height
        self.tiny_roi_height = tiny_roi_height
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid = clahe_tile_grid
        self.sharpen_amount = sharpen_amount
        self.max_deskew_angle = max_deskew_angle

    # --- A. IMAGE PREPARATION ---
    @staticmethod
    def validate_image(img: np.ndarray) -> np.ndarray:
        if img is None or not isinstance(img, np.ndarray) or img.size == 0:
            raise ValueError("Citra input kosong atau tidak valid (None / size == 0).")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    @staticmethod
    def resize_keep_aspect_ratio(
        img: np.ndarray,
        target_height: int = None,
        target_width: int = None,
        upscale_only: bool = True,
    ) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return img, 1.0
        if target_height is not None:
            scale = target_height / float(h)
        elif target_width is not None:
            scale = target_width / float(w)
        else:
            return img, 1.0

        if upscale_only and scale <= 1.0:
            return img.copy(), 1.0

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        return cv2.resize(img, (new_w, new_h), interpolation=interp), scale

    @staticmethod
    def to_grayscale(img_bgr: np.ndarray) -> np.ndarray:
        if img_bgr.ndim == 2:
            return img_bgr.copy()
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # --- B. NOISE REDUCTION ---
    @staticmethod
    def reduce_noise(
        img: np.ndarray,
        method: str = "bilateral",
        d: int = 5,
        sigma_color: float = 35.0,
        sigma_space: float = 35.0,
        median_ksize: int = 3,
    ) -> np.ndarray:
        if method == "none":
            return img.copy()
        elif method == "bilateral":
            return cv2.bilateralFilter(img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        elif method == "median":
            k = median_ksize if median_ksize % 2 == 1 else median_ksize + 1
            return cv2.medianBlur(img, k)
        elif method == "gaussian":
            return cv2.GaussianBlur(img, (3, 3), 0)
        raise ValueError(f"Metode noise reduction tidak dikenal: {method}")

    # --- C. CONTRAST ENHANCEMENT (ADAPTIVE QUALITY GATE) ---
    @staticmethod
    def assess_image_quality(img_bgr: np.ndarray) -> dict:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return {
            "mean_l": round(float(np.mean(l_chan)), 2),
            "std_l": round(float(np.std(l_chan)), 2),
            "laplacian_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        }

    def enhance_contrast(
        self,
        img_bgr: np.ndarray,
        adaptive: bool = True,
        quality_metrics: dict = None,
    ) -> tuple[np.ndarray, bool]:
        metrics = quality_metrics or self.assess_image_quality(img_bgr)
        need_clahe = (
            metrics["mean_l"] < 95.0
            or metrics["mean_l"] > 210.0
            or metrics["std_l"] < 38.0
        )
        if adaptive and not need_clahe:
            return img_bgr.copy(), False

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid,
        )
        l_eq = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR), True

    # --- D. IMAGE BINARIZATION ---
    @staticmethod
    def binarize_image(
        gray_img: np.ndarray,
        method: str = "otsu",
        block_size: int = 21,
        c: int = 10,
    ) -> np.ndarray:
        if method == "otsu":
            _, binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive":
            bs = block_size if block_size % 2 == 1 else block_size + 1
            binary = cv2.adaptiveThreshold(
                gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c
            )
        elif method == "global":
            _, binary = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY)
        else:
            raise ValueError(f"Metode binarization tidak dikenal: {method}")

        if np.mean(binary) < 127.0:
            binary = cv2.bitwise_not(binary)
        return binary

    # --- E. IMAGE CORRECTION (DESKEW, SHARPENING, MORPHOLOGY) ---
    def estimate_skew_angle(self, img_bgr: np.ndarray) -> float:
        gray = self.to_grayscale(img_bgr)
        h, w = gray.shape[:2]
        roi = gray[int(h * 0.15):int(h * 0.85), int(w * 0.25):int(w * 0.95)]
        edges = cv2.Canny(roi, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=60,
            minLineLength=max(40, int(roi.shape[1] * 0.25)),
            maxLineGap=10,
        )
        if lines is None:
            return 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(deg) <= self.max_deskew_angle:
                angles.append(deg)

        if not angles:
            return 0.0
        median_angle = float(np.median(angles))
        return median_angle if abs(median_angle) >= 0.4 else 0.0

    def deskew_card(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        angle = self.estimate_skew_angle(img_bgr)
        if abs(angle) < 0.4:
            return img_bgr.copy(), 0.0
        h, w = img_bgr.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        rotated = cv2.warpAffine(
            img_bgr,
            M,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated, round(angle, 2)

    def sharpen_image(
        self,
        img: np.ndarray,
        sigma: float = 1.2,
        adaptive: bool = True,
        laplacian_var: float = None,
        was_upscaled: bool = False,
    ) -> tuple[np.ndarray, bool]:
        if laplacian_var is None:
            gray = self.to_grayscale(img)
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        need_sharpen = was_upscaled or (laplacian_var < 120.0)
        if adaptive and not need_sharpen:
            return img.copy(), False

        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
        sharpened = cv2.addWeighted(
            img, 1.0 + self.sharpen_amount, blurred, -self.sharpen_amount, 0
        )
        return sharpened, True

    @staticmethod
    def apply_morphology(binary_img: np.ndarray, op: str = "open", ksize: int = 2) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        if op == "open":
            return cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel)
        elif op == "close":
            return cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)
        elif op == "erode":
            return cv2.erode(binary_img, kernel, iterations=1)
        elif op == "dilate":
            return cv2.dilate(binary_img, kernel, iterations=1)
        return binary_img.copy()

    @staticmethod
    def add_white_border(img: np.ndarray, pad: int = 16) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(
            img,
            pad,
            pad,
            pad,
            pad,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

    # --- ORKESTRATOR 1: YOLO STAGE-2 CARD PREPARATION ---
    def process_for_yolo_stage2(
        self,
        card_crop_bgr: np.ndarray,
        target_size: tuple[int, int] = (1536, 904),
        enable_deskew: bool = True,
    ) -> tuple[np.ndarray, float]:
        card = self.validate_image(card_crop_bgr)
        skew_angle = 0.0
        if enable_deskew:
            card, skew_angle = self.deskew_card(card)
        normalized = cv2.resize(card, target_size, interpolation=cv2.INTER_CUBIC)
        return normalized, skew_angle

    # --- ORKESTRATOR 2: PADDLEOCR ROI PREPARATION (3 VARIAN) ---
    def process_roi_for_ocr(
        self,
        roi_bgr: np.ndarray,
        mode: str = "adaptive_ocr_enhanced",
        is_tiny: bool = False,
        return_stages: bool = False,
    ) -> dict:
        orig = self.validate_image(roi_bgr)
        h, _ = orig.shape[:2]
        pad = 28 if is_tiny else 16

        if mode == "baseline_v7":
            if is_tiny or h < 42:
                scale = max(2.0, 56.0 / max(h, 1))
                resized = cv2.resize(orig, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            else:
                resized = orig.copy()
            final = self.add_white_border(resized, pad=(28 if is_tiny else 14))
            return {
                "image": final,
                "meta": {"mode": mode, "clahe_applied": False, "sharpen_applied": False},
                "stages": {"1_original": orig, "7_final": final} if return_stages else None,
            }

        target_h = self.tiny_roi_height if is_tiny else self.target_roi_height
        resized, scale = self.resize_keep_aspect_ratio(orig, target_height=target_h, upscale_only=True)
        was_upscaled = scale > 1.0

        quality = self.assess_image_quality(resized)
        gray_stage = self.to_grayscale(resized)
        denoised = self.reduce_noise(resized, method="bilateral")
        contrasted, clahe_applied = self.enhance_contrast(
            denoised, adaptive=True, quality_metrics=quality
        )
        sharpened, sharpen_applied = self.sharpen_image(
            contrasted,
            adaptive=True,
            laplacian_var=quality["laplacian_var"],
            was_upscaled=was_upscaled,
        )

        gray_after = self.to_grayscale(sharpened)
        thresh_otsu = self.binarize_image(gray_after, method="otsu")

        if mode == "adaptive_ocr_enhanced":
            final = self.add_white_border(sharpened, pad=pad)
        elif mode == "adaptive_binarized":
            cleaned_bin = self.apply_morphology(thresh_otsu, op="open", ksize=2)
            final = self.add_white_border(cleaned_bin, pad=pad)
        else:
            raise ValueError(f"Mode preprocessing tidak dikenal: {mode}")

        stages = None
        if return_stages:
            stages = {
                "1_original": orig,
                "2_grayscale": cv2.cvtColor(gray_stage, cv2.COLOR_GRAY2BGR),
                "3_noise_reduction": denoised,
                "4_contrast_enhancement": contrasted,
                "5_thresholding": cv2.cvtColor(thresh_otsu, cv2.COLOR_GRAY2BGR),
                "6_sharpening": sharpened,
                "7_final": final,
            }

        return {
            "image": final,
            "meta": {
                "mode": mode,
                "scale": round(scale, 2),
                **quality,
                "clahe_applied": clahe_applied,
                "sharpen_applied": sharpen_applied,
            },
            "stages": stages,
        }


class HybridSIMOcrPipeline:
    def __init__(
        self,
        yolo_weights_path: str,
        ref_dir: str = "ref_sim_csv",
        preprocess_mode: str = "adaptive_ocr_enhanced",
        enable_deskew: bool = True,
    ):
        self.detector = YOLO(yolo_weights_path)
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang="id",
            enable_mkldnn=False,
        )
        self.preprocessor = SIMImagePreprocessor()
        self.preprocess_mode = preprocess_mode
        self.enable_deskew = enable_deskew

        self.tipe_sim_list = pd.read_csv(f"{ref_dir}/TIPE_SIM.csv")["golongan"].astype(str).tolist()
        self.penerbit_list = pd.read_csv(f"{ref_dir}/PENERBIT_SIM.csv")["penerbit"].astype(str).tolist()
        self.pekerjaan_list = pd.read_csv(f"{ref_dir}/PEKERJAAN_SIM.csv")["pekerjaan"].astype(str).tolist()

    def _crop_sim_card(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.35
    ) -> tuple[np.ndarray, bool, float]:
        """Tahap 1: Deteksi area kartu_sim utuh, crop + deskew, lalu resize ke 1536x904 untuk YOLO Stage 2."""
        img_bgr = self.preprocessor.validate_image(img_bgr)
        H, W = img_bgr.shape[:2]
        preds = self.detector.predict(img_bgr, conf=conf_thresh, imgsz=960, verbose=False)[0]

        best_card = None
        best_conf = 0.0
        for box in preds.boxes:
            cls_name = self.detector.names[int(box.cls[0])]
            conf = float(box.conf[0])
            if cls_name == "kartu_sim" and conf > best_conf:
                best_conf = conf
                best_card = tuple(map(int, box.xyxy[0].tolist()))

        if best_card is None:
            normalized_card, skew_angle = self.preprocessor.process_for_yolo_stage2(
                img_bgr, target_size=(1536, 904), enable_deskew=self.enable_deskew
            )
            return normalized_card, False, skew_angle

        x1, y1, x2, y2 = best_card
        pad_x = int((x2 - x1) * 0.03)
        pad_y = int((y2 - y1) * 0.03)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(W, x2 + pad_x), min(H, y2 + pad_y)

        cropped = img_bgr[cy1:cy2, cx1:cx2]
        normalized_card, skew_angle = self.preprocessor.process_for_yolo_stage2(
            cropped, target_size=(1536, 904), enable_deskew=self.enable_deskew
        )
        return normalized_card, True, skew_angle

    def _prepare_crop(
        self,
        crop_bgr: np.ndarray,
        is_tiny: bool = False,
        mode: str = None,
        return_stages: bool = False,
    ) -> dict:
        active_mode = mode or self.preprocess_mode
        return self.preprocessor.process_roi_for_ocr(
            crop_bgr, mode=active_mode, is_tiny=is_tiny, return_stages=return_stages
        )

    def _read_crop_text(
        self, crop_bgr: np.ndarray, is_tiny: bool = False, mode: str = None
    ) -> tuple[str, float, dict]:
        prep_out = self._prepare_crop(crop_bgr, is_tiny=is_tiny, mode=mode, return_stages=False)
        prepared = prep_out["image"]
        if prepared is None or prepared.size == 0:
            return "", 0.0, prep_out["meta"]

        results = self.ocr.predict(prepared)
        texts, scores = [], []
        for res in results:
            rec_texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
            rec_scores = res.get("rec_scores", []) if isinstance(res, dict) else getattr(res, "rec_scores", [])
            for t, s in zip(rec_texts, rec_scores):
                clean_t = str(t).strip()
                if clean_t:
                    texts.append(clean_t)
                    scores.append(float(s))

        joined_text = " ".join(texts).strip()
        avg_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
        return joined_text, avg_conf, prep_out["meta"]

    def _fuzzy_match(self, raw_text: str, candidates: list[str], cutoff: float = 0.65) -> str:
        text = raw_text.upper().strip()
        if not text:
            return ""
        if text in candidates:
            return text
        matches = difflib.get_close_matches(text, candidates, n=1, cutoff=cutoff)
        return matches[0] if matches else text

    def _clean_raw(self, raw_text: str) -> str:
        """Util bersama: uppercase, rapikan spasi, buang prefix nomor urut (mis. "3. ")."""
        t = re.sub(r"\s+", " ", raw_text.upper()).strip()
        t = re.sub(r"^[1-6]\s*[\.\:\-]\s*", "", t).strip(" :.-")
        return t

    def _split_tempat_tanggal_lahir(self, raw_text: str) -> tuple[str, str]:
        """(FIX) Pecah 'tempat_lahir, tanggal-lahir' jadi 2 nilai terpisah:
        tempat_lahir (kota) dan tanggal_lahir (DD-MM-YYYY)."""
        t = self._clean_raw(raw_text)
        m = re.search(r"(\d{1,2})\s*[\-\/\.\s]\s*(\d{1,2})\s*[\-\/\.\s]\s*(\d{4})", t)
        if m:
            tanggal_lahir = f"{int(m.group(1)):02d}-{int(m.group(2)):02d}-{m.group(3)}"
            tempat_lahir = t[:m.start()]
        else:
            parts = re.split(r"[,\-]+", t, maxsplit=1)
            tempat_lahir = parts[0]
            tanggal_lahir = parts[1].strip() if len(parts) > 1 else ""
        tempat_lahir = re.sub(r"[,\-\s]+$", "", tempat_lahir).strip()
        return tempat_lahir, tanggal_lahir

    def _split_golongan_darah_jenis_kelamin(self, raw_text: str) -> tuple[str, str]:
        """(FIX) Pecah 'golongan_darah,jenis_kelamin' jadi 2 nilai terpisah:
        golongan_darah (A/B/AB/O/-) dan jenis_kelamin (PRIA/WANITA)."""
        t = self._clean_raw(raw_text)
        t_jk_norm = t.replace("1", "I").replace("0", "O")
        jk_match = re.search(r"(PRIA|WANITA)", t_jk_norm)
        if jk_match:
            jk = jk_match.group(1)
            gol_raw = t[:jk_match.start()]
        else:
            parts = re.split(r"\s*[\-\–]\s*", t, maxsplit=1)
            gol_raw = parts[0]
            jk_cand = parts[1].replace("1", "I").replace("0", "O") if len(parts) > 1 else ""
            jk = self._fuzzy_match(jk_cand, ["PRIA", "WANITA"], cutoff=0.55) if jk_cand else ""

        gol_clean = gol_raw.replace("0", "O").replace("4", "A").replace("8", "B")
        gol_letters = re.sub(r"[^ABO]", "", gol_clean)
        golongan_darah = gol_letters if gol_letters in {"A", "B", "AB", "O"} else ("-" if "-" in gol_raw else gol_letters)
        return golongan_darah, jk

    def _normalize_field(self, field_name: str, raw_text: str) -> str:
        t = re.sub(r"\s+", " ", raw_text.upper()).strip()
        t = re.sub(r"^[1-6]\s*[\.\:\-]\s*", "", t).strip(" :.-")

        if field_name == "golongan_sim":
            t = t.replace("0", "C").replace("1", "I").replace("8", "B")
            t = re.sub(r"\s+", " ", t).strip()
            t = re.sub(r"\bB\s*II\b", "B II", t)
            t = re.sub(r"\bB\s*I\b", "B I", t)
            return self._fuzzy_match(t, self.tipe_sim_list, cutoff=0.6)

        elif field_name == "no_sim":
            t_num = t.replace("O", "0").replace("I", "1").replace("B", "8")
            digits = re.sub(r"[^0-9]", "", t_num)
            if len(digits) == 14:
                return f"{digits[:4]}-{digits[4:8]}-{digits[8:]}"
            return digits if digits else t

        elif field_name == "golongan_darah,jenis_kelamin":
            t_jk_norm = t.replace("1", "I").replace("0", "O")
            jk_match = re.search(r"(PRIA|WANITA)", t_jk_norm)
            if jk_match:
                jk = jk_match.group(1)
                gol_raw = t[:jk_match.start()]
            else:
                parts = re.split(r"\s*[\-\–]\s*", t, maxsplit=1)
                gol_raw = parts[0]
                jk_cand = parts[1].replace("1", "I").replace("0", "O") if len(parts) > 1 else ""
                jk = self._fuzzy_match(jk_cand, ["PRIA", "WANITA"], cutoff=0.55) if jk_cand else ""

            gol_clean = gol_raw.replace("0", "O").replace("4", "A").replace("8", "B")
            gol_letters = re.sub(r"[^ABO]", "", gol_clean)
            gol = gol_letters if gol_letters in {"A", "B", "AB", "O"} else ("-" if "-" in gol_raw else gol_letters)
            return f"{gol} - {jk}".strip(" - ") if (gol and jk) else f"{gol}{jk}".strip()

        elif field_name == "pekerjaan":
            return self._fuzzy_match(t, self.pekerjaan_list, cutoff=0.65)

        elif field_name == "diterbitkan_oleh":
            return self._fuzzy_match(t, self.penerbit_list, cutoff=0.65)

        elif field_name == "masa_berlaku":
            m = re.search(r"(\d{2})[\-\/\.\s](\d{2})[\-\/\.\s](\d{4})", t)
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else t

        return t

    def extract(
        self,
        image_path: str,
        conf_thresh: float = 0.30,
        preprocess_mode: str = None,
        save_crop_path: str = None,
        save_vis_path: str = None,
    ) -> dict:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

        active_mode = preprocess_mode or self.preprocess_mode

        card_bgr, card_detected, skew_angle = self._crop_sim_card(img_bgr, conf_thresh=conf_thresh)
        if save_crop_path:
            cv2.imwrite(save_crop_path, card_bgr)

        H, W = card_bgr.shape[:2]
        preds = self.detector.predict(card_bgr, conf=conf_thresh, imgsz=960, verbose=False)[0]

        best_boxes = {}
        for box in preds.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.detector.names[cls_id]
            if cls_name == "kartu_sim":
                continue
            conf = float(box.conf[0])
            if cls_name not in best_boxes or conf > best_boxes[cls_name]["conf"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                best_boxes[cls_name] = {"bbox": (x1, y1, x2, y2), "conf": conf}

        if save_vis_path:
            vis = card_bgr.copy()
            for fname, info in best_boxes.items():
                bx1, by1, bx2, by2 = info["bbox"]
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 220, 0), 2)
                cv2.putText(
                    vis,
                    f"{fname.split(',')[0]} ({info['conf']:.2f})",
                    (bx1, max(15, by1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )
            cv2.imwrite(save_vis_path, vis)

        extracted_data = {}
        raw_debug = {
            "card_cropped": card_detected,
            "skew_angle_deg": skew_angle,
            "preprocess_mode": active_mode,
        }

        ordered_fields = [
            "no_sim",
            "nama_lengkap",
            "tempat_lahir, tanggal-lahir",
            "golongan_darah,jenis_kelamin",
            "alamat",
            "pekerjaan",
            "masa_berlaku",
            "diterbitkan_oleh",
            "golongan_sim",
        ]

        # (FIX) Field gabungan di-split jadi 2 key JSON terpisah, sesuai urutan field aslinya.
        SPLIT_FIELDS = {
            "tempat_lahir, tanggal-lahir": ("tempat_lahir", "tanggal_lahir"),
            "golongan_darah,jenis_kelamin": ("golongan_darah", "jenis_kelamin"),
        }

        for field in ordered_fields:
            if field not in best_boxes:
                if field in SPLIT_FIELDS:
                    for k in SPLIT_FIELDS[field]:
                        extracted_data[k] = None
                else:
                    extracted_data[field] = None
                continue

            x1, y1, x2, y2 = best_boxes[field]["bbox"]
            cx1, cy1 = max(0, x1 - 3), max(0, y1 - 3)
            cx2, cy2 = min(W, x2 + 3), min(H, y2 + 3)
            crop = card_bgr[cy1:cy2, cx1:cx2]

            is_tiny = field in {"golongan_sim"}
            raw_txt, ocr_conf, prep_meta = self._read_crop_text(
                crop, is_tiny=is_tiny, mode=active_mode
            )

            if field == "tempat_lahir, tanggal-lahir":
                tempat_lahir, tanggal_lahir = self._split_tempat_tanggal_lahir(raw_txt)
                extracted_data["tempat_lahir"] = tempat_lahir
                extracted_data["tanggal_lahir"] = tanggal_lahir
            elif field == "golongan_darah,jenis_kelamin":
                golongan_darah, jenis_kelamin = self._split_golongan_darah_jenis_kelamin(raw_txt)
                extracted_data["golongan_darah"] = golongan_darah
                extracted_data["jenis_kelamin"] = jenis_kelamin
            else:
                extracted_data[field] = self._normalize_field(field, raw_txt)

            raw_debug[field] = {
                "raw_ocr": raw_txt,
                "yolo_conf": round(best_boxes[field]["conf"], 3),
                "ocr_conf": ocr_conf,
                "preprocessing": prep_meta,
            }

        return {"data": extracted_data, "debug": raw_debug}


if __name__ == "__main__":
    img_arg = sys.argv[1] if len(sys.argv) > 1 else "sim_test_image.jpg"
    here = os.path.dirname(os.path.abspath(__file__))
    pipeline = HybridSIMOcrPipeline(
        yolo_weights_path=os.path.join(here, "best_sim_yolo26n.pt"),
        ref_dir=os.path.join(here, "ref_sim_csv"),
        preprocess_mode="adaptive_ocr_enhanced",
        enable_deskew=True,
    )
    output = pipeline.extract(img_arg)
    print(json.dumps(output["data"], indent=2, ensure_ascii=False))
