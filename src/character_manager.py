import base64
import collections
import io
import json
import os
import time
import uuid
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from config import OUTPUTS_DIR, ensure_dirs

CHARACTERS_DIR = os.path.join(os.path.dirname(OUTPUTS_DIR), "characters")
META_PATH = os.path.join(CHARACTERS_DIR, "characters.json")


def ensure_characters_dir() -> None:
    ensure_dirs()
    os.makedirs(CHARACTERS_DIR, exist_ok=True)


def _decode_data_url(data_url: str) -> bytes:
    raw = data_url.split(",", 1)[-1] if "," in data_url else data_url
    return base64.b64decode(raw)


def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _load_meta() -> list[dict]:
    ensure_characters_dir()
    if not os.path.isfile(META_PATH):
        return []
    try:
        with open(META_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_meta(items: list[dict]) -> None:
    ensure_characters_dir()
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def auto_cutout_character(
    image_data_url: str,
    tolerance: int = 38,
    subject_box: list | None = None,
) -> Image.Image:
    """
    キャラ画像から背景を自動透過した RGBA 画像を返す。
    ・すでに透過チャンネルを持つ PNG の場合はそのまま活用
    ・通常画像の場合は、外周からの色類似フラッドフィル＋エッジぼかしで背景を除去
    ・subject_box ([x1,y1,x2,y2] 0〜1000) がある場合は外側の不要背景も安全に落とす
    """
    raw_bytes = _decode_data_url(image_data_url)
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    w, h = img.size

    # すでに十分な透過領域がある場合はそのまま返す
    alpha_band = img.getchannel("A")
    alpha_hist = alpha_band.histogram()
    transparent_ratio = sum(alpha_hist[:200]) / float(max(1, w * h))
    if transparent_ratio >= 0.05:
        return img

    # 処理高速化のため長辺1280px超は作業用サイズへ縮小
    work_img = img
    scale = 1.0
    if max(w, h) > 1280:
        scale = 1280.0 / float(max(w, h))
        work_img = img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.LANCZOS)

    ww, wh = work_img.size
    rgb = work_img.convert("RGB")
    px = rgb.load()

    # 外周のピクセルをサンプリングして背景の代表色クラスタを複数取得
    border_samples = []
    step_x = max(1, ww // 40)
    step_y = max(1, wh // 40)
    for x in range(0, ww, step_x):
        border_samples.append(px[x, 0])
        border_samples.append(px[x, wh - 1])
    for y in range(0, wh, step_y):
        border_samples.append(px[0, y])
        border_samples.append(px[ww - 1, y])

    # 色差チェック用しきい値（二乗距離）
    tol = max(10, min(110, int(tolerance)))
    tol_sq = (tol * tol) * 3
    neighbor_tol_sq = (max(8, int(tol * 0.55)) ** 2) * 3

    # 代表色を最大8色にまとめる
    bg_palette = []
    for c in border_samples:
        if not any(
            (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2 < (24 * 24 * 3)
            for p in bg_palette
        ):
            bg_palette.append(c)
            if len(bg_palette) >= 8:
                break

    def is_bg_like(c1: tuple[int, int, int], c_prev: tuple[int, int, int]) -> bool:
        # 隣接ピクセルと滑らかに繋がっているか、外周の代表背景色に近いか
        d_prev = (c1[0] - c_prev[0]) ** 2 + (c1[1] - c_prev[1]) ** 2 + (c1[2] - c_prev[2]) ** 2
        if d_prev <= neighbor_tol_sq:
            for p in bg_palette:
                dp = (c1[0] - p[0]) ** 2 + (c1[1] - p[1]) ** 2 + (c1[2] - p[2]) ** 2
                if dp <= tol_sq * 1.45:
                    return True
        for p in bg_palette:
            dp = (c1[0] - p[0]) ** 2 + (c1[1] - p[1]) ** 2 + (c1[2] - p[2]) ** 2
            if dp <= tol_sq:
                return True
        return False

    # 外周4辺からBFSフラッドフィルで背景マスクを作成
    bg_mask = bytearray(ww * wh)
    q = collections.deque()

    for x in range(ww):
        bg_mask[x] = 1
        q.append((x, 0))
        bg_mask[(wh - 1) * ww + x] = 1
        q.append((x, wh - 1))
    for y in range(1, wh - 1):
        bg_mask[y * ww] = 1
        q.append((0, y))
        bg_mask[y * ww + (ww - 1)] = 1
        q.append((ww - 1, y))

    while q:
        cx, cy = q.popleft()
        c_curr = px[cx, cy]
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < ww and 0 <= ny < wh:
                idx = ny * ww + nx
                if bg_mask[idx] == 0:
                    if is_bg_like(px[nx, ny], c_curr):
                        bg_mask[idx] = 1
                        q.append((nx, ny))

    # 前景アルファ（255=キャラ, 0=背景）を作成
    fg_bytes = bytes(0 if b else 255 for b in bg_mask)
    fg_alpha = Image.frombytes("L", (ww, wh), fg_bytes)

    # Visionで人物枠が渡された場合は、枠外を大きく超えるゴミ領域を緩やかに削る
    if subject_box and len(subject_box) >= 4:
        try:
            x1, y1, x2, y2 = [float(v) for v in subject_box[:4]]
            if max(x1, y1, x2, y2) <= 1.0:
                x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
            pad = 45.0
            bx1 = int(max(0, min(ww, (min(x1, x2) - pad) / 1000.0 * ww)))
            by1 = int(max(0, min(wh, (min(y1, y2) - pad) / 1000.0 * wh)))
            bx2 = int(max(0, min(ww, (max(x1, x2) + pad) / 1000.0 * ww)))
            by2 = int(max(0, min(wh, (max(y1, y2) + pad) / 1000.0 * wh)))
            box_mask = Image.new("L", (ww, wh), 0)
            ImageDraw.Draw(box_mask).rectangle([bx1, by1, bx2, by2], fill=255)
            box_mask = box_mask.filter(ImageFilter.GaussianBlur(radius=8))
            fg_alpha = ImageChops.darker(fg_alpha, box_mask)
        except Exception:
            pass

    # 抜きすぎ防止（前景が8%未満しか残らなかったら外周フェザーのみにフォールバック）
    fg_pixels = sum(fg_alpha.histogram()[128:])
    if fg_pixels < int(ww * wh * 0.08):
        fg_alpha = Image.new("L", (ww, wh), 255)

    # ギザギザを抑える軽いエッジ収縮＋ぼかし
    fg_alpha = fg_alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(radius=1.5))

    if scale < 1.0:
        fg_alpha = fg_alpha.resize((w, h), Image.LANCZOS)

    out = img.copy()
    out.putalpha(fg_alpha)
    return out


def list_characters(include_images: bool = True) -> list[dict]:
    items = _load_meta()
    result = []
    for item in items:
        entry = dict(item)
        img_path = os.path.join(CHARACTERS_DIR, item.get("image_file", ""))
        thumb_path = os.path.join(CHARACTERS_DIR, item.get("thumb_file", ""))
        entry["exists"] = os.path.isfile(img_path)
        if include_images:
            if os.path.isfile(thumb_path):
                try:
                    with open(thumb_path, "rb") as f:
                        entry["thumb_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                except Exception:
                    entry["thumb_data_url"] = ""
            elif os.path.isfile(img_path):
                try:
                    with open(img_path, "rb") as f:
                        entry["thumb_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                except Exception:
                    entry["thumb_data_url"] = ""
            else:
                entry["thumb_data_url"] = ""
        result.append(entry)
    return result


def get_character_by_id(char_id: str, include_full_image: bool = False) -> dict | None:
    for item in _load_meta():
        if item.get("id") == char_id:
            entry = dict(item)
            if include_full_image:
                img_path = os.path.join(CHARACTERS_DIR, item.get("image_file", ""))
                if os.path.isfile(img_path):
                    with open(img_path, "rb") as f:
                        entry["image_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                cut_path = os.path.join(CHARACTERS_DIR, item.get("cutout_file", ""))
                if os.path.isfile(cut_path):
                    with open(cut_path, "rb") as f:
                        entry["cutout_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
            return entry
    return None


def save_character(
    name: str,
    image_data_url: str,
    prompt_tags: str,
    summary_ja: str = "",
    cutout_tolerance: int = 38,
    char_id: str = "",
) -> dict:
    ensure_characters_dir()
    items = _load_meta()

    cid = (char_id or "").strip() or f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    img_file = f"{cid}.png"
    cut_file = f"{cid}_cutout.png"
    thumb_file = f"{cid}_thumb.png"

    raw_bytes = _decode_data_url(image_data_url)
    orig = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    orig.save(os.path.join(CHARACTERS_DIR, img_file), format="PNG")

    cutout = auto_cutout_character(image_data_url, tolerance=cutout_tolerance)
    cutout.save(os.path.join(CHARACTERS_DIR, cut_file), format="PNG")

    thumb = orig.copy()
    thumb.thumbnail((256, 256), Image.LANCZOS)
    thumb.save(os.path.join(CHARACTERS_DIR, thumb_file), format="PNG")

    record = {
        "id": cid,
        "name": (name or "マイキャラ").strip(),
        "prompt_tags": (prompt_tags or "").strip(),
        "summary_ja": (summary_ja or "").strip(),
        "image_file": img_file,
        "cutout_file": cut_file,
        "thumb_file": thumb_file,
        "created_at": int(time.time()),
    }

    updated = False
    for i, it in enumerate(items):
        if it.get("id") == cid:
            items[i] = record
            updated = True
            break
    if not updated:
        items.insert(0, record)

    _save_meta(items)
    record["thumb_data_url"] = _pil_to_data_url(thumb, "PNG")
    record["cutout_data_url"] = _pil_to_data_url(cutout, "PNG")
    return record


def update_character_meta(char_id: str, name: str, prompt_tags: str, summary_ja: str = "") -> dict | None:
    items = _load_meta()
    for i, it in enumerate(items):
        if it.get("id") == char_id:
            it["name"] = (name or it.get("name") or "マイキャラ").strip()
            it["prompt_tags"] = (prompt_tags or "").strip()
            it["summary_ja"] = (summary_ja or "").strip()
            items[i] = it
            _save_meta(items)
            return dict(it)
    return None


def delete_character(char_id: str) -> bool:
    items = _load_meta()
    target = None
    kept = []
    for it in items:
        if it.get("id") == char_id:
            target = it
        else:
            kept.append(it)
    if not target:
        return False

    for key in ("image_file", "cutout_file", "thumb_file"):
        fname = target.get(key, "")
        if fname:
            fpath = os.path.join(CHARACTERS_DIR, fname)
            try:
                if os.path.isfile(fpath):
                    os.remove(fpath)
            except Exception:
                pass
    _save_meta(kept)
    return True


def regenerate_cutout_data_url(image_data_url: str, tolerance: int = 38) -> str:
    cutout = auto_cutout_character(image_data_url, tolerance=tolerance)
    return _pil_to_data_url(cutout, "PNG")


def compose_character_on_background(
    bg_data_url: str,
    char_cutout_data_url: str,
    x_ratio: float = 0.5,
    y_ratio: float = 0.55,
    scale_ratio: float = 0.65,
    flip_h: bool = False,
    add_drop_shadow: bool = True,
) -> dict:
    """
    背景写真に透過キャラ画像を配置し、以下をまとめて返す：
      - composite_data_url : 合成済みの PNG (Data URL)
      - blend_mask_data_url : キャラ周辺＋境界を馴染ませるための白黒マスク (Data URL)
      - char_only_mask_data_url : キャラ領域＋少しの余白マスク（別ポーズ再描画用）
      - width, height : 合成画像のサイズ
    """
    bg = Image.open(io.BytesIO(_decode_data_url(bg_data_url))).convert("RGBA")
    ch = Image.open(io.BytesIO(_decode_data_url(char_cutout_data_url))).convert("RGBA")

    # 余白の透明部分をトリミングして扱いやすくする
    bbox = ch.getbbox()
    if bbox:
        ch = ch.crop(bbox)
    if flip_h:
        ch = ch.transpose(Image.FLIP_LEFT_RIGHT)

    bw, bh = bg.size
    cw, ch_h = ch.size
    target_h = max(64, int(bh * max(0.1, min(1.8, float(scale_ratio)))))
    target_w = max(64, int(round(cw * (target_h / float(max(1, ch_h))))))
    ch_resized = ch.resize((target_w, target_h), Image.LANCZOS)

    paste_x = int(round(bw * float(x_ratio) - target_w / 2.0))
    paste_y = int(round(bh * float(y_ratio) - target_h / 2.0))

    canvas = bg.copy()
    ch_alpha = ch_resized.getchannel("A")

    # 足元・背面の自然な影をうっすら敷く
    if add_drop_shadow:
        shadow_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        shadow_alpha = ch_alpha.point(lambda p: int(p * 0.28))
        shadow_rgba = Image.new("RGBA", (target_w, target_h), (12, 16, 24, 255))
        shadow_rgba.putalpha(shadow_alpha)
        off_x = max(4, int(target_w * 0.025))
        off_y = max(4, int(target_h * 0.02))
        shadow_layer.paste(shadow_rgba, (paste_x + off_x, paste_y + off_y), shadow_rgba)
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(6, int(min(bw, bh) * 0.012))))
        canvas = Image.alpha_composite(canvas, shadow_layer)

    fg_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    fg_layer.paste(ch_resized, (paste_x, paste_y), ch_resized)
    composed = Image.alpha_composite(canvas, fg_layer).convert("RGB")

    # キャラ全体の配置マスク（境界馴染ませ＆再描画のベース）
    full_alpha = fg_layer.getchannel("A")
    expand_k = max(9, (int(min(bw, bh) * 0.02) | 1))
    expanded_mask = full_alpha.filter(ImageFilter.MaxFilter(min(31, expand_k)))
    blend_mask = expanded_mask.filter(ImageFilter.GaussianBlur(radius=max(6, int(min(bw, bh) * 0.01))))

    return {
        "composite_data_url": _pil_to_data_url(composed, "PNG"),
        "blend_mask_data_url": _pil_to_data_url(blend_mask, "PNG"),
        "width": bw,
        "height": bh,
    }
