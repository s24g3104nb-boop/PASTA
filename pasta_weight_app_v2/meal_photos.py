"""料理の写真を検査し、日記専用のフォルダーに保存する。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
from uuid import uuid4
from PIL import Image, UnidentifiedImageError
from pasta_vision import image_to_rgb

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class MealPhotoInputError(ValueError):
    """写真の選び直しに使える、利用者向けのメッセージ。"""


@dataclass(frozen=True)
class PreparedMealPhoto:
    content: bytes
    sha256: str
    width: int
    height: int


def prepare_photo(upload) -> PreparedMealPhoto:
    """撮影場所などのEXIF情報が残らないよう、検査後の画像をPNGに変換する。"""
    if isinstance(upload, (bytes, bytearray)):
        payload = bytes(upload)
    elif hasattr(upload, 'getvalue'):
        payload = upload.getvalue()
    elif isinstance(upload, Image.Image):
        buffer = BytesIO()
        upload.save(buffer, 'PNG')
        payload = buffer.getvalue()
    else:
        raise MealPhotoInputError('JPEG・PNG・WebPの写真を選び直してください。')
    if not payload:
        raise MealPhotoInputError('写真が空です。別の写真を選んでください。')
    if len(payload) > MAX_UPLOAD_BYTES:
        raise MealPhotoInputError('写真のサイズを25 MB以下にするか、別の写真を選んでください。')
    try:
        with Image.open(BytesIO(payload)) as probe:
            if probe.format not in ('JPEG', 'PNG', 'WEBP'):
                raise MealPhotoInputError('JPEG・PNG・WebPの写真を選び直してください。')
            if probe.width * probe.height > 25_000_000:
                raise MealPhotoInputError('写真を2,500万画素以下に縮小するか、別の写真を選んでください。')
            probe.verify()
        rgb = image_to_rgb(BytesIO(payload), max_side=1600)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise MealPhotoInputError('写真を読み込めませんでした。別のJPEG・PNG・WebPの写真を選んでください。') from exc
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, 'PNG')
    content = buffer.getvalue()
    return PreparedMealPhoto(content, hashlib.sha256(content).hexdigest(), rgb.shape[1], rgb.shape[0])


def photo_path(key: str, db_path) -> Path:
    if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{32}\.png', key):
        raise ValueError('写真の保存情報を確認できません。')
    root = Path(db_path).parent / 'meal_photos'
    target = root / key
    if target.resolve().parent != root.resolve() or target.is_symlink():
        raise ValueError('写真の保存情報を確認できません。')
    return target


def persist_photo(prepared: PreparedMealPhoto, db_path) -> str:
    """写真は新規作成のみ。書き込み途中のファイルはここで、DB保存失敗時の写真は呼び出し元で削除する。"""
    key = uuid4().hex + '.png'
    target = photo_path(key, db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open('xb') as stream:
            stream.write(prepared.content)
            stream.flush()
        return key
    except Exception:
        target.unlink(missing_ok=True)
        raise
