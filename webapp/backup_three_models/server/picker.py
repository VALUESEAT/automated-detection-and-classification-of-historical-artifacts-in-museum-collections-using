"""Photo tray: the photos the page shows in its scrollable picker, so a photo can be tested without uploading it.

Only "My photos" is shown: the photos you chose, one tab per collection, from
<project>/webapp/picker_photos/Edata, /Tdata and /Pdata. Add or remove photos there and reload the page.
The same file is used by the backup app (backup_three_models/server/picker.py is a copy).
"""
import io, os, re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
THUMB = (280, 210)        # twice the tile size, so thumbnails stay sharp on high-density screens
LABEL = {'Edata': 'Egyptian artifacts', 'Tdata': 'Turkish artifacts', 'Pdata': 'Paintings'}
ORDER = ['Edata', 'Tdata', 'Pdata']


def make_router(root: Path, folder: dict) -> APIRouter:
    router = APIRouter()
    mine = root / 'webapp' / 'picker_photos'
    thumbs = {}

    def group_dir(g):
        if g in ORDER and g in folder:
            return mine / g
        raise HTTPException(404, 'Unknown photo group.')

    def photos(g):
        d = group_dir(g)
        if not d.exists():
            return []
        seen, out = set(), []
        for f in sorted(os.listdir(d), key=str.lower):
            if not f.lower().endswith(IMAGE_EXTS):
                continue
            # Roboflow can export one source photo several times (name.rf.<hash>.jpg); show it once.
            key = re.sub(r'\.rf\.[0-9a-f]+(?=\.\w+$)', '', f)
            if key not in seen:
                seen.add(key); out.append(f)
        return out

    def photo_path(g, name):
        if '/' in name or '\\' in name or '..' in name or name not in photos(g):
            raise HTTPException(404, 'Photo not found.')
        return group_dir(g) / name

    @router.get('/api/picker')
    def picker():
        return {'groups': [{'id': g, 'label': LABEL[g], 'photos': photos(g), 'folder': str(mine / g)}
                           for g in ORDER if g in folder]}

    @router.get('/api/picker/{group}/{name}')
    def picker_photo(group: str, name: str, thumb: bool = False):
        path = photo_path(group, name)
        if not thumb:
            return FileResponse(path)
        key = (group, name, path.stat().st_mtime)
        if key not in thumbs:
            im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
            im = ImageOps.fit(im, THUMB, Image.LANCZOS)   # crop to the tile's shape
            buf = io.BytesIO(); im.save(buf, 'JPEG', quality=82)
            thumbs[key] = buf.getvalue()
        return Response(thumbs[key], media_type='image/jpeg', headers={'Cache-Control': 'max-age=3600'})

    return router
