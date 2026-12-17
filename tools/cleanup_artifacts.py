"""合并历史母带并清理明确的临时产物；默认只列清单，--apply 执行。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
import soundfile as sf


ENVIRONMENTS = ('.cache/v64/asr', '.cache/v64/lib', '.cache/v64/model')
WORK_DIRS = ('out/v66_review/work', 'out/v68_review/work')
HOLDOUT_ARCHIVES = ('mix', 'bridge', 'holdout')


def size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum((Path(parent)/name).stat().st_size
               for parent, dirs, files in os.walk(path, followlinks=False)
               for name in files if not (Path(parent)/name).is_symlink())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def candidates(root: Path) -> list[dict]:
    rows = []

    def add(path, reason, archive=None):
        if path.is_symlink() or not path.exists():
            return
        rel = path.relative_to(root).as_posix()
        if not path.resolve().is_relative_to(root.resolve()):
            return
        row = dict(path=rel, reason=reason, bytes=size(path),
                   mtime_ns=path.stat().st_mtime_ns, status='planned')
        if archive is not None:
            row['archive'] = archive.relative_to(root).as_posix()
        rows.append(row)

    for wav in sorted((root/'out').glob('*.wav')):
        version = re.fullmatch(r'playlist_v(\d+)(?:_.*)?', wav.stem)
        old = version is not None and int(version[1]) < 69
        if not old and wav.stem not in ('phase3_transfer_before', 'phase3_transfer_new'):
            continue
        archive = wav.with_suffix('.flac')
        if archive.is_file() and not archive.is_symlink():
            add(wav, '历史母带合并为逐样本一致的 FLAC', archive)
    for name in HOLDOUT_ARCHIVES:
        wav = root/'out/hiphop_holdout'/f'{name}.wav'
        archive = wav.with_suffix('.flac')
        if archive.is_file() and not archive.is_symlink():
            add(wav, '独立曲库旧母带合并为 FLAC；素材和当前 pulse 保留', archive)
    for directory in WORK_DIRS:
        for path in sorted((root/directory).rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.wav', '.flac', '.mp3'):
                add(path, '已结束的中间渲染；保留脚本、计划和检查记录')
    for directory in ENVIRONMENTS:
        path = root/directory
        if path.is_dir():
            add(path, '旧转写环境或模型；保留转写 JSON 和主运行环境')
    return rows


def identical(wav: Path, archive: Path) -> bool:
    with sf.SoundFile(wav) as a, sf.SoundFile(archive) as b:
        if ((len(a), a.samplerate, a.channels, a.subtype)
                != (len(b), b.samplerate, b.channels, b.subtype)):
            return False
        while a.tell() < len(a):
            x = a.read(10*a.samplerate, dtype='int16', always_2d=True)
            y = b.read(len(x), dtype='int16', always_2d=True)
            if not np.array_equal(x, y):
                return False
    return True


def archive_exact(wav: Path, archive: Path) -> bool:
    """原 WAV 是历史母带。旧编码若曾有舍入差，重新无损归档再删除 WAV。"""
    if sf.info(wav).subtype != 'PCM_16':
        raise ValueError(f'历史母带不是 16 位，保留人工复核: {wav}')
    if identical(wav, archive):
        return False
    temp = archive.with_name(archive.name+'.cleanup.tmp')
    if temp.exists():
        raise FileExistsError(temp)
    try:
        with sf.SoundFile(wav) as source, sf.SoundFile(
                temp, mode='w', samplerate=source.samplerate, channels=source.channels,
                format='FLAC', subtype='PCM_16') as dest:
            while source.tell() < len(source):
                dest.write(source.read(10*source.samplerate, dtype='int16', always_2d=True))
        if not identical(wav, temp):
            raise ValueError(f'无损归档核对失败: {wav}')
        temp.replace(archive)
    finally:
        if temp.exists():
            temp.unlink()
    return True


def apply(root: Path, plan: dict, journal: Path):
    # 清单重建后核对路径与大小，禁止把修改过的清单用作任意删除指令。
    expected = {row['path']: row for row in candidates(root)}
    for row in plan['targets']:
        if row['path'] not in expected or any(row.get(k) != expected[row['path']].get(k)
                                             for k in ('bytes', 'mtime_ns', 'archive')):
            raise ValueError(f"清理目标已经改变: {row['path']}")
    plan['free_before'] = shutil.disk_usage(root).free
    for row in plan['targets']:
        path = root/row['path']
        if path.is_file():
            row['sha256'] = digest(path)
        if row.get('archive'):
            archive = root/row['archive']
            row['archive_sha256_before'] = digest(archive)
            row['archive_reencoded'] = archive_exact(path, archive)
            row['archive_sha256'] = digest(archive)
            row['pcm_identical'] = True
        row['status'] = 'verified'
        journal.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        row['status'] = 'deleted'
        journal.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
        print(f"清理 {row['path']} ({row['bytes']/2**20:.1f} MiB)", flush=True)
    plan['free_after'] = shutil.disk_usage(root).free
    plan['removed_bytes'] = sum(r['bytes'] for r in plan['targets'] if r['status']=='deleted')
    journal.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--manifest', type=Path, required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = candidates(root)
    plan = dict(created=datetime.now(timezone.utc).isoformat(), root=str(root), targets=rows,
                planned_bytes=sum(row['bytes'] for row in rows))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if args.manifest.exists():
        raise FileExistsError(f'请另存清单: {args.manifest}')
    args.manifest.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
    print(f"{len(rows)} 项，共 {plan['planned_bytes']/2**30:.2f} GiB", flush=True)
    if args.apply:
        apply(root, plan, args.manifest)
        print(f"可用空间 {plan['free_after']/2**30:.2f} GiB", flush=True)


if __name__ == '__main__':
    main()
