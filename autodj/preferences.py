"""用户的衔接偏好与针对特定歌单的录音反馈。"""

import json
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

FEEDBACK = Path(__file__).resolve().parent.parent / "data/listening-feedback.json"
_ENABLED = ContextVar('autodj_feedback_enabled', default=True)


@contextmanager
def preference_scope(enabled: bool):
    """可显式关闭曲对偏好做迁移验证,退出后恢复,不修改反馈文件。"""
    token = _ENABLED.set(enabled)
    try:
        yield
    finally:
        _ENABLED.reset(token)


def clean_name(name: str) -> str:
    return name.replace("[DLBunny.com][bilibili]", "").strip()


def preferences_enabled() -> bool:
    return _ENABLED.get()


@lru_cache(maxsize=1)
def rejected_pairs() -> frozenset[frozenset[str]]:
    if not FEEDBACK.exists():
        return frozenset()
    meta = json.loads(FEEDBACK.read_text(encoding="utf-8"))
    rejected = set()
    for session in meta['sessions']:
        for row in session.get('observations', []):
            pair = frozenset((clean_name(row['from']), clean_name(row['to'])))
            if 'pair_mismatch' in row['issues']:
                rejected.add(pair)
            elif row.get('verdict') == 'accepted':
                # 只有明确认可才能推翻曲对否决。单独的电平等反馈不改变配对偏好。
                rejected.discard(pair)
    return frozenset(rejected)


def pair_rejected(a: str, b: str) -> bool:
    return _ENABLED.get() and frozenset((clean_name(a), clean_name(b))) in rejected_pairs()


@lru_cache(maxsize=1)
def accepted_pairs() -> frozenset[tuple[str, str]]:
    """用户明确 👍 认可且未被后续 👎 撤回的定向衔接曲对 `(from, to)`。"""
    if not FEEDBACK.exists():
        return frozenset()
    meta = json.loads(FEEDBACK.read_text(encoding="utf-8"))
    accepted: set[tuple[str, str]] = set()
    for session in meta['sessions']:
        for row in session.get('observations', []):
            fr, to = clean_name(row['from']), clean_name(row['to'])
            if 'pair_mismatch' in row.get('issues', ()):
                accepted.discard((fr, to))
                accepted.discard((to, fr))
            elif row.get('verdict') == 'accepted':
                accepted.add((fr, to))
    return frozenset(accepted)


def pair_accepted(a: str, b: str) -> bool:
    return _ENABLED.get() and (clean_name(a), clean_name(b)) in accepted_pairs()


def set_preferences(tracks) -> tuple[set[int], set[int]]:
    """按原下标返回本场点名排除与认可曲对成员。旧反馈没有指纹时按原曲名匹配。"""
    excluded, protected = set(), set()
    if not _ENABLED.get() or not FEEDBACK.exists():
        return excluded, protected
    sessions = json.loads(FEEDBACK.read_text(encoding='utf-8'))['sessions']
    ids = [getattr(t, 'pcm_sha256', None) for t in tracks]
    batch = set(ids) - {None}
    names = [clean_name(t.name) for t in tracks]
    latest, choices = {}, {}
    for session in sessions:
        for row in session.get('observations', []):
            latest[clean_name(row['from']), clean_name(row['to'])] = row
        group = set(session.get('set_recordings', []))
        # 至少一半录音一致（交并比），换一批素材后不沿用本场的取舍。
        if group and 2 * len(group & batch) >= len(group | batch):
            for row in session.get('track_observations', []):
                choices[row['pcm_sha256']] = 'set_mismatch' in row['issues']
    excluded.update(i for i, key in enumerate(ids) if choices.get(key))
    for pair, row in latest.items():
        if row.get('verdict') != 'accepted' or pair_rejected(*pair):
            continue
        fingerprints = row.get('render_recipe', {}).get('pcm_sha256')
        keys, available = (fingerprints, ids) if fingerprints else (pair, names)
        if all(k in available for k in keys):
            protected.update(i for i, k in enumerate(available) if k in keys)
    return excluded, protected - excluded


def _latest_observation(a: str, b: str) -> dict:
    if not _ENABLED.get() or not FEEDBACK.exists():
        return {}
    meta = json.loads(FEEDBACK.read_text(encoding="utf-8"))
    for session in reversed(meta["sessions"]):
        for row in reversed(session["observations"]):
            if clean_name(row["from"]) == clean_name(a) and clean_name(row["to"]) == clean_name(b):
                return row
    return {}


def reported_issues(a: str, b: str) -> frozenset[str]:
    """这一方向最近一次的试听问题。认可的过渡不继承旧版负面反馈。"""
    return frozenset(_latest_observation(a, b).get('issues', ()))


def latest_verdict(a: str, b: str) -> str | None:
    """这一方向最近一次试听结论（如 'accepted'），无记录或关闭偏好时为 None。"""
    return _latest_observation(a, b).get('verdict')


def cadence_drop_reported(a, b, plan) -> bool:
    """局部口条反馈只用于听过的录音和交接位置。保留伴奏不等于认可整段。"""
    row = _latest_observation(a.name, b.name)
    return ('vocal_cadence_drop' in row.get('issues', ())
            and 'backing' in row.get('keep', ()) and row.get('verdict') != 'accepted'
            and row.get('pcm_sha256') == [a.pcm_sha256, b.pcm_sha256]
            and all(k in row and abs(plan[k] - row[k]) <= 1e-6 for k in ('t_exit', 'b_start')))


def accepted_recipe(a: str, b: str, a_clip, b_clip, a_floor: float, *,
                    recordings: tuple[str | None, str | None] | None = None) -> dict | None:
    """沿用最近认可的同向、同片段配方。规划和重放还要核对录音指纹。"""
    if not _ENABLED.get() or not FEEDBACK.exists():
        return None
    meta = json.loads(FEEDBACK.read_text(encoding="utf-8"))
    for session in reversed(meta["sessions"]):
        for row in reversed(session["observations"]):
            if clean_name(row["from"]) != clean_name(a) or clean_name(row["to"]) != clean_name(b):
                continue
            recipe = row.get("render_recipe") if row.get("verdict") == "accepted" else None
            if recipe is None:
                return None
            fingerprints = recipe.get('pcm_sha256')
            if fingerprints and recordings is not None and tuple(fingerprints) != recordings:
                return None
            for clip, key in ((a_clip, "a_clip"), (b_clip, "b_clip")):
                if any(abs(x-y) > 1e-6 for x, y in zip((clip.start, clip.end), recipe[key])):
                    return None
            plan = recipe["plan"]
            if plan["ramp_at"] < a_floor - 1e-6:
                return None
            result = deepcopy(plan)
            if recipe.get('tempo_mode') == 'continuous':
                # 认可的是连续变速的成品，不能回到旧版的分段变速器。
                result['continuous_recipe'] = True
            return result
    return None
