"""中英文 ASR 断句的保守规则。只推断相邻片段的依存关系，不补字、不跨录音。"""
from __future__ import annotations

import re
from typing import NamedTuple

_HAN = re.compile(r'[一-鿿]')
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)*|[一-鿿]")
_FILLERS = set('uh uhh um umm ah ahh oh ohh ooh yeah yea ya ay ayy yo hey hmm mm mhm woah whoa'.split())
_FILLERS.update('啊哦喔呀诶唉嗯哎啦呜嗨哈哼噢')
_NOISE = re.compile(
    r'^(?:感谢观看|感謝觀看|謝謝收看|谢谢收看|字幕[组組]|请订阅|請訂閱|[\[(（【])'
    r'|^(?:thank you(?: for watching)?|thanks for watching|subtitles by)\W*$')
_DEPENDENT = re.compile(
    r'^(?:(?:and|but|or|then|which|whose|whom|than|so that|that is why|to the|of the)\b'
    r'|所以|于是|於是|然后|然後|却又|卻又|但是|可是|而且|并且|並且|才会|才會|才让|才讓|就能|也就|的话|的話)')
_UNFINISHED = re.compile(
    r"(?:\b(?:a|an|the|my|your|our|their|his|its|and|but|or|if|when|because|although|that|"
    r"to|of|for|with|from|into|about|until|like|would|could|should|will|can|wanna|gonna|is|are|was|were|i'm|you're)"
    r'|如果|因为|因為|虽然|雖然|但是|所以|只要|即使|除非|为了|為了|還是|还是|可是|'
    r'想要|想把|想让|想讓|正在|已经|已經|或者|而且|一个|一個|那些|这个|這個|[把被和跟让讓将將])$')
_CONDITION = re.compile(
    r'^(?:(?:if|when|because|although|unless|even if|as soon as)\b'
    r'|如果|假如|只要|因为|因為|虽然|雖然|即使|除非|要是)')
_MAIN = re.compile(r'[,，、;；].+|那么|那麼|所以|但是')


def _plain(text: str) -> str:
    return text.strip().lower().replace('’', "'").replace('...', '…').strip('“”" ').rstrip('。.!！?？ ')


def _open_end(line: str) -> bool:
    condition = _CONDITION.match(line)
    missing_main = condition and not _MAIN.search(line)
    # “因为下周就要出发”的“就”修饰时间，不能当成条件句的后半句。
    if missing_main and line.startswith(('如果', '假如', '只要', '要是')):
        missing_main = not re.search(r'就.+', line)
    return (line.endswith((',', '，', '、', '…', '-', '—', ':', '：'))
            or bool(_UNFINISHED.search(line))
            or bool(missing_main))


def _content(line: str) -> bool:
    if not line or _NOISE.search(line):
        return False
    words = _TOKEN.findall(line)
    core = [w for w in words if w not in _FILLERS]
    if len(set(core)) < 2 or not any(w.isalpha() for w in core):
        return False
    if re.fullmatch(r'(.{1,8})\1{2,}', ''.join(words)):
        return False
    if _HAN.search(line):
        # 汉字没有强制分词空格。连续重复同一短语是 Whisper 常见的循环误识别。
        return len(core) >= 4
    return len(line) >= 6 and len(core) >= 2


def standalone(text: str) -> bool:
    line = _plain(text)
    return _content(line) and not _DEPENDENT.match(line) and not _open_end(line)


def confident(seg: dict) -> bool:
    # 保留 Auto-Tune 唱腔中静音概率偏高、但词置信度可靠的录音。
    nsp = float(seg.get('no_speech_prob', 0.))
    lp = float(seg.get('avg_logprob', 0.))
    return (nsp <= .92 and (nsp <= .70 or lp >= -.75) and lp >= -1.15
            and seg.get('compression_ratio', 1.) <= 2.45)


class Span(NamedTuple):
    first: int
    last: int
    entry: bool = True
    exit: bool = True


def sentence_spans(segments: list[dict]):
    """返回闭合句的首尾下标。连读只允许相邻且可信的片段，内部边界两侧都不选。"""
    lines = [_plain(s.get('text', '')) for s in segments]
    i = 0
    while i < len(lines):
        first = i
        line = lines[i]
        usable = confident(segments[i]) and not _DEPENDENT.match(line) and not _NOISE.search(line)
        while i + 1 < len(lines):
            following = lines[i+1]
            gap = segments[i+1]['start'] - segments[i]['end']
            if not -.08 <= gap <= .65:
                break
            stop = segments[i].get('text', '').strip().endswith(('.', '!', '?', '。', '！', '？'))
            if not _open_end(line) and (stop or not _DEPENDENT.match(following)):
                break
            # 把整组视为一个候选。中间缺少可信字词时，不能跳过它去拼下一句。
            i += 1
            usable = (usable and i - first <= 2 and confident(segments[i])
                      and any(w not in _FILLERS for w in _TOKEN.findall(following))
                      and not _NOISE.search(following)
                      and segments[i]['end'] - segments[first]['start'] <= 10.)
            if usable:
                # 连接符只用于分析，原转写不改写。
                line += (',' if _CONDITION.match(line) else ' ') + following
            else:
                line = following
        if usable and standalone(line):
            yield Span(first, i)
        elif first == i and confident(segments[i]) and not _NOISE.search(line):
            # 一段转写里可能已经有几句话。首句完整、末句悬空时仍可进，
            # 反过来只可退。没有内部词时刻，不能在标点处猜一个切点。
            parts = re.split(r'[。！？!?]+|[.] +', line)
            if len(parts) > 1:
                entry, exit_ok = standalone(parts[0]), standalone(parts[-1])
                if entry or exit_ok:
                    yield Span(i, i, entry, exit_ok)
        i += 1
