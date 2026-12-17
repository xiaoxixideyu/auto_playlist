"""冻结cue片段重放,或用JSON歌单从选段排序起跑。支持关闭曲对偏好验证迁移。"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np


def preserve_rounding(audio, sr, transitions, original, *, reference=None):
    """同一母带的认可段保留原 16 位舍入。任何超过一个量化单位的变化都报错。"""
    import soundfile as sf
    from autodj.io import _pcm16

    count = 0
    with sf.SoundFile(original) as ref:
        frames = len(audio) if reference is None else round(reference['duration']*sr)
        if (frames != len(ref) or ref.samplerate != sr or ref.channels != audio.shape[1]
                or ref.subtype != 'PCM_16'):
            raise ValueError('对照母带的格式或时长不符')
        previous = None
        if reference is not None:
            from autodj.preferences import clean_name
            starts = {(p['from'], p['to']): round(p['ramp_start']*sr)
                      for p in reference['transitions']}
        for i, t in enumerate(transitions, 1):
            if not t.accepted_recipe_reused:
                previous = None
                continue
            # 删歌后只用同一曲对的实际 ramp 样本对齐。连续段仅在偏移一致时连读。
            start = round(t.ramp_start*sr)
            offset = 0
            if reference is not None:
                pair = clean_name(t.from_track), clean_name(t.to_track)
                if pair not in starts:
                    previous = None
                    continue
                offset = starts[pair] - start
            if previous == offset:
                start = last
            previous = offset
            last = round(max(t.crossfade_end + t.echo_tail_sec, t.vocal_entry['mix_end_sec'])*sr)
            ref.seek(start+offset)
            for j in range(start, last, 10*sr):
                block = audio[j:min(last, j+10*sr)]
                pcm = ref.read(len(block), dtype='int16')
                delta = np.abs(_pcm16(block).astype(np.int32)-pcm)
                if np.max(delta) > 1:
                    raise ValueError(f'第 {i} 处认可段变化超出量化精度，请检查交接和母带增益')
                mask = delta != 0
                count += int(np.count_nonzero(mask))
                block[mask] = pcm[mask]/32768.
    return count


def timeline_plans(meta, saved, analyses, clips, *, order=None, gains=None, balances=None):
    """按原段落与拍位重混。只沿用本次试听对应的录音与手法，重新检查句界。"""
    from autodj.preferences import accepted_recipe, pair_rejected
    from autodj.render import _finalize_entries, plan_all

    if not (len(saved) == len(meta['transitions']) == len(analyses)-1
            and len(analyses) == len(clips) == len(meta['clips'])):
        raise ValueError('时间轴、计划和录音数量不一致')
    for track, source in zip(analyses, meta['clips']):
        if not source.get('pcm_sha256') or track.pcm_sha256 != source['pcm_sha256']:
            raise ValueError(f'原时间轴的录音指纹不符 {track.name}')

    floor = clips[0].start
    plans = []
    for i, (p, t) in enumerate(zip(saved, meta['transitions'])):
        a, b = analyses[i:i+2]
        if order is None and pair_rejected(a.name, b.name):
            raise ValueError(f'用户已否决相邻播放 {a.name} → {b.name}')
        end = p['b_start'] + p['fade'] * p['b_bar'] - p.get('b_delay_sec', 0.)
        if (p['ramp_at'] < floor-1e-6 or t['tech'] != p['tech']
                or not np.allclose(t['a_window'] + t['b_window'],
                                   [p['ramp_at'], p['t_exit'] + p['a_fade_sec'], p['b_start'], end],
                                   rtol=0., atol=1e-6)):
            raise ValueError(f'第 {i+1} 处计划与原时间轴不符')
        # 历史文件里记录的认可状态可能已被后续反馈撤销。
        plan = {k: v for k, v in p.items() if k not in (
            'accepted_recipe_reused', 'continuous_recipe', 'recipe_pickup_sec', 'recipe_start_sec')}
        recipe = accepted_recipe(a.name, b.name, clips[i], clips[i+1], floor,
                                 recordings=(a.pcm_sha256, b.pcm_sha256))
        if recipe and all(p.get(k) == v for k, v in recipe.items() if k != 'continuous_recipe'):
            plan.update(recipe, accepted_recipe_reused=True)
        plans.append(plan)
        floor = end + p.get('echo_tail_sec', 0.)
    if order is not None:
        # plan_all 核对筛选后的全部相邻曲对。原顺序里已移走的衔接无需再奏响。
        retained = {(i, i+1): p for i, p in enumerate(plans)}
        return plan_all(analyses, order, clips,
                        [float(20*np.log10(gains[i])) for i in order],
                        [balances[i] for i in order], retained=retained)
    return _finalize_entries(analyses, clips, plans)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cue',type=Path)
    replay = ap.add_mutually_exclusive_group()
    replay.add_argument('--keep-timeline', action='store_true',
                        help='沿用 cue 同名 .plan.json 的源窗口与手法，校验首句和时间轴')
    replay.add_argument('--arrange', action='store_true',
                        help='保留原曲序、总长和每次开口，允许延长分轨交接')
    replay.add_argument('--curate', action='store_true',
                        help='按原片段筛歌，保留其余衔接，重做新相邻曲对')
    ap.add_argument('--no-style-filter',action='store_true',help='关闭自动风格筛选，仍尊重试听反馈')
    ap.add_argument('--preserve-rounding', action='store_true',
                    help='核对同名 WAV，在认可段保留原母带 16 位舍入')
    mode.add_argument('--playlist',type=Path,help='原音频路径的JSON数组')
    ap.add_argument('--source',type=Path,default=Path('music_sum_wav'))
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--minutes',type=float,default=15.)
    ap.add_argument('--no-preferences',action='store_true')
    ap.add_argument('--phrase-catalog',type=Path,help='仅使用指定录音的句界 JSON，独立于默认标注')
    ap.add_argument('--no-tease', action='store_true', help=argparse.SUPPRESS)  # 旧命令兼容
    ap.add_argument('--plan-only',action='store_true')
    ap.add_argument('--code-root',type=Path,help='仅用于冻结代码版本的对照运行')
    ap.add_argument('--continuous-accepted', action='store_true',
                    help='保留认可配方的选段与手法，也为这几处试用连续浮点变速')
    ap.add_argument('--low-handoff', nargs=3, action='append',
                    metavar=('TRANSITION', 'BARS', 'FADE_SEC'),
                    help='局部试听：第几处在第几个输出小节交出低频，及淡化秒数')
    args=ap.parse_args()
    replaying = args.keep_timeline or args.arrange or args.curate
    if args.preserve_rounding and not replaying:
        ap.error('保留舍入需要 --keep-timeline、--arrange 或 --curate')
    if replaying and not args.cue:
        ap.error('按时间轴重放需要 --cue 及同名 .plan.json')
    if replaying and args.output.with_suffix('.cue.json').resolve() == args.cue.resolve():
        ap.error('请将重混版另存，保留原时间轴')
    root=args.code_root or Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root.resolve()))
    if args.phrase_catalog:
        from autodj.phrases import phrase_catalog_scope
        with phrase_catalog_scope(args.phrase_catalog):
            return _run(args)
    return _run(args)


def _run(args):
    anchored = args.keep_timeline or args.arrange
    from autodj import io, preferences
    from autodj.cli import _clean
    from autodj.clip import Clip, _populate_clip_features
    from autodj.pipeline import analyze_all
    from autodj.render import _match_gains, plan_all, plan_set, predict_duration, render, vocal_lift
    if args.cue:
        meta=json.loads(args.cue.read_text())
        by={_clean(p.stem):p for p in args.source.iterdir() if p.suffix.lower() in io.AUDIO_SUFFIXES}
        paths=[by[n] for n in meta['order']]
    else:
        paths=[Path(p) for p in json.loads(args.playlist.read_text())]
    analyses=analyze_all(paths,io.SAMPLE_RATE,verbose=True)
    if hasattr(preferences,'preference_scope'):
        scope=preferences.preference_scope(not args.no_preferences)
    else:
        scope=nullcontext()
        if args.no_preferences:
            # 冻结旧代码缺少scope API,禁用其反馈数据读取用于公平对照。
            preferences.FEEDBACK=Path('/autodj-disabled-feedback-no-file.json')
    report = {}
    with scope:
        if args.cue:
            clips=[Clip(**{k:c[k] for k in ('start','end','bars','energy')}) for c in meta['clips']]
            order=list(range(len(analyses)))
            if anchored or args.curate:
                saved = json.loads(args.cue.with_suffix('').with_suffix('.plan.json').read_text())
                options = {}
                if args.curate:
                    from autodj.clip import repair_rejected_adjacencies
                    from autodj.style import select_tracks
                    gains = _match_gains(analyses, clips)
                    kept = select_tracks(analyses, clips=clips, gains=gains,
                                         style_filter=not args.no_style_filter, report=report)
                    order = repair_rejected_adjacencies(analyses, kept, clips)
                    options = dict(order=order, gains=gains, balances=vocal_lift(analyses, clips))
                plans = timeline_plans(meta, saved, analyses, clips, **options)
                if args.arrange:
                    from autodj.arrangement import arrange_passages
                    gdb = [float(20*np.log10(g)) for g in _match_gains(analyses, clips)]
                    plans = arrange_passages(analyses, clips, plans, gdb, vocal_lift(analyses, clips))
            else:
                _populate_clip_features(analyses,clips)
                gdb=[float(20*np.log10(g)) for g in _match_gains(analyses,clips)]
                plans=plan_all(analyses,order,clips,gdb,vocal_lift(analyses,clips))
        else:
            options = {} if args.code_root else dict(style_filter=not args.no_style_filter, report=report)
            clips,order,plans,kept=plan_set(analyses,args.minutes*60., **options)
            analyses=[analyses[i] for i in kept];paths=[paths[i] for i in kept]
    if args.low_handoff:
        from autodj.blend import requested_low_handoff
        for index, bars, width in args.low_handoff:
            index = int(index)
            if not 1 <= index <= len(plans):
                raise ValueError('低频试听序号超出本场过渡范围')
            plan = dict(plans[index-1], low_handoff_bars=float(bars), low_fade_sec=float(width))
            requested_low_handoff(plan, .5)
            plans[index-1] = plan
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if report:
        args.output.with_suffix('.selection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+chr(10))
    args.output.with_suffix('.plan.json').write_text(json.dumps(plans,ensure_ascii=False,indent=2)+'\n')
    for i,p in enumerate(plans,1):
        print(i,p['tech'],'exit',round(p['t_exit'],2),'entry',round(p['b_start'],2),
              'delay',p.get('b_delay_sec'),'pickup',p.get('b_vocal_pickup_sec'),
              'uncertain',p.get('entry_uncertain'),flush=True)
    print('Predicted',predict_duration(order,clips,plans)/60,'minutes',flush=True)
    if args.plan_only:
        return
    options = {'preserve_accepted': False} if args.continuous_accepted else {}
    if args.curate:
        options['use_full_batch_levels'] = True
    # 渲染会复核句段，仍需沿用规划时的偏好开关。
    with (preferences.preference_scope(not args.no_preferences)
          if hasattr(preferences,'preference_scope') else nullcontext()):
        audio,trans=render(analyses,order,clips,paths,plans=plans,tease=False,**options)
    if anchored:
        if abs(len(audio) - meta['duration'] * io.SAMPLE_RATE) > 1:
            raise ValueError('重混版时长已改变')
        for i, (t, prev) in enumerate(zip(trans, meta['transitions']), 1):
            keys = ['ramp_start', 'at']
            if not args.arrange or t.accepted_recipe_reused:
                keys.append('crossfade_end')
            if (any(abs(getattr(t,k)-prev[k]) > 1/io.SAMPLE_RATE
                    for k in keys)
                    or any(abs(t.vocal_entry[k]-prev['vocal_entry'][k]) > 1/io.SAMPLE_RATE
                           for k in ('mix_sec','mix_end_sec') if k in (prev.get('vocal_entry') or {}))
                    or any((t.vocal_entry or {}).get(k) != (prev.get('vocal_entry') or {}).get(k)
                           for k in ('evidence','source_sec','phrase_end_sec'))):
                raise ValueError(f'第 {i} 处时间轴或首句改变')
    if args.preserve_rounding:
        original = io.mix_audio_path(args.cue)
        count = preserve_rounding(audio, io.SAMPLE_RATE, trans, original,
                                  reference=meta if args.curate else None)
        print('认可段恢复原舍入的声道样本数', count, flush=True)
    io.write_audio(args.output,audio,io.SAMPLE_RATE)
    result={'output':str(args.output),'duration':len(audio)/io.SAMPLE_RATE,
            'preferences_enabled':not args.no_preferences,
            'order':[_clean(analyses[i].name) for i in order],
            'clips':[{'track':_clean(analyses[i].name),
                      'pcm_sha256':getattr(analyses[i], 'pcm_sha256', None),
                      **asdict(clips[i])} for i in order],
            'transitions':[]}
    for tr in trans:
        row=asdict(tr);row['from']=_clean(row.pop('from_track'));row['to']=_clean(row.pop('to_track'))
        row['speed_pct']=(row.pop('ratio')-1)*100;row['anchor_error_pct']=row.pop('anchor_error')
        result['transitions'].append(row)
    args.output.with_suffix('.cue.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('Writing compressed files',flush=True)
    io.write_compressed(args.output,audio,io.SAMPLE_RATE)
    print('DONE',args.output,flush=True)


if __name__=='__main__':
    main()
