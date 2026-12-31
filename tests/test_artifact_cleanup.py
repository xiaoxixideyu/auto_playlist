"""清理只影响旧产物，无损归档仍能作为舍入与 A/B 对照。"""
import json
from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np
import soundfile as sf

from autodj.io import mix_audio_path
from tools.cleanup_artifacts import archive_exact, candidates, identical
from tools.replay_mix import preserve_rounding


class LosslessArchives(TestCase):
    def test_archived_comparison_can_feed_the_offline_player(self):
        from tools.audition_transition import export_comparisons
        from tools.compare_mix import comparison
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = np.arange(-4000, 4000, dtype=np.int16).reshape(-1, 2)
            cues = []
            for version in (70, 71):
                cue = root/f'playlist_v{version}.cue.json'
                wav = root/f'playlist_v{version}.wav'
                sf.write(wav.with_suffix('.flac'), audio, 8000, subtype='PCM_16')
                cue.write_text(json.dumps(dict(output=str(wav), transitions=[dict(
                    at=.1, crossfade_end=.3, rhythm_at=.2, tech='blend', fade=4,
                    vocal_entry=dict(mix_sec=.2), **{'from':'A','to':'B'})])))
                cues.append(cue)
            export_comparisons(*cues,root/'ab')
            result = comparison(root/'ab/manifest.json',1)
            self.assertEqual([p['version'] for p in result['parts']], [70,71])
            self.assertEqual(result['parts'][0]['audio'], result['parts'][1]['audio'])
            manifest = root/'ab/manifest.json'
            rows = json.loads(manifest.read_text())
            rows[0]['before']['transition']['vocal_entry'] = {'evidence': 'instrumental'}
            manifest.write_text(json.dumps(rows))
            before, after = comparison(manifest, 1)['parts']
            self.assertIsNone(before['voice'])
            self.assertTrue(before['instrumental'])
            self.assertFalse(after['instrumental'])
            self.assertEqual(after['voice'], .2)

    def test_archive_replaces_old_rounding_and_retains_original_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav, flac = Path(tmp)/'old.wav', Path(tmp)/'old.flac'
            x = np.arange(-1000, 1000, dtype=np.int16).reshape(-1, 2)
            sf.write(wav, x, 44100, subtype='PCM_16')
            sf.write(flac, x+1, 44100, subtype='PCM_16')
            self.assertFalse(identical(wav, flac))
            self.assertTrue(archive_exact(wav, flac))
            self.assertTrue(identical(wav, flac))
            self.assertFalse(archive_exact(wav, flac))

    def test_flac_keeps_rounding_reference_and_wav_takes_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            cue = Path(tmp)/'old.cue.json'
            flac, wav = Path(tmp)/'old.flac', Path(tmp)/'old.wav'
            x = np.arange(-1000, 1000, dtype=np.int16).reshape(-1, 2)
            sf.write(flac, x, 44100, subtype='PCM_16')
            self.assertEqual(mix_audio_path(cue, str(wav)), flac)
            self.assertEqual(preserve_rounding(x.astype(np.float32)/32768., 44100, [],
                                              mix_audio_path(cue)), 0)
            sf.write(wav, x, 44100, subtype='PCM_16')
            self.assertEqual(mix_audio_path(cue), wav)
            wav.unlink(); flac.unlink()
            cue.with_suffix('').with_suffix('.mp3').write_bytes(b'lossy')
            with self.assertRaises(FileNotFoundError):
                mix_audio_path(cue)


class CleanupScope(TestCase):
    def test_sources_labels_current_reference_and_symlink_targets_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ('out/playlist_v58.wav', 'out/playlist_v58.flac', 'out/playlist_v69.wav',
                     'out/playlist_v69.flac', 'out/playlist_v71.wav', 'out/playlist_v71.flac',
                     'out/playlist_v72.wav', 'out/playlist_v72.flac',
                     'out/v66_review/same_timeline.wav', 'out/audition/choices.json',
                     'data/listening-feedback.json', 'music_wav/source.wav',
                     'out/v68_review/work/arr.wav', 'out/v68_review/work/arr.plan.json')
            for name in names:
                p = root/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'keep')
            (root/'out/v68_review/work/link.wav').symlink_to(root/'music_wav/source.wav')
            self.assertEqual({r['path'] for r in candidates(root)},
                             {'out/playlist_v58.wav', 'out/v68_review/work/arr.wav'})
