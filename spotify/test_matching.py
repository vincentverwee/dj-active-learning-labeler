"""Matching on 10 made-up names, no network. Run: python -m unittest spotify/test_matching.py"""
import json, os, sys, tempfile, time, unittest
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotify_sync import parse_naam, best, track_uri, may_touch, playlist_name, skipped, MATCH, UNSURE


def cand(name, artists, secs, uri='spotify:track:x'):
    return {'name': name, 'artists': [{'name': a} for a in artists], 'duration_ms': secs * 1000, 'uri': uri}


def s(naam, minutes, c):
    return best(parse_naam(naam), minutes * 60, [c])[0]


class Matching(unittest.TestCase):
    def test_01_exact_extended(self):
        self.assertGreaterEqual(s('Nova Kite - Paper Moon (Extended Mix)', 6.5,
                                  cand('Paper Moon - Extended Mix', ['Nova Kite'], 390)), MATCH)

    def test_02_extended_vs_plain_accepted(self):  # Spotify has only the plain cut: right song
        self.assertGreaterEqual(s('Nova Kite - Paper Moon (Extended Mix)', 6.5,
                                  cand('Paper Moon - Original Mix', ['Nova Kite'], 210)), MATCH)

    def test_03_remix_must_be_same_remixer(self):
        naam = 'Foo Bar - Night Drive (Baz Remix)'
        self.assertGreaterEqual(s(naam, 5.0, cand('Night Drive - Baz Remix', ['Foo Bar', 'Baz'], 300)), MATCH)
        self.assertLess(s(naam, 5.0, cand('Night Drive - Qux Remix', ['Foo Bar', 'Qux'], 300)), UNSURE)

    def test_04_original_mix_equals_plain(self):
        self.assertGreaterEqual(s('Lumen Grey - Deep Water (Original Mix)', 7.0,
                                  cand('Deep Water', ['Lumen Grey'], 420)), MATCH)

    def test_05_reversed_order(self):
        self.assertGreaterEqual(s('Sunny Day (Radio Edit) - Klangwerk', 3.2,
                                  cand('Sunny Day - Radio Edit', ['Klangwerk'], 192)), MATCH)

    def test_06_feat_and_year_are_noise(self):
        self.assertGreaterEqual(s('DJ Pebble feat. Moss - Glow (feat. Moss) (1999)', 4.0,
                                  cand('Glow (feat. Moss) - 2011 Remaster', ['DJ Pebble', 'Moss'], 240)), MATCH)

    def test_07_no_artist_needs_exact_title_and_length(self):
        self.assertGreaterEqual(s('01 Glowstick', 3.0, cand('Glowstick', ['Anyone'], 180)), MATCH)
        v = s('01 Glowstick', 3.0, cand('Glowstick', ['Anyone'], 210))
        self.assertTrue(UNSURE <= v < MATCH, v)

    def test_08_duration_10s_off_ok(self):
        self.assertGreaterEqual(s('Raster Kid - Cold Steel', 6.0, cand('Cold Steel', ['Raster Kid'], 370)), MATCH)

    def test_09_duration_alone_does_not_reject(self):
        self.assertGreaterEqual(s('Raster Kid - Cold Steel', 6.0, cand('Cold Steel', ['Raster Kid'], 450)), MATCH)

    def test_09b_exact_version_beats_plain_cut(self):
        p = parse_naam('Nova Kite - Paper Moon (Extended Mix)')
        ext, radio = cand('Paper Moon - Extended Mix', ['Nova Kite'], 390, 'e'), cand('Paper Moon', ['Nova Kite'], 200, 'r')
        self.assertEqual(best(p, 390, [radio, ext])[1]['uri'], 'e')

    def test_10_other_artist_same_title_not_found(self):
        self.assertLess(s('Neon Fox - Afterglow', 4.0, cand('Afterglow', ['Mira Lane'], 240)), UNSURE)


class LooseMixAndTags(unittest.TestCase):
    def test_radio_edit_equals_plain(self):
        self.assertGreaterEqual(s('Klangwerk - Sunny Day (Radio Edit)', 3.2,
                                  cand('Sunny Day', ['Klangwerk'], 192)), MATCH)
        self.assertGreaterEqual(s('Klangwerk - Sunny Day', 3.2,
                                  cand('Sunny Day - Single Version', ['Klangwerk'], 192)), MATCH)

    def test_clean_and_remaster_are_noise(self):
        self.assertGreaterEqual(s('Klangwerk - Sunny Day (Clean)', 3.2,
                                  cand('Sunny Day - Remastered 2009', ['Klangwerk'], 192)), MATCH)

    def test_plain_vs_extended_rejected(self):
        self.assertLess(s('Nova Kite - Paper Moon', 6.5, cand('Paper Moon - Extended Mix', ['Nova Kite'], 390)), MATCH)

    def test_real_mix_wins_over_radio_edit(self):
        self.assertEqual(parse_naam('A - B (Radio Edit) (X Remix)')[0]['mix'], 'X Remix')

    def test_tag_artist_lifts_the_cap(self):
        p = parse_naam('Goosebumps (Extended Mix)', artiest='Cobalt Owl', titel='Goosebumps')
        self.assertEqual(p, [{'artist': 'Cobalt Owl', 'title': 'Goosebumps', 'mix': 'Extended Mix'}])
        self.assertGreaterEqual(best(p, 300, [cand('Goosebumps - Extended Mix', ['Cobalt Owl'], 300)])[0], MATCH)


class Helpers(unittest.TestCase):
    def test_flip_mashup_and_track_numbers(self):
        self.assertGreaterEqual(s('TEABOY - All The Things She Said (Teaboy Flip)', 3.0,
                                  cand('All The Things She Said - Teaboy Flip', ['TEABOY'], 180)), MATCH)
        self.assertEqual(parse_naam('Kesha - Die Young - 01 - Die Young')[0]['title'], 'Die Young')
        self.assertEqual(parse_naam('Brick - Bloodsport - 01 Bloodsport')[0]['title'], 'Bloodsport')
        self.assertEqual(parse_naam('A - Locked On - 2 Step Mix')[0]['title'], 'Locked On')
        p = parse_naam('Various - Acid Pirate 02 - A2 - Skry - Acidust')[0]
        self.assertEqual((p['artist'], p['title']), ('Skry', 'Acidust'))
        p = parse_naam('Jacidorex - Neoacid 06 - B1 - Trave')[0]
        self.assertEqual((p['artist'], p['title']), ('Jacidorex', 'Trave'))
        self.assertEqual(parse_naam('St Germain - Boulevard 1+3 - 01 - Deep in It')[0]['title'], 'Deep in It')
        self.assertEqual(parse_naam('Leftfield - Leftism - 10 - Open Up')[0]['title'], 'Open Up')
        p = parse_naam('Premiere - FANTASM - PLACE ON FIRE [RCKLSS017]')[0]
        self.assertEqual((p['artist'], p['title']), ('FANTASM', 'PLACE ON FIRE'))
        self.assertEqual(parse_naam("PREMIERE Jonathan Ross - Fallin'")[0]['artist'], 'Jonathan Ross')
        self.assertEqual(parse_naam('Premiere - Hold On')[0]['artist'], 'Premiere')  # a real artist name stays
        self.assertGreaterEqual(s("Fjaak - It's Time Again (Orig. Mix) (Clean)", 5.0,
                                  cand("It's Time Again", ['FJAAK'], 300)), MATCH)

    def test_artist_brackets_collabs_bare_extended(self):
        self.assertGreaterEqual(s('UNNAMED (UNMD) - Crapal (Original Mix)', 5.0, cand('Crapal', ['UNNAMED (UNMD)'], 300)), MATCH)
        self.assertGreaterEqual(s('Kyau, Albert - Chimera (Rospy Extended Remix)', 7.0,
                                  cand('Chimera - Rospy Extended Remix', ['Kyau & Albert', 'Rospy'], 420)), MATCH)
        self.assertEqual(parse_naam('A - No Time Extended')[0]['mix'], 'Extended')
        self.assertGreaterEqual(s('Golden Dub - Odf (Extended Mix)', 6.0, cand('Golden Dub - Extended Mix', ['ODF'], 360)), MATCH)

    def test_parse(self):
        self.assertEqual(parse_naam('1-06 Killshot')[0], {'artist': None, 'title': 'Killshot', 'mix': ''})
        self.assertEqual(parse_naam('A - B (X Remix) [Clean]')[0], {'artist': 'A', 'title': 'B', 'mix': 'X Remix'})

    def test_override_uri(self):
        self.assertEqual(track_uri('https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC?si=abc'),
                         'spotify:track:4uLU6hMCjMI75M1A2tKUQC')
        self.assertIsNone(track_uri('nonsense'))

    def test_guard(self):
        self.assertTrue(may_touch('id1', 'DJ · 03 Techno', {'id1'}))
        self.assertFalse(may_touch('id2', 'DJ · 03 Techno', {'id1'}))  # not in playlists.json
        self.assertFalse(may_touch('id1', 'My summer', {'id1'}))       # renamed by hand

    def test_folders(self):
        self.assertEqual(playlist_name('01 Feest & Populair/Meezingers/3 Piek/a.mp3'), 'DJ · 01 Feest & Populair')
        self.assertEqual(playlist_name('12 Reggae & Dub/a.mp3'), 'DJ · 12 Reggae & Dub')
        self.assertTrue(skipped('11 Sets & Mixes/a.mp3'))
        self.assertTrue(skipped('03 Techno/_old/a.mp3'))
        self.assertFalse(skipped('03 Techno/2 Driving/a.mp3'))
        self.assertTrue(skipped('01 Feest & Populair/Remixes/DULCI/a.mp3'))
        self.assertFalse(skipped('09 Classics 90s Rave & Trance/Ravermeister/a.mp3'))


class GenrePlaylists(unittest.TestCase):
    def test_playlist_uris_reads_new_and_old_field(self):
        import spotify_sync as S
        sp = mock.Mock()
        sp.playlist_items.return_value = {'items': [{'item': {'uri': 'a'}}, {'track': {'uri': 'b'}}, {'item': None}, {}], 'next': None}
        self.assertEqual(S.playlist_uris(sp, 'p'), ['a', 'b'])

    def test_one_playlist_per_genre(self):
        import argparse, io, contextlib, spotify_sync as S
        sp = mock.Mock()
        sp.me.return_value = {'id': 'me'}
        sp.current_user_playlists.return_value = {'items': [], 'next': None}
        tracks = [{'pad': p, 'naam': p, 'bpm': 120} for p in
                  ('01 Feest & Populair/Feest/1 Opwarmen/a.mp3', '01 Feest & Populair/Meezingers/3 Piek/b.mp3', '12 Reggae & Dub/c.mp3')]
        a = argparse.Namespace(only=None, prune=False)
        f_pl = os.path.join(tempfile.mkdtemp(), 'playlists.json')
        with contextlib.redirect_stdout(io.StringIO()):
            c = S.sync_playlists(sp, a, tracks, lambda pad: ('matched', 'uri:' + pad), f_pl, True)
        self.assertEqual(c['created'], 2)


class RateLimits(unittest.TestCase):
    """Fake client, no network: 429 handling, throttle, pause file."""
    def setUp(self):
        import spotify_sync as S
        from spotipy import SpotifyException
        self.S, self.Exc = S, SpotifyException
        self.sleeps = []
        p = mock.patch.object(S.time, 'sleep', side_effect=self.sleeps.append)
        p.start()
        self.addCleanup(p.stop)

    def fake(self, *answers):
        calls = []

        class Fake:
            def search(_, **kw):
                calls.append(kw)
                a = answers[len(calls) - 1]
                if isinstance(a, Exception):
                    raise a
                return a
        return self.S.Throttled(Fake()), calls

    def e429(self, retry_after):
        headers = {} if retry_after is None else {'Retry-After': str(retry_after)}
        return self.Exc(429, -1, 'url:\n API rate limit exceeded', reason='QUOTA_EXCEEDED', headers=headers)

    def test_long_retry_after_blocks_without_retrying(self):
        api, calls = self.fake(self.e429(85643))
        with self.assertRaises(self.S.Blocked) as cm:
            api.search(q='x')
        self.assertEqual((cm.exception.wait, cm.exception.reason), (85643, 'QUOTA_EXCEEDED'))
        self.assertEqual(len(calls), 1)
        self.assertLess(max(self.sleeps), 2)  # never slept the block out

    def test_short_retry_after_is_waited_out(self):
        api, calls = self.fake(self.e429(5), 'ok')
        self.assertEqual(api.search(q='x'), 'ok')
        self.assertIn(6, self.sleeps)

    def test_missing_retry_after_counts_as_block(self):
        api, _ = self.fake(self.e429(None))
        with self.assertRaises(self.S.Blocked) as cm:
            api.search(q='x')
        self.assertEqual(cm.exception.wait, self.S.BLOCK_GUESS)

    def test_calls_are_spaced(self):
        api, _ = self.fake('a', 'b')
        api.search(q='1')
        api.search(q='2')
        self.assertGreater(self.sleeps[-1], self.S.MIN_GAP - 0.1)

    def test_session_never_retries_429(self):
        retry = self.S.make_session().get_adapter('https://api.spotify.com').max_retries
        self.assertFalse(retry.is_retry('GET', 429, has_retry_after=True))
        self.assertTrue(retry.is_retry('GET', 503))

    def test_stop_writes_pause_file(self):
        fp = os.path.join(tempfile.mkdtemp(), 'pauze.json')
        with self.assertRaises(SystemExit):
            self.S.stop(fp, self.S.Blocked(3600, 'QUOTA_EXCEEDED'))
        with open(fp, encoding='utf-8') as f:
            p = json.load(f)
        self.assertEqual(p['reason'], 'QUOTA_EXCEEDED')
        self.assertAlmostEqual(p['until'], time.time() + 3600, delta=5)


class Adopt(unittest.TestCase):
    def test_hand_made_dj_playlist_left_alone(self):
        """playlists.json lost: the genre playlist is adopted, a hand-made 'DJ · ...' one is never emptied"""
        from spotify_sync import sync_playlists
        sp = mock.MagicMock()
        sp.me.return_value = {'id': 'me'}
        sp.current_user_playlists.return_value = {'next': None, 'items': [
            {'id': 'g', 'name': 'DJ · 03 Techno', 'owner': {'id': 'me'}},
            {'id': 'h', 'name': 'DJ · Warmup Friday', 'owner': {'id': 'me'}}]}
        sp.playlist_items.return_value = {'next': None, 'items': [{'track': {'uri': 'spotify:track:old'}}]}
        a = mock.Mock(only=None, prune=False)
        t = {'pad': '03 Techno/2 Driving/A - B.mp3', 'naam': 'A - B', 'bpm': 130}
        f_pl = os.path.join(tempfile.mkdtemp(), 'playlists.json')
        count = sync_playlists(sp, a, [t], lambda pad: ('matched', 'spotify:track:new'), f_pl, dry=False)
        touched = [c.args[0] for c in sp.playlist_replace_items.call_args_list]
        self.assertEqual(touched, ['g'])
        self.assertEqual((count['updated'], count['empty']), (1, 0))
        with open(f_pl, encoding='utf-8') as f:
            self.assertEqual(json.load(f), {'DJ · 03 Techno': 'g'})


if __name__ == '__main__':
    unittest.main()
