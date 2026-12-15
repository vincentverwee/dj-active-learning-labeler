"""Test for the file-name rules: sorteer.clean() and appdata.naam_voorstel() (the name the app renames to with M).
Run after every new rule in clean(). Pure: touches no files.
  python3 portfolio/clean_test.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = sys.argv[:1]
import sorteer as S

CLEAN = [  # (file name, tag artist) -> clean name
    (('01-artist_name-track_title-grp.mp3', ''), 'Artist Name - Track Title.mp3'),   # scene name
    (('Artist - Title - 320 kbps.mp3', ''), 'Artist - Title.mp3'),                     # YouTube rip
    (('[01] Artist - Title.mp3', ''), 'Artist - Title.mp3'),
    (('[9] - 09 - Artist - Title  [METH009CD].mp3', ''), 'Artist - Title.mp3'),
    (('Artist - 01 - Title.mp3', ''), 'Artist - Title.mp3'),
    (('1-05 Artist - Title.mp3', ''), 'Artist - Title.mp3'),
    (('05 - Artist - Title.mp3', ''), 'Artist - Title.mp3'),
    (('Artist -03- Title.mp3', ''), 'Artist - Title.mp3'),
    (('Artist - Album - 03 - Title.mp3', ''), 'Artist - Title.mp3'),
    (('Artist - EP Name - 01 Title.mp3', ''), 'Artist - Title.mp3'),
    (('Various - Album - 01 Other - Title.mp3', ''), 'Other - Title.mp3'),             # VA: the artist after the number
    (('A - Locked On - 2 Step Mix.mp3', ''), 'A - Locked On - 2 Step Mix.mp3'),       # '- 2 Step' is no track number
    (('Artist - Title [†DK011†].mp3', ''), 'Artist - Title.mp3'),                      # catalogue number
    (('Artist - Title-320k.mp3', ''), 'Artist - Title.mp3'),
    (('Artist - Title [FREE DOWNLOAD].mp3', ''), 'Artist - Title.mp3'),
    (('Artist - Title (Official Video).mp3', ''), 'Artist - Title.mp3'),
    (('Artist - Title (1).mp3', ''), 'Artist - Title.mp3'),
    (('Artist - Title www.example.com.mp3', ''), 'Artist - Title.mp3'),
    (('A1. Artist - Title.MP3', 'Artist'), 'Artist - Title.mp3'),                      # vinyl side
    (('A. Art Of Trance - Madagasga.mp3', 'Art Of Trance'), 'Art Of Trance - Madagasga.mp3'),
    (('02 Dream Plant - The Mighty Machine.mp3', 'Dream Plant'), 'Dream Plant - The Mighty Machine.mp3'),
    (('Title.mp3', 'Artist; Other'), 'Artist - Title.mp3'),                            # no ' - ': first tag artist
]
bad = [(a, got, want) for a, want in CLEAN if (got := S.clean(*a)) != want]

try:
    import appdata as A                       # needs numpy (WSL env); skipped elsewhere
except ImportError:
    A = None
VOORSTEL = [  # (pad, tag artist, tag title) -> proposed name
    (('00 Inbox/01-artist_name-track_title-grp.mp3', 'Tag Artist', 'Tag Title'), 'Tag Artist - Tag Title.mp3'),
    (('00 Inbox/Artist - Title (Extended Mix) 9A 133.mp3', '', ''), 'Artist - Title (Extended Mix).mp3'),
    (('00 Inbox/Artist - Title (Original Mix) 128.mp3', '', ''), 'Artist - Title (Original Mix).mp3'),
    (('00 Inbox/Artist - Title - 12A - 145.mp3', '', ''), 'Artist - Title.mp3'),
    (('00 Inbox/Artist - Title: Part 2?.mp3', '', ''), 'Artist - Title Part 2.mp3'),   # no characters Windows refuses
]
if A:
    bad += [(a, got, want) for a, want in VOORSTEL if (got := A.naam_voorstel(*a)) != want]
for a, got, want in bad:
    print('FOUT', a, '->', repr(got), 'verwacht', repr(want))
assert not bad, f'{len(bad)} name(s) changed'
print(f'OK: {len(CLEAN)} clean()' + (f' + {len(VOORSTEL)} naam_voorstel()' if A else ', naam_voorstel skipped (no numpy)'))
