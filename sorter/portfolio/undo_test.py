"""Test for sorteer.undo(): a batch the app only half moved back is finished, nothing is moved twice,
a named undo-<run> is redone. Works in a temp folder; never touches the library or the real log.
  python3 portfolio/undo_test.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = sys.argv[:1]
import sorteer as S

S.ROOT = tempfile.mkdtemp(); S.LOG = os.path.join(S.ROOT, '_verplaatslog.csv')
at = lambda p: os.path.exists(os.path.join(S.ROOT, p))
row = lambda run, old, new: {'run': run, 'tijd': 't', 'oud pad': old, 'nieuw pad': new, 'reden': 'test'}
for d in ('A', 'B'):
    os.makedirs(os.path.join(S.ROOT, d))
for p in ('A/a.mp3', 'B/b.mp3', 'A/c.mp3'):          # after: app-1 moved a+b to B, app-2 moved c; the app undid all of app-2, only a of app-1
    open(os.path.join(S.ROOT, p), 'w').close()
S.write_log([row('app-1', 'A/a.mp3', 'B/a.mp3'), row('app-1', 'A/b.mp3', 'B/b.mp3'), row('app-2', 'A/c.mp3', 'B/c.mp3'),
             row('undo-app-2', 'B/c.mp3', 'A/c.mp3'), row('undo-app-1', 'B/a.mp3', 'A/a.mp3')])

S.undo()                                              # the last open run is app-1 (half done), not app-2
assert at('A/a.mp3') and at('A/b.mp3') and at('A/c.mp3') and not at('B/b.mp3'), 'half-undone batch not finished'
assert ('app-1', 'B/b.mp3') not in {(r['run'], r['nieuw pad']) for r in S.log_rows()}, 'moved-back row still in the log'
assert not at('_verplaatslog.csv.tmp'), 'temp file left behind'
n = len(S.log_rows()); S.undo()
assert len(S.log_rows()) == n and at('A/c.mp3'), 'second undo touched something'

S.undo('undo-app-2')                                  # named undo run: redo (c goes back to B)
assert at('B/c.mp3') and not at('A/c.mp3'), 'redo of undo-app-2 failed'
print('OK: half-undone batch finished, nothing twice, undo-<run> redone, no temp file')
