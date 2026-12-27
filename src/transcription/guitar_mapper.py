"""Places on the neck for notes whose pitch is known.

One search over the whole piece. The hand stands at a fret and reaches a few frets up from there; for every chord (or
single note) and every place of the hand there is one best way to play it, and the search picks the way through them
that costs least.
"""
import math
from dataclasses import replace

from .chords import chords

# Plain values, not tuned on any recording.
REACH = 4  # frets from the first finger to the last: what a hand spans without moving
FRET_COST = 1.0  # per fret of each note: most playing is low on the neck
MOVE_COST = 2.0  # per fret the hand moves: more than FRET_COST, so that one note doesn't pull the hand away
CROSSING_COST = 0.001  # per fret squared: only decides between equal sums, for the way without crossed strings


def place_notes(notes, profile):
    """The notes with `string`, `fret` and `alternatives`, sorted by onset, then pitch.

    Pitches and onsets stay as they are. A note the instrument can't play, or for which its chord leaves no string,
    has no position. A note ends early when a later one takes its string.
    """
    placed = []
    groups = chords(notes)
    ringing = {}  # string -> index in `placed` of the last note on it
    for group, choice in zip(groups, _search(groups, profile)):
        for note, position in zip(group, choice):
            if position:
                before = ringing.get(position.string)
                if before is not None and placed[before].offset > note.onset:
                    placed[before] = replace(placed[before], offset=note.onset)
                ringing[position.string] = len(placed)
            placed.append(_at(note, position, profile.positions(note.pitch)))
    return placed


def _at(note, position, everywhere):
    if position is None:
        return replace(note, string=None, fret=None, alternatives=())
    return replace(note, string=position.string, fret=position.fret,
                   alternatives=[other for other in everywhere if other != position])


def _search(groups, profile):
    """For each group a position, or None, per note."""
    hands = range(1, max(1, profile.last_fret - REACH) + 1)
    known = {}  # the same chord comes back often
    options, came_from = [], []
    costs = [0.0] * len(hands)  # cheapest way to get here, for each place of the hand
    for group in groups:
        pitches = tuple(note.pitch for note in group)
        if pitches not in known:
            known[pitches] = _ways_to_play([profile.positions(pitch) for pitch in pitches], hands)
        ways = known[pitches]
        costs, previous = _move(costs)
        costs = [cost + way[0] for cost, way in zip(costs, ways)]
        options.append(ways)
        came_from.append(previous)

    chosen = []
    hand = costs.index(min(costs))
    for ways, previous in zip(reversed(options), reversed(came_from)):
        chosen.append(ways[hand][1])
        hand = previous[hand]
    return chosen[::-1]


def _move(costs):
    """Cheapest cost for each place of the hand after a move, and the place it came from."""
    costs, origin = list(costs), list(range(len(costs)))
    up = range(1, len(costs))
    down = range(len(costs) - 2, -1, -1)
    for places, step in ((up, -1), (down, 1)):
        for hand in places:
            if costs[hand + step] + MOVE_COST < costs[hand]:
                costs[hand] = costs[hand + step] + MOVE_COST
                origin[hand] = origin[hand + step]
    return costs, origin


def _ways_to_play(places, hands):
    """(cost, a position or None per note) for each place of the hand; the cost is infinite where notes would be lost.

    A chord that no hand can hold is played as if the hand reached the whole neck, and says nothing about where it is.
    """
    most, *anywhere = _assign(places)
    ways = []
    for hand in hands:
        count, cost, choice = _assign([[p for p in options if p.fret == 0 or hand <= p.fret <= hand + REACH]
                                       for options in places])
        ways.append((cost, choice) if count == most else (math.inf, None))
    if all(cost == math.inf for cost, _ in ways):
        return [tuple(anywhere)] * len(ways)
    return ways


def _assign(places):
    """(notes placed, cost, a position or None per note): as many notes as possible on strings of their own, then cheap.

    Keeps the best way for each set of strings in use, so at most 2 ** strings of them however many notes there are.
    """
    best = {0: (0.0, None)}  # strings in use, as bits -> (cost, (way before, note, position))
    for index, options in enumerate(places):
        after = dict(best)
        for used, (cost, way) in best.items():
            for position in options:
                strings = used | 1 << position.string
                if strings == used:
                    continue
                total = cost + FRET_COST * position.fret + CROSSING_COST * position.fret ** 2
                if strings not in after or total < after[strings][0]:
                    after[strings] = (total, (way, index, position))
        best = after

    used = min(best, key=lambda strings: (-bin(strings).count("1"), best[strings][0]))
    cost, way = best[used]
    choice = [None] * len(places)
    while way:
        way, index, position = way
        choice[index] = position
    return bin(used).count("1"), cost, choice
