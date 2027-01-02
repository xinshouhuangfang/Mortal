"""Row indices of the v6 observation (427, 34) used on the Python side.

Must match `libriichi/src/state/obs_repr.rs`.
"""
OBS_VERSION = 6

TILES_LEFT_ROW = 347
# Own fuuro (4 sets, 2 channels each: tile id, and second copy if kan)
# followed by each player's ankan row.
FUURO_ROW = 364
ANKAN_ROW = 396
TILES_SEEN_ROW = 400
KAN_SELECT_ROW = 412
PASS_TILE_ROW = 413
# Per discard: live ukeire or waits / 84, (shanten + 1) / 8, waits * fan / 336,
# and a one-hot of the heuristic v2 discard.
LIVE_WAITS_ROW = 423
SHANTEN_ROW = 424
FAN_WAITS_ROW = 425
V2_DISCARD_ROW = 426
