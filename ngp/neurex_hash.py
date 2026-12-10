"""

!! These constants MUST match the ones in common.h. If they differ, the C++ renderer will look
!! up different table entries than the ones that were trained and the image will be garbage.

Works on both torch int64 tensors and numpy int64 arrays (only uses * ^ & + operators).

Levels < RH_START_LEVEL  : original instant-ngp hash   (coarse levels, served by the "grid cache")
Levels >= RH_START_LEVEL : restricted hash             (fine levels, served by the "subgrid buffer")
Set RH_START_LEVEL = 16 to disable restricted hashing entirely (== original model, old weights work).
"""

SUBGRID_RES: int = 4                                   # R, the paper uses 64 subgrids -> R = 4
NUM_SUBGRIDS: int = SUBGRID_RES ** 3
RH_START_LEVEL: int = 8                                # paper: subgrid buffer from level 8 on
HASH_TABLE_SIZE: int = 1 << 19
SUBTABLE_SIZE: int = HASH_TABLE_SIZE // NUM_SUBGRIDS   # 8192 entries per (level, subgrid)
PRIME_Y: int = 2654435761
PRIME_Z: int = 805459861


def subgridIdFromCells(cells):
	"""cells: (N, 3) int64, each in [0, SUBGRID_RES). Eq. 3 of the paper: sum_k cell_k * R^k"""
	return cells[:, 0] + SUBGRID_RES * (cells[:, 1] + SUBGRID_RES * cells[:, 2])


def vertexIndex(level: int, sid, x, y, z):
	"""
	x, y, z: integer voxel-vertex coordinates (int64). sid: subgrid id of the *sample point* (not of the
	vertex!), broadcastable against x. Using the sample's subgrid for all 8 corners is what keeps every
	lookup of a sample inside one subtable.
	"""
	h = x ^ (y * PRIME_Y) ^ (z * PRIME_Z)
	if level >= RH_START_LEVEL:
		return sid * SUBTABLE_SIZE + (h & (SUBTABLE_SIZE - 1))
	return h & (HASH_TABLE_SIZE - 1)
