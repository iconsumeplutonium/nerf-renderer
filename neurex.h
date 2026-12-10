#ifndef _NEUREX_H_
#define _NEUREX_H_
// Pure functions for the NeuRex hash encoding. No Vortex dependencies, so they can be unit tested on the host (see neurex_test.cpp)
#include <stdint.h>
#include "common_neurex.h"

#define NEUREX_GC_LINES 8     // lines in the (per thread) grid cache. must be a power of 2
#define NEUREX_MAX_RPT  8     // max rows one encode thread processes

static constexpr uint32_t resolutions[16] = {16, 22, 30, 42, 58, 80, 111, 153, 212, 294, 406, 561, 776, 1072, 1482, 2048};

#define c000 0
#define c001 1
#define c010 2
#define c011 3
#define c100 4
#define c101 5
#define c110 6
#define c111 7

// called that because otherwise this gets confused between this function and std::lerp
static inline float myLerp(float a, float b, float p) {
	return (1.0f - p) * a + p * b;
}
static inline vec2 v2lerp(vec2 a, vec2 b, float t) {
	return {myLerp(a.x, b.x, t), myLerp(a.y, b.y, t)};
}
static inline vec2 v2lerp(float a[2], float b[2], float t) {
	return {myLerp(a[0], b[0], t), myLerp(a[1], b[1], t)};
}

// adapted from https://en.wikipedia.org/wiki/Trilinear_interpolation#Formulation
static inline vec2 trilerp(const vec3& p, const vec3& floorP, float features[][2]) {
	vec3 fractional = v3sub(p, floorP);

	vec2 c00 = v2lerp(features[c000], features[c100], fractional.x);
	vec2 c01 = v2lerp(features[c001], features[c101], fractional.x);
	vec2 c10 = v2lerp(features[c010], features[c110], fractional.x);
	vec2 c11 = v2lerp(features[c011], features[c111], fractional.x);

	vec2 c0 = v2lerp(c00, c10, fractional.y);
	vec2 c1 = v2lerp(c01, c11, fractional.y);

	return v2lerp(c0, c1, fractional.z);
}

// ---------------- restricted hashing (paper section 4.2) ----------------

static inline uint32_t neurexCell(float v) {
	if (v <= 0.0f) return 0;
	uint32_t c = (uint32_t)(v * (float)SUBGRID_RES);
	return c > (uint32_t)(SUBGRID_RES - 1) ? (uint32_t)(SUBGRID_RES - 1) : c;
}

// which subgrid a sample point (in [0,1]^3) lives in. Eq. 3: sum_k cell_k * R^k
static inline uint32_t neurexSubgridId(const vec3& ndc) {
	return neurexCell(ndc.x) + SUBGRID_RES * (neurexCell(ndc.y) + SUBGRID_RES * neurexCell(ndc.z));
}

// sort key used to order the samples: (subgrid, level-0 voxel inside that subgrid). bucket / SORT_CELLS^3 == neurexSubgridId
static inline uint32_t neurexLevel0Cell(float v) {
	if (v <= 0.0f) return 0;
	uint32_t c = (uint32_t)(v * 16.0f);
	return c > 15u ? 15u : c;
}
static inline uint32_t neurexSortBucket(const vec3& ndc) {
	const uint32_t L = SORT_CELLS;
	uint32_t cx = neurexLevel0Cell(ndc.x), cy = neurexLevel0Cell(ndc.y), cz = neurexLevel0Cell(ndc.z);
	uint32_t sid   = (cx / L) + SUBGRID_RES * ((cy / L) + SUBGRID_RES * (cz / L));
	uint32_t inner = (cx % L) + L * ((cy % L) + L * (cz % L));
	return sid * (L * L * L) + inner;
}

// h = (x*1) ^ (y*P1) ^ (z*P2). coarse levels: plain hash into the whole table.
// fine levels: the hash only picks the entry *within* the subtable that belongs to the sample's subgrid
static inline uint32_t neurexVertexIndex(int level, uint32_t sid, uint32_t h) {
	if (level >= RH_START_LEVEL) return sid * (uint32_t)SUBTABLE_SIZE + (h & (uint32_t)(SUBTABLE_SIZE - 1));
	return h & (uint32_t)(HASH_TABLE_SIZE - 1);
}

// reads the 8 corner features of voxel (fx, fy, fz). table = this level's HASH_TABLE_SIZE x 2 floats
static inline void neurexGatherCorners(const float* table, int level, uint32_t sid, uint32_t fx, uint32_t fy, uint32_t fz, float out[8][2]) {
	const uint32_t hx[2] = {fx,                  fx + 1};
	const uint32_t hy[2] = {fy * 2654435761u,    (fy + 1) * 2654435761u};
	const uint32_t hz[2] = {fz * 805459861u,     (fz + 1) * 805459861u};
	// goes from 000 to 111 in binary. bit = 0 -> floor, bit = 1 -> ceil. (x is the high bit)
	for (int i = 0; i < 8; i++) {
		uint32_t index = neurexVertexIndex(level, sid, hx[(i >> 2) & 1] ^ hy[(i >> 1) & 1] ^ hz[i & 1]);
		out[i][0] = table[index * 2];
		out[i][1] = table[index * 2 + 1];
	}
}

// ---------------- grid cache (paper section 4.5) ----------------
// direct mapped. each line holds the 8 coalesced vertex features of one voxel (tagged with the voxel's coordinates),
// so a hit costs one line read instead of 8 scattered hash table reads
struct NeurexGridCache {
	uint32_t tag[NEUREX_GC_LINES][3];     // voxel coords. tag[..][0] == 0xFFFFFFFF means invalid
	float    data[NEUREX_GC_LINES][16];   // 8 vertices x 2 features
};

static inline void neurexGridCacheClear(NeurexGridCache* gc) {
	for (int l = 0; l < NEUREX_GC_LINES; l++) gc->tag[l][0] = 0xFFFFFFFFu;
}

// features for one sample point at one level. gc == nullptr -> go straight to the table (no grid cache)
static inline void neurexEncodeLevel(const float* table, int level, uint32_t sid, const vec3& ndc, NeurexGridCache* gc,
                                     uint32_t* hits, uint32_t* misses, float out[2]) {
	const float res = (float)resolutions[level];
	vec3 pointInBox = v3scale(ndc, res);
	uint32_t fx = (uint32_t)pointInBox.x;
	uint32_t fy = (uint32_t)pointInBox.y;
	uint32_t fz = (uint32_t)pointInBox.z;
	vec3 floored = v3((float)fx, (float)fy, (float)fz);

	float corners[8][2];
	bool hit = false;
	uint32_t line = 0;
	if (gc) {
		line = (fx + 2 * fy + 4 * fz) & (NEUREX_GC_LINES - 1);
		if (gc->tag[line][0] == fx && gc->tag[line][1] == fy && gc->tag[line][2] == fz) {
			for (int i = 0; i < 8; i++) {
				corners[i][0] = gc->data[line][i * 2];
				corners[i][1] = gc->data[line][i * 2 + 1];
			}
			hit = true;
			(*hits)++;
		} else {
			(*misses)++;
		}
	}
	if (!hit) {
		neurexGatherCorners(table, level, sid, fx, fy, fz, corners);
		if (gc) {
			for (int i = 0; i < 8; i++) {
				gc->data[line][i * 2]     = corners[i][0];
				gc->data[line][i * 2 + 1] = corners[i][1];
			}
			gc->tag[line][0] = fx; gc->tag[line][1] = fy; gc->tag[line][2] = fz;
		}
	}

	vec2 f = trilerp(pointInBox, floored, corners);
	out[0] = f.x;
	out[1] = f.y;
}

// ---------------- host only: turn the per-subgrid sample counts into a sorted layout + batches ----------------
#ifdef NEUREX_HOST
#include <vector>
#include <algorithm>

struct NeurexBatch { uint32_t rowStart; uint32_t rows; };   // rowStart is always a multiple of 8, so a batch = whole 8-row MLP blocks

struct NeurexLayout {
	std::vector<uint32_t> cursorInit;     // per sort bucket: first sorted row of that bucket
	std::vector<uint32_t> subgridStart;   // per subgrid: first sorted row
	std::vector<uint32_t> subgridCount;   // per subgrid: number of real rows
	std::vector<NeurexBatch> batches;     // each one lies inside a single subgrid and has <= batchRows rows
	uint32_t totalRows = 0;               // including padding
};

// bucketCounts has NUM_SORT_BUCKETS entries, ordered so that a subgrid's buckets are contiguous.
// every subgrid's rows start on a multiple of 8 (the MLP works on 8 rows per block, and this keeps two batches from sharing a block).
// the few padding rows in between are never read back
static inline NeurexLayout neurexBuildLayout(const std::vector<uint32_t>& bucketCounts, uint32_t batchRows) {
	NeurexLayout out;
	const int perSubgrid = NUM_SORT_BUCKETS / NUM_SUBGRIDS;
	out.cursorInit.assign(NUM_SORT_BUCKETS, 0);
	out.subgridStart.assign(NUM_SUBGRIDS, 0);
	out.subgridCount.assign(NUM_SUBGRIDS, 0);
	uint32_t cursor = 0;
	for (int sid = 0; sid < NUM_SUBGRIDS; sid++) {
		uint32_t total = 0;
		for (int k = 0; k < perSubgrid; k++) {
			out.cursorInit[sid * perSubgrid + k] = cursor + total;
			total += bucketCounts[sid * perSubgrid + k];
		}
		out.subgridStart[sid] = cursor;
		out.subgridCount[sid] = total;
		for (uint32_t off = 0; off < total; off += batchRows) {
			out.batches.push_back({cursor + off, std::min(batchRows, total - off)});
		}
		cursor += (total + 7u) & ~7u;
	}
	out.totalRows = cursor;
	return out;
}
#endif

#endif
