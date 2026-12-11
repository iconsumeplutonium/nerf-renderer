#ifndef _COMMON_H_
#define _COMMON_H_

#ifndef TYPE
#define TYPE float
#endif
#include <cmath>

const int WIDTH = 800;
const int HEIGHT = 800;
const int NUM_ROWS = WIDTH * HEIGHT;
const int SAMPLES_PER_RAY = 16;

const int HASH_TABLE_SIZE = 524288;
const int FEATURES_PER_LOOKUP = 2;

//NEUREX
const int SUBGRID_RES = 4;                                  
const int NUM_SUBGRIDS   = SUBGRID_RES * SUBGRID_RES * SUBGRID_RES;
const int RH_START_LEVEL = 8;                               
const int SUBTABLE_SIZE  = HASH_TABLE_SIZE / NUM_SUBGRIDS; 
const int SORT_CELLS       = 16 / SUBGRID_RES;
const int NUM_SORT_BUCKETS = NUM_SUBGRIDS * SORT_CELLS * SORT_CELLS * SORT_CELLS;
static_assert(16 % SUBGRID_RES == 0, "SUBGRID_RES must divide the level-0 resolution (16)");
const uint32_t INVALID_ROW = 0xFFFFFFFFu;



// borrowed from the rt_raycast test's common.h
typedef struct vec3 {
	float x, y, z;
} vec3;

static inline vec3 v3(float x, float y, float z) { return {x, y, z}; }
static inline vec3 v3add(vec3 a, vec3 b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
static inline vec3 v3sub(vec3 a, vec3 b) { return v3(a.x-b.x, a.y-b.y, a.z-b.z); }
static inline vec3 v3scale(vec3 a, float s) { return v3(a.x*s, a.y*s, a.z*s); }
static inline float v3dot(vec3 a, vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline vec3 v3cross(vec3 a, vec3 b) {
	return v3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
static inline float v3index(vec3 a, int index) {
	if (index == 0) return a.x;
	if (index == 1) return a.y;
	return a.z;
}
//extra i added
typedef struct vec2 {
	float x, y;
} vec2;
static inline vec2 v2(float x, float y) { return {x, y}; }
static inline vec3 v3translate(vec3 a, float s) { return v3(a.x+s, a.y+s, a.z+s); }
static inline vec3 v3floor(vec3 a) { return v3(std::floor(a.x), std::floor(a.y), std::floor(a.z)); }
static inline vec3 v3ceil(vec3 a) { return v3translate(v3floor(a), 1.0f) ; }

// kernels 1 and 2 (count + scatter) share this one. every thread = 1 ray
typedef struct {
	uint32_t numRays;
	uint64_t rayBuffer;
	float camOrigin[3];

	uint64_t occupancyGrid;
	uint64_t rayPosEncodingPtr;   // 27 floats per ray, filled by the count kernel
	uint64_t bucketCountPtr;      // NUM_SORT_BUCKETS u32: how many samples fall in each (subgrid, level-0 voxel) bucket (count kernel fills)
	uint64_t bucketCursorPtr;     // NUM_SORT_BUCKETS u32: next free sorted row in each bucket (host initialises, scatter kernel bumps)
	uint64_t sortedPosPtr;        // 3 floats per sorted row: the sample's position in [0,1]^3
	uint64_t rowRayLookupPtr;     // per sorted row: which ray it belongs to
	uint64_t rowOfSamplePtr;      // [ray * SAMPLES_PER_RAY + sampleNum] -> sorted row, or INVALID_ROW if that sample was skipped
} sample_kernel_arg_t;

// hash encoding. every thread = rowsPerThread consecutive sorted rows (a batch window = [rowBase, rowBase + rowCount))
typedef struct {
	uint32_t rowBase;
	uint32_t rowCount;
	uint32_t rowsPerThread;
	uint32_t useGridCache;

	uint64_t sortedPosPtr;
	uint64_t lookupTable;
	uint64_t featureBuffer;
	uint64_t statsPtr;            // 2 u32: grid cache hits, misses
} encode_kernel_arg_t;

// MLP. every block = 8 rows. launched once per batch, so blockBase says where this batch starts
typedef struct {
	uint32_t totalRows;           // padded total number of sorted rows
	uint32_t blockBase;           // first 8-row block of this launch

	uint64_t rayPosEncodingPtr;
	uint64_t rowRayLookupPtr;

	uint64_t densityMLPWeightsAddr[2];
	uint64_t densityMLPBiasAddr[2];

	uint64_t densityInput;
	uint64_t densityL1Output;
	uint64_t densityL2InputScratch;
	uint64_t densityL2Output;
	uint64_t densityOutput;

	uint64_t colorMLPWeightsAddr[3];
	uint64_t colorMLPBiasAddr[3];

	uint64_t colorInput;
	uint64_t colorBuf32Ptr;
	uint64_t colorBuf16Ptr;
	uint64_t colorOut;
} tensor_kernel_arg_t;

// fused encode + MLP launch (kernel fusedKernel, host flag --fused). e = encode args (rowBase/rowCount/rowsPerThread/useGridCache unused), t = MLP args
typedef struct {
	encode_kernel_arg_t e;
	tensor_kernel_arg_t t;
	uint32_t numPairs;      // encoder/MLP CTA pairs. grid = 2 * numPairs CTAs of 8 threads
	uint32_t barrierBase;   // barrier ids barrierBase .. barrierBase + numPairs - 1
} fused_kernel_arg_t;

typedef struct {
	uint32_t numRays;
	uint64_t densityMLPOutputPtr;
	uint64_t colorMLPOutputPtr;
	uint64_t rowOfSamplePtr;

	uint64_t colorOut;
} accumulation_kernel_arg_t;

#endif