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

typedef struct {
	uint32_t numRays;
	uint64_t rayBuffer;
	float camOrigin[3];

	uint64_t lookupTable;
	uint64_t occupancyGrid;
	uint64_t featureBuffer; // densityInput in tnesor kernel args. allocated for numRows * numSamplesPerRow (max possible size possible)
	uint64_t bufferOffset;  // totalRowsAddr in the tensor kernel. this is the actual number of rows in the densityInput
	
	uint64_t rayPosEncodingPtr;
	uint64_t rowRayLookupPtr;

	uint64_t rayToSampleOffsetPtr;
	uint64_t rayToNumSamplesPtr;
} sample_point_kernel_arg_t;

typedef struct {
	// this is just bufferOffset in the sample point kernel. needed here because...idk something to do with idx or osme shit
	uint64_t totalRowsAddr; 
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

typedef struct {
	uint32_t numRays;
	uint64_t densityMLPOutputPtr;
	uint64_t colorMLPOutputPtr;

	uint64_t rayToSampleOffsetPtr;
	uint64_t rayToNumSamplesPtr;

	uint64_t colorOut;

} accumulation_kernel_arg_t;

#endif
