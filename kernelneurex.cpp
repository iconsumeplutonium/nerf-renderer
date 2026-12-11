#include <vx_spawn2.h>
#include <math.h>
#include "common_neurex.h"
#include "neurex.h"
#include <vx_tensor.h>
#include <vx_intrinsics.h>

#ifndef VX_CFG_NUM_THREADS
#define VX_CFG_NUM_THREADS 8
#endif


namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::fp16, vt::fp32, false, 8, 0>;
static_assert(VX_CFG_NUM_THREADS == 8, "tensor kernel assumes 8 threads per warp");

const float near = 2.0f;
const float far = 6.0f;
const float step = (far - near) / (float) SAMPLES_PER_RAY;

// some bullshit to turn an fp32 float into fp16
// needed because inputs to tensor core need to be fp16 
static inline uint16_t fp32tofp16(float x) {
    _Float16 h = (_Float16)x;
    uint16_t bits;
    __builtin_memcpy(&bits, &h, 2);
    return bits;
}

// looks up ndc point in the 128^3 grid, and returns the occupied bit
static inline bool isCellOccupied(const uint8_t* grid, vec3& ndc) {
    uint32_t cx = (uint32_t)(ndc.x * 128.0f);
    uint32_t cy = (uint32_t)(ndc.y * 128.0f);
    uint32_t cz = (uint32_t)(ndc.z * 128.0f);
    if (cx > 127u) cx = 127u;
    if (cy > 127u) cy = 127u;
    if (cz > 127u) cz = 127u;

	uint32_t cell = cx + 128u * (cy + 128u * cz);
	return (grid[cell >> 3] >> (cell & 7u)) & 1u;
}

// is sample number `sampleNum` of this ray inside the scene box AND in an occupied cell? if so, ndc = its position in [0,1]^3
static inline bool getSample(const vec3& origin, const vec3& direction, int sampleNum, const uint8_t* occupancyGrid, vec3& ndc) {
	// the middle of each interval:  2 (near plane) |--s0--|--s1--|--s2--| ... 6 (far plane), so first sample is half a step in
	float t = near + (sampleNum * step + (step / 2.0f));
	vec3 samplePoint = v3add(origin, v3scale(direction, t));

	// check if it is in the box
	vec3 scaledPoint = v3scale(samplePoint, 1.0f/3.0f);
	if (scaledPoint.x < -0.5f || scaledPoint.y < -0.5f || scaledPoint.z < -0.5f || scaledPoint.x > 0.5f || scaledPoint.y > 0.5f || scaledPoint.z > 0.5f) {
		return false;
	}
	// add 0.5 so the point is in [0, 1] on all axes
	ndc = v3translate(scaledPoint, 0.5f);
	return isCellOccupied(occupancyGrid, ndc);
}

/*
NeuRex-style pipeline (kernel 1 -> 2 -> 3 -> 4 -> 5):

  1 sampleCountKernel    per ray: find the sample points, count how many land in each (subgrid, level-0 voxel) bucket
     (host reads the counts, makes a prefix sum, and splits the work into batches, one or more per subgrid)
  2 sampleScatterKernel  per ray: write each sample point into its slot in a matrix that is SORTED BY SUBGRID (then by level-0 voxel)
  3 encodeKernel         per batch: hash encoding. every batch is inside one subgrid, so the fine levels only touch
                         that subgrid's slice of the table (a "subtable"), and coarse levels go through the grid cache
  4 tensor_kernel_main   per batch: the MLP. batch i can run while batch i+1 is being encoded (host pipelines them)
  5 accumulation_kernel  per ray: alpha-blend that ray's samples (found through rowOfSample, since a ray's samples are
                         no longer next to each other after sorting)
*/

// every thread in this kernel maps to 1 ray
__kernel void sampleCountKernel(sample_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	const float* rayBufferPtr    = reinterpret_cast<float*>(arg->rayBuffer);
	const uint8_t* occupancyGrid = reinterpret_cast<uint8_t*>(arg->occupancyGrid);
	float* rayPosEncoding        = reinterpret_cast<float*>(arg->rayPosEncodingPtr) + (27 * idx);
	uint32_t* bucketCount        = reinterpret_cast<uint32_t*>(arg->bucketCountPtr);
	uint32_t* rowOfSample        = reinterpret_cast<uint32_t*>(arg->rowOfSamplePtr) + (SAMPLES_PER_RAY * idx);

	vec3 origin = v3(arg->camOrigin[0], arg->camOrigin[1], arg->camOrigin[2]);
	vec3 direction = v3(rayBufferPtr[idx * 3], rayBufferPtr[idx * 3 + 1], rayBufferPtr[idx * 3 + 2]);

	rayPosEncoding[0] = direction.x;
	rayPosEncoding[1] = direction.y;
	rayPosEncoding[2] = direction.z;
	for (int i = 0; i < 4; i++) {
		float freq = (float)(1 << i);   // 1, 2, 4, 8
		int base = 6*i + 3;
		rayPosEncoding[base + 0] = sinf(freq * direction.x);
		rayPosEncoding[base + 1] = sinf(freq * direction.y);
		rayPosEncoding[base + 2] = sinf(freq * direction.z);
		rayPosEncoding[base + 3] = cosf(freq * direction.x);
		rayPosEncoding[base + 4] = cosf(freq * direction.y);
		rayPosEncoding[base + 5] = cosf(freq * direction.z);
	}

	for (int sampleNum = 0; sampleNum < SAMPLES_PER_RAY; sampleNum++) {
		rowOfSample[sampleNum] = INVALID_ROW;   // the scatter kernel overwrites the ones that are real

		vec3 ndcPoint;
		if (!getSample(origin, direction, sampleNum, occupancyGrid, ndcPoint)) continue;
		__atomic_fetch_add(&bucketCount[neurexSortBucket(ndcPoint)], 1u, __ATOMIC_SEQ_CST);
	}
}

// every thread in this kernel maps to 1 ray
__kernel void sampleScatterKernel(sample_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	const float* rayBufferPtr    = reinterpret_cast<float*>(arg->rayBuffer);
	const uint8_t* occupancyGrid = reinterpret_cast<uint8_t*>(arg->occupancyGrid);
	uint32_t* bucketCursor       = reinterpret_cast<uint32_t*>(arg->bucketCursorPtr);
	float* sortedPos             = reinterpret_cast<float*>(arg->sortedPosPtr);
	uint32_t* rowRayLookup       = reinterpret_cast<uint32_t*>(arg->rowRayLookupPtr);
	uint32_t* rowOfSample        = reinterpret_cast<uint32_t*>(arg->rowOfSamplePtr) + (SAMPLES_PER_RAY * idx);

	vec3 origin = v3(arg->camOrigin[0], arg->camOrigin[1], arg->camOrigin[2]);
	vec3 direction = v3(rayBufferPtr[idx * 3], rayBufferPtr[idx * 3 + 1], rayBufferPtr[idx * 3 + 2]);

	for (int sampleNum = 0; sampleNum < SAMPLES_PER_RAY; sampleNum++) {
		vec3 ndcPoint;
		if (!getSample(origin, direction, sampleNum, occupancyGrid, ndcPoint)) continue;

		// claim the next free row inside this sample's (subgrid, level-0 voxel) bucket. only atomicity is guaranteed, not order,
		// which is fine because every row carries its own ray number and rowOfSample remembers where each sample went
		uint32_t row = __atomic_fetch_add(&bucketCursor[neurexSortBucket(ndcPoint)], 1u, __ATOMIC_SEQ_CST);
		sortedPos[row * 3]     = ndcPoint.x;
		sortedPos[row * 3 + 1] = ndcPoint.y;
		sortedPos[row * 3 + 2] = ndcPoint.z;
		rowRayLookup[row]      = idx;
		rowOfSample[sampleNum] = row;
	}
}

// multi-resolution hash encoding for one batch of rows (all in the same subgrid when the host batches per subgrid).
// every thread handles rowsPerThread consecutive rows. It goes LEVEL BY LEVEL over those rows (like the paper), so
//  - levels >= RH_START_LEVEL: all lookups for these rows stay inside one subtable (the "subgrid buffer" data)
//  - levels <  RH_START_LEVEL: the per-thread grid cache is cleared once per level and reused across the thread's rows
__kernel void encodeKernel(encode_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t first = tid * arg->rowsPerThread;
	if (first >= arg->rowCount) return;
	uint32_t n = arg->rowCount - first;
	if (n > arg->rowsPerThread) n = arg->rowsPerThread;
	if (n > NEUREX_MAX_RPT) n = NEUREX_MAX_RPT;
	const uint32_t row0 = arg->rowBase + first;

	const float* sortedPos   = reinterpret_cast<float*>(arg->sortedPosPtr) + (row0 * 3);
	const float* lookupTable = reinterpret_cast<float*>(arg->lookupTable);
	uint16_t* featureBuffer  = reinterpret_cast<uint16_t*>(arg->featureBuffer) + (row0 * 32);

	vec3 pos[NEUREX_MAX_RPT];
	uint32_t sid[NEUREX_MAX_RPT];
	for (uint32_t r = 0; r < n; r++) {
		pos[r] = v3(sortedPos[r * 3], sortedPos[r * 3 + 1], sortedPos[r * 3 + 2]);
		sid[r] = neurexSubgridId(pos[r]);
	}

	NeurexGridCache gc;
	uint32_t hits = 0, misses = 0;
	for (int level = 0; level < 16; level++) {
		const float* table = lookupTable + ((size_t)HASH_TABLE_SIZE * 2 * level);
		const bool useCache = arg->useGridCache && level < RH_START_LEVEL;
		if (useCache) neurexGridCacheClear(&gc);

		for (uint32_t r = 0; r < n; r++) {
			float f[2];
			neurexEncodeLevel(table, level, sid[r], pos[r], useCache ? &gc : nullptr, &hits, &misses, f);
			featureBuffer[r * 32 + (level * 2)]     = fp32tofp16(f[0]);
			featureBuffer[r * 32 + (level * 2 + 1)] = fp32tofp16(f[1]);
		}
	}

	if (arg->useGridCache) {
		uint32_t* stats = reinterpret_cast<uint32_t*>(arg->statsPtr);
		__atomic_fetch_add(&stats[0], hits, __ATOMIC_SEQ_CST);
		__atomic_fetch_add(&stats[1], misses, __ATOMIC_SEQ_CST);
	}
}

// The MLP for ONE tile of 8 sorted rows (block number blk, global). one warp (8 threads) runs it, lane = the thread's row inside the tile.
// Shared by tensor_kernel_main (one launch per batch) and fusedKernel (consumer warp).
static inline void mlpTile(const tensor_kernel_arg_t* __UNIFORM__ arg, uint32_t blk, uint32_t lane) {
	const uint32_t totalRows = arg->totalRows;
	vx_fence();

	const uint16_t* densityW0 = reinterpret_cast<uint16_t*>(arg->densityMLPWeightsAddr[0]);
	const uint16_t* densityW1 = reinterpret_cast<uint16_t*>(arg->densityMLPWeightsAddr[1]);
	const float* densityB0    = reinterpret_cast<float*>   (arg->densityMLPBiasAddr[0]);
	const float* densityB1    = reinterpret_cast<float*>   (arg->densityMLPBiasAddr[1]);

	uint16_t* densityInput    = reinterpret_cast<uint16_t*>(arg->densityInput)          + blk * 8 * 32;
	float*    densityL1Output = reinterpret_cast<float*>   (arg->densityL1Output)       + blk * 8 * 64;
	uint16_t* densityL2Input  = reinterpret_cast<uint16_t*>(arg->densityL2InputScratch) + blk * 8 * 64;
	float*    densityL2Output = reinterpret_cast<float*>   (arg->densityL2Output)       + blk * 8 * 16;
	float*    densityOutput   = reinterpret_cast<float*>   (arg->densityOutput)         + blk * 8 * 16;

	const uint16_t* colorW0   = reinterpret_cast<uint16_t*>(arg->colorMLPWeightsAddr[0]);
	const float*    colorB0   = reinterpret_cast<float*>   (arg->colorMLPBiasAddr[0]);
	const uint16_t* colorW1   = reinterpret_cast<uint16_t*>(arg->colorMLPWeightsAddr[1]);
	const float*    colorB1   = reinterpret_cast<float*>   (arg->colorMLPBiasAddr[1]);
	const uint16_t* colorW2   = reinterpret_cast<uint16_t*>(arg->colorMLPWeightsAddr[2]);
	const float*    colorB2   = reinterpret_cast<float*>   (arg->colorMLPBiasAddr[2]);

	uint16_t* colorInput      = reinterpret_cast<uint16_t*>(arg->colorInput) + (blk * 8 * 64);
	float*    colorBuf32      = reinterpret_cast<float*>   (arg->colorBuf32Ptr) + (blk * 8 * 64);
	uint16_t* colorBuf16      = reinterpret_cast<uint16_t*>(arg->colorBuf16Ptr) + (blk * 8 * 64);
	float*    colorOutput     = reinterpret_cast<float*>   (arg->colorOut);

	float* rayPosEncoding     = reinterpret_cast<float*>(arg->rayPosEncodingPtr);
	uint32_t* rowRayLookup    = reinterpret_cast<uint32_t*>(arg->rowRayLookupPtr);

	uint32_t row = blk * 8 + lane;
	// colorOutput[row * 3] = 7000.0f + lane;   // first line after `row` is computed
	uint32_t rayIndex = (row < totalRows) ? rowRayLookup[row] : 0;

	// multiply input matrix by density layer 1
	ctx::fragment_a   fragA;
	ctx::fragment_b   fragB;
	ctx::fragment_acc fragC;
	for (size_t n = 0; n < 64; n += ctx::tileN) {
		ctx::fill_fragment(fragC, 0);
		for (size_t k = 0; k < 32; k += ctx::tileK) {
			ctx::load_matrix_sync(fragA, densityInput + k, 32);
			ctx::load_matrix_sync<vt::col_major>(fragB, densityW0 + n * 32 + k, 32);
			ctx::mma_sync(fragC, fragA, fragB, fragC);
		}
		ctx::store_matrix_sync(densityL1Output + n, fragC, 64);
	}
	vx_fence();

	// add bias, do relu
	for (int i = 0; i < 64; i++) {
		densityL2Input[lane * 64 + i] = fp32tofp16(fmaxf(densityL1Output[lane * 64 + i] + densityB0[i], 0.0f));
	}
	vx_fence();

	// density layer 2
	for (size_t n = 0; n < 16; n += ctx::tileN) {
		ctx::fill_fragment(fragC, 0);
		for (size_t k = 0; k < 64; k += ctx::tileK) {
			ctx::load_matrix_sync(fragA, densityL2Input + k, 64);
			ctx::load_matrix_sync<vt::col_major>(fragB, densityW1 + n * 64 + k, 64);
			ctx::mma_sync(fragC, fragA, fragB, fragC);
		}
		ctx::store_matrix_sync(densityL2Output + n, fragC, 16);
	}
	vx_fence();

	for (int i = 0; i < 16; i++) {
		densityOutput[lane * 16 + i] = densityL2Output[lane * 16 + i] + densityB1[i];
	}
	vx_fence();

	// set up color input matrix (8x64)
	for (int i = 0; i < 16; i++) {
		colorInput[lane * 64 + i] = fp32tofp16(densityOutput[lane * 16 + i]); // read the output and add bias to lat densy layer
	}
	for (int i = 0; i < 27; i++) {
		colorInput[lane * 64 + 16 + i] = fp32tofp16(rayPosEncoding[rayIndex * 27 + i]);
	}
	for (int i = 43; i < 48; i++) {
		colorInput[lane * 64 + i] = 0;
	}

	vx_fence();

	// color layer 0: (8x48 * 48x64)
	for (size_t n = 0; n < 64; n += ctx::tileN) {
		ctx::fill_fragment(fragC, 0);
		for (size_t k = 0; k < 48; k += ctx::tileK) {
			ctx::load_matrix_sync(fragA, colorInput + k, 64);
			ctx::load_matrix_sync<vt::col_major>(fragB, colorW0 + n * 48 + k, 48);
			ctx::mma_sync(fragC, fragA, fragB, fragC);
		}
		ctx::store_matrix_sync(colorBuf32 + n, fragC, 64);
	}
	vx_fence();
	// add bias, do relu
	for (int i = 0; i < 64; i++) {
		colorBuf16[lane * 64 + i] = fp32tofp16(fmaxf(colorBuf32[lane * 64 + i] + colorB0[i], 0.0f));
	}
	vx_fence();

	// color layer 1 (8x64 * 64x64)
	for (size_t n = 0; n < 64; n += ctx::tileN) {
		ctx::fill_fragment(fragC, 0);
		for (size_t k = 0; k < 64; k += ctx::tileK) {
			ctx::load_matrix_sync(fragA, colorBuf16 + k, 64);
			ctx::load_matrix_sync<vt::col_major>(fragB, colorW1 + n * 64 + k, 64);
			ctx::mma_sync(fragC, fragA, fragB, fragC);
		}
		ctx::store_matrix_sync(colorBuf32 + n, fragC, 64);
	}
	vx_fence();

	// relua nd bias
	for (int i = 0; i < 64; i++) {
		colorBuf16[lane * 64 + i] = fp32tofp16(fmaxf(colorBuf32[lane * 64 + i] + colorB1[i], 0.0f));
	}
	vx_fence();

	// color layer 2 (8x64 * 64x8)
	for (size_t n = 0; n < 8; n += ctx::tileN) {
		ctx::fill_fragment(fragC, 0);
		for (size_t k = 0; k < 64; k += ctx::tileK) {
			ctx::load_matrix_sync(fragA, colorBuf16 + k, 64);
			ctx::load_matrix_sync<vt::col_major>(fragB, colorW2 + n * 64 + k, 64);
			ctx::mma_sync(fragC, fragA, fragB, fragC);
		}
		ctx::store_matrix_sync(colorBuf32 + n, fragC, 8);
	}
	vx_fence();

	// bias + sigmoid but only for the real rows and not the fake padded ones
	if (row < totalRows) {
		for (int c = 0; c < 3; c++) {
			float x = colorBuf32[lane * 8 + c] + colorB2[c];
			colorOutput[row * 3 + c] = 1.0f / (1.0f + expf(-x));
		}
	}
}

// every thread in this kernel maps to 1 row of the sorted feature matrix (8 rows per block)
__kernel void tensor_kernel_main(tensor_kernel_arg_t* __UNIFORM__ arg) {
	// this kernel is launched once per batch. blockBase makes block indices global, so the scratch buffers
	// (indexed per block) never overlap between batches, even if two batches are in flight at once
	const uint32_t blk = arg->blockBase + blockIdx.x;
	if (blk * 8 >= arg->totalRows) return;
	mlpTile(arg, blk, threadIdx.x);
}

// ---------------------------------------------------------------------------------------------------------
// FUSED PRODUCER / CONSUMER KERNEL (--fused). real pipelining inside ONE launch.
// grid = 2 * numPairs CTAs of 8 threads (1 warp each). The simx build has 1 core x 4 warps, so use numPairs = 2 (all 4 CTAs resident).
//   CTA 2p     = encoder  of pair p
//   CTA 2p + 1 = MLP      of pair p
// pair p owns tiles p, p + numPairs, p + 2*numPairs, ... (a tile = 8 consecutive sorted rows). Lockstep, one barrier per step:
//   step s: encoder encodes tile s          |  MLP runs tile s-1 (encoded in the previous step)
// so the encoding of tile s overlaps the MLP of tile s-1. Both warps run myTiles + 1 steps, then everything is drained.
// The grid cache is not used here (one row per thread), so no stats are written.
// Barrier ids barrierBase + pair must not clash with ids that vx_spawn2 uses (it uses the CTA id). NUM_BARRIERS is 8.
// ---------------------------------------------------------------------------------------------------------
static inline void encodeTile(const encode_kernel_arg_t* __UNIFORM__ arg, uint32_t tile, uint32_t lane) {
	const uint32_t row = tile * 8 + lane;
	const float* sortedPos   = reinterpret_cast<float*>(arg->sortedPosPtr) + (row * 3);
	const float* lookupTable = reinterpret_cast<float*>(arg->lookupTable);
	uint16_t* featureBuffer  = reinterpret_cast<uint16_t*>(arg->featureBuffer) + (row * 32);

	vec3 pos = v3(sortedPos[0], sortedPos[1], sortedPos[2]);
	uint32_t sid = neurexSubgridId(pos);
	uint32_t hits = 0, misses = 0;
	for (int level = 0; level < 16; level++) {
		const float* table = lookupTable + ((size_t)HASH_TABLE_SIZE * 2 * level);
		float f[2];
		neurexEncodeLevel(table, level, sid, pos, nullptr, &hits, &misses, f);
		featureBuffer[level * 2]     = fp32tofp16(f[0]);
		featureBuffer[level * 2 + 1] = fp32tofp16(f[1]);
	}
}

__kernel void fusedKernel(fused_kernel_arg_t* __UNIFORM__ arg) {
	const uint32_t numPairs   = arg->numPairs;
	const uint32_t pair       = blockIdx.x >> 1;
	const bool     isEncoder  = (blockIdx.x & 1u) == 0;
	const uint32_t lane       = threadIdx.x;
	const uint32_t totalTiles = arg->t.totalRows / 8;
	const uint32_t myTiles    = (totalTiles > pair) ? (totalTiles - pair + numPairs - 1) / numPairs : 0;
	const int      barrierId  = (int)(arg->barrierBase + pair);

	// every warp of the pair runs the same number of steps, so the barrier always has both of them
	for (uint32_t s = 0; s <= myTiles; s++) {
		if (isEncoder) {
			if (s < myTiles) encodeTile(&arg->e, pair + s * numPairs, lane);
		} else {
			if (s > 0) mlpTile(&arg->t, pair + (s - 1) * numPairs, lane);
		}
		vx_fence();            // make this step's writes visible ...
		vx_barrier(barrierId, 2);   // ... then wait for the other warp of the pair
	}
}

// every thread in this one is also 1 ray
__kernel void accumulation_kernel_main(accumulation_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	const float*    densityBuffer = reinterpret_cast<float*>(arg->densityMLPOutputPtr);
	const float*    colorBuffer   = reinterpret_cast<float*>(arg->colorMLPOutputPtr);
	const uint32_t* rowOfSample   = reinterpret_cast<uint32_t*>(arg->rowOfSamplePtr) + (SAMPLES_PER_RAY * idx);
	float* colorOutput            = reinterpret_cast<float*>(arg->colorOut);

	float accumulatedTransmittance = 1.0f;
	vec3 color = v3(0.0f, 0.0f, 0.0f);

	// samples were sorted by subgrid, so this ray's samples are scattered through the buffers.
	// walk them in sample order (near to far) through rowOfSample. INVALID_ROW = that sample was skipped
	for (int s = 0; s < SAMPLES_PER_RAY; s++) {
		uint32_t row = rowOfSample[s];
		if (row == INVALID_ROW) continue;

		float density = expf(densityBuffer[row * 16]);
		float alpha = 1.0f - expf(-density * step);
		float weight = accumulatedTransmittance * alpha;
		accumulatedTransmittance *= (1.0f - alpha);

		vec3 predictedColor = v3(colorBuffer[row * 3], colorBuffer[row * 3 + 1], colorBuffer[row * 3 + 2]);
		color = v3add(color, v3scale(predictedColor, weight));

		if (accumulatedTransmittance < 10e-4) break;
	}

	vec3 backgroundBullshit = v3(accumulatedTransmittance, accumulatedTransmittance, accumulatedTransmittance);
	color = v3add(color, backgroundBullshit);

	colorOutput[idx * 3]     = color.x;
	colorOutput[idx * 3 + 1] = color.y;
	colorOutput[idx * 3 + 2] = color.z;
}