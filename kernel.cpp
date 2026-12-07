#include <vx_spawn2.h>
#include <math.h>
#include "common.h"
#include <vx_tensor.h>
#include <vx_intrinsics.h>

#ifndef VX_CFG_NUM_THREADS
#define VX_CFG_NUM_THREADS 8
#endif


namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::fp16, vt::fp32, false, 8, 0, vt::ldst_matrix_enabled>;
static_assert(VX_CFG_NUM_THREADS == 8, "tensor kernel assumes 8 threads per warp");

static constexpr uint32_t resolutions[16] = {16, 22, 30, 42, 58, 80, 111, 153, 212, 294, 406, 561, 776, 1072, 1482, 2048};

#define c000 0
#define c001 1
#define c010 2
#define c011 3
#define c100 4
#define c101 5
#define c110 6
#define c111 7

const float near = 2.0f;
const float far = 6.0f;
const float step = (far - near) / (float) SAMPLES_PER_RAY;

// called that because otherwise this shit gets confused between this function and std::lerp
inline float myLerp(float a, float b, float p) {
	return (1.0f - p) * a + p * b; 
}

inline vec2 v2lerp(vec2 a, vec2 b, float t) {
	return {myLerp(a.x, b.x, t), myLerp(a.y, b.y, t)};
}

inline vec2 v2lerp(float a[2], float b[2], float t) {
	return {myLerp(a[0], b[0], t), myLerp(a[1], b[1], t)};
}


// adapted from https://en.wikipedia.org/wiki/Trilinear_interpolation#Formulation
inline vec2 trilerp(const vec3& p, const vec3& floorP, float features[][2]) {
	vec3 fractional = v3sub(p, floorP);

	vec2 c00 = v2lerp(features[c000], features[c100], fractional.x);
	vec2 c01 = v2lerp(features[c001], features[c101], fractional.x);
	vec2 c10 = v2lerp(features[c010], features[c110], fractional.x);
	vec2 c11 = v2lerp(features[c011], features[c111], fractional.x);

	vec2 c0 = v2lerp(c00, c10, fractional.y);
	vec2 c1 = v2lerp(c01, c11, fractional.y);

	return v2lerp(c0, c1, fractional.z);
}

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

// eveyr thead in this kernel maps to 1 ray
__kernel void samplePointKernel(sample_point_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	const float* rayBufferPtr    = reinterpret_cast<float*>(arg->rayBuffer);
	float* lookupTablePtr        = reinterpret_cast<float*>(arg->lookupTable);
	uint16_t* featureBufferPtr   = reinterpret_cast<uint16_t*>(arg->featureBuffer);
	uint32_t* sharedOffsetNumber = reinterpret_cast<uint32_t*>(arg->bufferOffset);
	uint8_t* occupancyGrid       = reinterpret_cast<uint8_t*>(arg->occupancyGrid);
	float* rayPosEncoding        = reinterpret_cast<float*>(arg->rayPosEncodingPtr) + (27 * idx);
	uint32_t* rowRayLookup       = reinterpret_cast<uint32_t*>(arg->rowRayLookupPtr);
	uint32_t* rayToSampleOffset  = reinterpret_cast<uint32_t*>(arg->rayToSampleOffsetPtr);
	uint32_t* rayToNumSamples    = reinterpret_cast<uint32_t*>(arg->rayToNumSamplesPtr);

	vec3 origin = v3(arg->camOrigin[0], arg->camOrigin[1], arg->camOrigin[2]);
	vec3 direction = v3(		
		rayBufferPtr[idx * 3],    
		rayBufferPtr[idx * 3 + 1],
		rayBufferPtr[idx * 3 + 2] 
	);
	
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


	// thi loop first counts up how many samples are in the box for htis ray, so we can claim that much space int he buffre
	int numSamplesInBox = 0;
	for (int sampleNum = 0; sampleNum < SAMPLES_PER_RAY; sampleNum++) {
		float t = near + (sampleNum * step + (step / 2.0f));
		vec3 samplePoint = v3add(origin, v3scale(direction, t));

		// check if it sin the box
		vec3 scaledPoint = v3scale(samplePoint, 1.0f/3.0f);
		if (scaledPoint.x < -0.5f || scaledPoint.y < -0.5f || scaledPoint.z < -0.5f || scaledPoint.x > 0.5f || scaledPoint.y > 0.5f || scaledPoint.z > 0.5f) {
			continue;
		}

		vec3 ndcPoint = v3translate(scaledPoint, 0.5f);
		if (!isCellOccupied(occupancyGrid, ndcPoint)) continue;

		numSamplesInBox++;
	}

	/*
	this thread needs to claim (32 floats * number of samples) continguous floats in memory 
	there is a shared offset, shared between all threads. after weve counted the number of samples per thread and know
	how much to claim, we atomically increment the offset number by that amount. 
	note that this only guarantees atomicity, not ordering, so its not guaranteed that it goes thread 0 then 1 then 2, etc


	bufferOffset
	↓
	|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||  <--- the buffer



	first thread 0 atomically claims, say 2 sample points * 32. it gets bufferOffset's current value (0) and increments it to 0 + 2x32 = 64.
	          bufferOffset
	    2x32      ↓
	|-------------|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||  <--- the buffer
	   thread 0 



	next, another thread (say thread 2) atomically claims, say 4 sample points * 32. 
	it gets bufferOffset's current (64), and atomically increments to 64 + 4x32 = 192. 
	                                        bufferOffset
	    2x32              4x32                  ↓
	|-------------|-----------------------------|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||  <--- the buffer
	   thread 0           thread 2	



	next, another thread (say thread 1) atomically claims, say 2 sample points * 32
	it gets bufferOffset's current (192), and atomically increments to 192 + 2x32 = 256
	                                                                bufferOffset
	    2x32              4x32                          2x32            ↓	
	|-------------|-----------------------------|-----------------------|||||||||||||||||||||||||||||||||||||||||||  <--- the buffer
	   thread 0           thread 2                      thread 1

	
	
	so the offsets are
	t0 = 0
	t2 = 64
	t1 = 192

	Each thread can write its sample features starting from those offsets
	
	The kernel after this one, the tensor kernel, maps 1 thread per row. So each thread 
	needs to indicate which row of the matrix corresponds to which ray. At the moment the matrix looks like this
	---------------------------------------
	row 0: ray 0, sample 0's 32-elem vector
	row 1: ray 0, sample 1's 32-elem vector
	---------------------------------------
	row 2: ray 2, sample 0's 32-elem vector
	row 3: ray 2, sample 1's 32-elem vector
	row 4: ray 2, sample 2's 32-elem vector
	row 5: ray 2, sample 3's 32-elem vector
	---------------------------------------
	row 6: ray 1, sample 0's 32-elem vector
	row 7: ray 1, sample 1's 32-elem vector
	---------------------------------------

	We need a way to create a mapping from row number to which ray it corresponds to. To do this each thread divides its buffer offset by 32 to get
	t0 = 0   / 32 = 0
	t2 = 64  / 32 = 2
	t1 = 192 / 32 = 6

	Then, it can write the ray number in that slot. 

	row number  0 1 2 3 4 5 6 7 
	ray number  0 0 2 2 2 2 1 1

	why do we need a way to map row number to ray number? In the tensor kernel, each thread is mapped to 1 row of this matrix. 
	Each row is passed into the density MLP to get 1 density vector per 1 row. 
	For the color MLP evaluation, each of those threads needs to append the density vector for each row with that row's camera ray encoding. 
	So each tensor kernel needs to know what ray each sample belongs to. 	
	*/

	// this function atomically fetches the current valye of sharedOffsetNumber, and then atomically adds numSamples*32 to it
	int bufferOffset = __atomic_fetch_add(sharedOffsetNumber, numSamplesInBox * 32, __ATOMIC_SEQ_CST);
	uint16_t* featureBuffer = featureBufferPtr + bufferOffset;
	for (int i = 0; i < numSamplesInBox; i++) {
		rowRayLookup[bufferOffset / 32 + i] = idx;
	}

	/*
	whatever order in which the threads here write to memory is the same order that each thread's sample points's predicted density and color will be 
	so when kernel 3 does the accumulation, it needs to know, for a ray i, where is that ray's density and color
	so we need to store that in these buffers. 
	going back to the last eample, 
	t0 = 0   / 32 = 0
	t2 = 64  / 32 = 2
	t1 = 192 / 32 = 6

	so rayToSampleOffset[2] = 2, and rayToNumSamples[2] = 4, which means Ray 2 is offset by 2 in the buffers, and has 4 sample points.
	*/
	rayToSampleOffset[idx] = bufferOffset / 32;
	rayToNumSamples[idx]   = numSamplesInBox;

	int row = 0; // like sampleNum, but only counts pointsin the box
	for (int sampleNum = 0; sampleNum < SAMPLES_PER_RAY; sampleNum++) {
		// the middle of each interval
		// 2 (near plane)                                                                 6 (far plane)
		//        |----------|----------|----------|----------|----------|----------|----------|
		//             ^          ^          ^
		// first sample offset    all subsequent steps are 1 full step away.
		// the first step is offset by half a step
		// -----
		// thus, sampleNum*step gets the start of the interval, then you offset by half a step. 
		// then you add near, so that it starts at the near plane, and goes to the far plane
		float t = near + (sampleNum * step + (step / 2.0f));
		vec3 samplePoint = v3add(origin, v3scale(direction, t));

		// check if it sin the box
		vec3 scaledPoint = v3scale(samplePoint, 1.0f/3.0f);
		if (scaledPoint.x < -0.5f || scaledPoint.y < -0.5f || scaledPoint.z < -0.5f || scaledPoint.x > 0.5f || scaledPoint.y > 0.5f || scaledPoint.z > 0.5f) {
			continue;
		}


		// add 0.5 so the point is in [0, 1] on all axes
		vec3 ndcPoint = v3translate(scaledPoint, 0.5f);
		if (!isCellOccupied(occupancyGrid, ndcPoint)) continue;
		
		// float features[32];
		for (int level = 0; level < 16; level++) {
			vec3 pointInBox = v3scale(ndcPoint, resolutions[level]);  
			float* baseTablePtr = lookupTablePtr + (524288 * 2 * level);

			uint32_t flooredx = (uint32_t) pointInBox.x;
			uint32_t flooredy = (uint32_t) pointInBox.y;
			uint32_t flooredz = (uint32_t) pointInBox.z;
			vec3 floored = v3((float)flooredx, (float)flooredy, (float)flooredz);
			// the 8 corners are gonna be either floor(x) or ceil(x), floor(y) or ceil(y), floor(z) or ceil(z)
			// precompute the hashes of the floor and ceil of x y and z and store them in this array
			uint32_t hashes[3][2] = {
				{flooredx,                flooredx + 1               },
				{flooredy * 2654435761u, (flooredy + 1) * 2654435761u},
				{flooredz * 805459861u , (flooredz + 1) * 805459861u },
			};
			float temp[8][2];

			// goes from 000 to 111 in binary, which represents the corners
			// if the bit is 0, use the floor, if the bit is 1, use the ceil
			for (int i = 0; i < 8; i++) { 
				int vertx = ((i >> 2) & 1);
				int verty = ((i >> 1) & 1);
				int vertz = ((i     ) & 1);
				
				//                       x                  y                  z     (vertxyz is either 0 or 1, or floor/ceil)   
				uint32_t index = (hashes[0][vertx] ^ hashes[1][verty] ^ hashes[2][vertz]) & 524287u;
	
				// look up
				float feature1 = *(baseTablePtr + (index * 2));
				float feature2 = *(baseTablePtr + (index * 2 + 1));

				temp[i][0] = feature1;
				temp[i][1] = feature2;
			}
			
			// trilinear lerp
			vec2 featureForSample = trilerp(pointInBox, floored, temp);
			featureBuffer[row * 32 + (level * 2)] = fp32tofp16(featureForSample.x);
			featureBuffer[row * 32 + (level * 2 + 1)] = fp32tofp16(featureForSample.y);
		}
		
		row++;
	}	
}

// every thread in this kernel masp to 1 row of the 
__kernel void tensor_kernel_main(tensor_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t totalRows = *reinterpret_cast<uint32_t*>(arg->totalRowsAddr) / 32;
	if (blockIdx.x * 8 >= totalRows) return;
	vx_fence();

	const uint16_t* densityW0 = reinterpret_cast<uint16_t*>(arg->densityMLPWeightsAddr[0]);
	const uint16_t* densityW1 = reinterpret_cast<uint16_t*>(arg->densityMLPWeightsAddr[1]);
	const float* densityB0    = reinterpret_cast<float*>   (arg->densityMLPBiasAddr[0]);
	const float* densityB1    = reinterpret_cast<float*>   (arg->densityMLPBiasAddr[1]);

	uint16_t* densityInput    = reinterpret_cast<uint16_t*>(arg->densityInput)          + blockIdx.x * 8 * 32;
	float*    densityL1Output = reinterpret_cast<float*>   (arg->densityL1Output)       + blockIdx.x * 8 * 64;
	uint16_t* densityL2Input  = reinterpret_cast<uint16_t*>(arg->densityL2InputScratch) + blockIdx.x * 8 * 64;
	float*    densityL2Output = reinterpret_cast<float*>   (arg->densityL2Output)       + blockIdx.x * 8 * 16;
	float*    densityOutput   = reinterpret_cast<float*>   (arg->densityOutput)         + blockIdx.x * 8 * 16;

	const uint16_t* colorW0   = reinterpret_cast<uint16_t*>(arg->colorMLPWeightsAddr[0]);
	const float*    colorB0   = reinterpret_cast<float*>   (arg->colorMLPBiasAddr[0]);
	const uint16_t* colorW1   = reinterpret_cast<uint16_t*>(arg->colorMLPWeightsAddr[1]);
	const float*    colorB1   = reinterpret_cast<float*>   (arg->colorMLPBiasAddr[1]);
	const uint16_t* colorW2   = reinterpret_cast<uint16_t*>(arg->colorMLPWeightsAddr[2]);
	const float*    colorB2   = reinterpret_cast<float*>   (arg->colorMLPBiasAddr[2]);

	uint16_t* colorInput      = reinterpret_cast<uint16_t*>(arg->colorInput) + (blockIdx.x * 8 * 64);
	float*    colorBuf32      = reinterpret_cast<float*>   (arg->colorBuf32Ptr) + (blockIdx.x * 8 * 64);
	uint16_t* colorBuf16      = reinterpret_cast<uint16_t*>(arg->colorBuf16Ptr) + (blockIdx.x * 8 * 64);
	float*    colorOutput     = reinterpret_cast<float*>   (arg->colorOut);

	float* rayPosEncoding     = reinterpret_cast<float*>(arg->rayPosEncodingPtr);
	uint32_t* rowRayLookup    = reinterpret_cast<uint32_t*>(arg->rowRayLookupPtr);

	uint32_t row = blockIdx.x * 8 + threadIdx.x;
	// colorOutput[row * 3] = 7000.0f + threadIdx.x;   // first line after `row` is computed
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
		densityL2Input[threadIdx.x * 64 + i] = fp32tofp16(fmaxf(densityL1Output[threadIdx.x * 64 + i] + densityB0[i], 0.0f));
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
		densityOutput[threadIdx.x * 16 + i] = densityL2Output[threadIdx.x * 16 + i] + densityB1[i];
	}
	vx_fence();

	// set up color input matrix (8x64)
	for (int i = 0; i < 16; i++) {
		colorInput[threadIdx.x * 64 + i] = fp32tofp16(densityOutput[threadIdx.x * 16 + i]); // read the output and add bias to lat densy layer
	}
	for (int i = 0; i < 27; i++) {
		colorInput[threadIdx.x * 64 + 16 + i] = fp32tofp16(rayPosEncoding[rayIndex * 27 + i]);
	}
	for (int i = 43; i < 48; i++) {
		colorInput[threadIdx.x * 64 + i] = 0;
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
		colorBuf16[threadIdx.x * 64 + i] = fp32tofp16(fmaxf(colorBuf32[threadIdx.x * 64 + i] + colorB0[i], 0.0f));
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
		colorBuf16[threadIdx.x * 64 + i] = fp32tofp16(fmaxf(colorBuf32[threadIdx.x * 64 + i] + colorB1[i], 0.0f));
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
			float x = colorBuf32[threadIdx.x * 8 + c] + colorB2[c];
			colorOutput[row * 3 + c] = 1.0f / (1.0f + expf(-x));
		}
	}
}


// every thread in this one is also 1 ray
__kernel void accumulation_kernel_main(accumulation_kernel_arg_t* __UNIFORM__ arg) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	const float*    densityBuffer      = reinterpret_cast<float*>(arg->densityMLPOutputPtr);
	const float*    colorBuffer        = reinterpret_cast<float*>(arg->colorMLPOutputPtr);
	const uint32_t* rayToSampleOffset  = reinterpret_cast<uint32_t*>(arg->rayToSampleOffsetPtr);
	const uint32_t* rayToNumSamples    = reinterpret_cast<uint32_t*>(arg->rayToNumSamplesPtr);
	float* colorOutput                 = reinterpret_cast<float*>(arg->colorOut);

	int offsetInBuffer = rayToSampleOffset[idx];
	int numSamplesForThisRay = rayToNumSamples[idx];
	float accumulatedTransmittance = 1.0f;
	vec3 color = v3(0.0f, 0.0f, 0.0f);

	for (int i = 0; i < numSamplesForThisRay; i++) {
		float density = expf(densityBuffer[(offsetInBuffer * 16) + (i * 16)]);
		float alpha = 1.0f - expf(-density * step);
		float weight = accumulatedTransmittance * alpha;
		accumulatedTransmittance *= (1.0f - alpha);
		
		vec3 predictedColor = v3(
			colorBuffer[offsetInBuffer * 3 + (i * 3)],
			colorBuffer[offsetInBuffer * 3 + (i * 3) + 1],
			colorBuffer[offsetInBuffer * 3 + (i * 3) + 2]
		);

		color = v3add(color, v3scale(predictedColor, weight));

		if (accumulatedTransmittance < 10e-4) break;
	}

	vec3 backgroundBullshit = v3(accumulatedTransmittance, accumulatedTransmittance, accumulatedTransmittance);
	color = v3add(color, backgroundBullshit);

	colorOutput[idx * 3]     = color.x;
	colorOutput[idx * 3 + 1] = color.y;
	colorOutput[idx * 3 + 2] = color.z;
}