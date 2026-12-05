#include <vx_spawn2.h>
#include <math.h>
#include "common.h"
#include <vx_tensor.h>
#include <vx_intrinsics.h>

#ifndef VX_CFG_NUM_THREADS
#define VX_CFG_NUM_THREADS 4
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, 8, 0, vt::ldst_matrix_enabled>;

static constexpr uint32_t resolutions[16] = {16, 22, 30, 42, 58, 80, 111, 153, 212, 294, 406, 561, 776, 1072, 1482, 2048};

#define c000 0
#define c001 1
#define c010 2
#define c011 3
#define c100 4
#define c101 5
#define c110 6
#define c111 7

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


__kernel void kernel_samplePointKernel(sample_point_kernel_arg_t* __UNIFORM__ arg) {
	const float* rayBufferPtr = reinterpret_cast<float*>(arg->rayBuffer);
	float* lookupTablePtr = reinterpret_cast<float*>(arg->lookupTable);
	uint16_t* featureBufferPtr = reinterpret_cast<uint16_t*>(arg->featureBuffer);
	uint32_t* sharedOffsetNumber = reinterpret_cast<uint32_t*>(arg->bufferOffset);
	
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	vec3 origin = v3(arg->camOrigin[0], arg->camOrigin[1], arg->camOrigin[2]);
	vec3 direction = v3(		
		rayBufferPtr[idx * 3],    
		rayBufferPtr[idx * 3 + 1],
		rayBufferPtr[idx * 3 + 2] 
	);


	const float near = 2.0f;
	const float far = 6.0f;
	const int numSamples = 16;
	const float step = (far - near) / (float) numSamples;

	int numSamplesInBox = 0;
	for (int sampleNum = 0; sampleNum < numSamples; sampleNum++) {
		float t = near + (sampleNum * step + (step / 2.0f));
		vec3 samplePoint = v3add(origin, v3scale(direction, t));

		// check if it sin the box
		vec3 scaledPoint = v3scale(samplePoint, 1.0f/3.0f);
		if (scaledPoint.x < -0.5f || scaledPoint.y < -0.5f || scaledPoint.z < -0.5f || scaledPoint.x > 0.5f || scaledPoint.y > 0.5f || scaledPoint.z > 0.5f) {
			continue;
		}

		numSamplesInBox++;			
	}

	// this thread needs to claim (32 floats * number of samples) continguous floats in memory 
	// there is a shared offset, shared between all threads. after weve counted the number of samples per thread and know
	// how much to claim, we atomically increment the offset number by that amount. 

	// this function atomically fetches the current valye of sharedOffsetNumber, and then atomically adds numSamples*32 to it
	int bufferOffset = __atomic_fetch_add(sharedOffsetNumber, numSamplesInBox * 32, __ATOMIC_SEQ_CST);
	uint16_t* featureBuffer = featureBufferPtr + bufferOffset;

	int numPointsInBox = 0;
	for (int sampleNum = 0; sampleNum < numSamples; sampleNum ++) {
		// the middle of each interval
		// 2 (near plane)                                                                 6 (far plane)
		//        |----------|----------|----------|----------|----------|----------|----------|
		//             ^          ^          ^
		// first sample offset    all subsequent steps are 1 full step away.
		// by half a step
		// -----
		// thus, sampleNum*step gets the start of the interval, then you offset by half a step. 
		// then you add near, so that it starts at the near plane, and goes to the far plane
		float t = near + (sampleNum * step + (step / 2.0f));
		// float t = tclose + (sampleNum * step + (step / 2.0f));
		vec3 samplePoint = v3add(origin, v3scale(direction, t));

		// check if it sin the box
		vec3 scaledPoint = v3scale(samplePoint, 1.0f/3.0f);
		if (scaledPoint.x < -0.5f || scaledPoint.y < -0.5f || scaledPoint.z < -0.5f || scaledPoint.x > 0.5f || scaledPoint.y > 0.5f || scaledPoint.z > 0.5f) {
			continue;
		}



		// add 0.5 so the point is in [0, 1] on all axes
		vec3 ndcPoint = v3translate(scaledPoint, 0.5f);
		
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
			featureBuffer[numPointsInBox * 32 + (level * 2)] = fp32tofp16(featureForSample.x);
			featureBuffer[numPointsInBox * 32 + (level * 2 + 1)] = fp32tofp16(featureForSample.y);
		}
		
		numPointsInBox++;
	}	
}


__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	const float* rayBufferPtr = reinterpret_cast<float*>(arg->rayBuffer);
	float* lookupTablePtr = reinterpret_cast<float*>(arg->lookupTable);
	float* colorOut = reinterpret_cast<float*>(arg->colorOut);

	const uint16_t* densityW0 = reinterpret_cast<uint16_t*>(arg->densityMLPWeightsAddr[0]);
	const float* densityB0 = reinterpret_cast<float*>(arg->densityMLPBiasAddr[0]);
	const uint16_t* densityW1 = reinterpret_cast<uint16_t*>(arg->densityMLPWeightsAddr[1]);
	const float* densityB1 = reinterpret_cast<float*>(arg->densityMLPBiasAddr[1]);

	const float* colorW0 = reinterpret_cast<float*>(arg->colorMLPWeightsAddr[0]);
	const float* colorB0 = reinterpret_cast<float*>(arg->colorMLPBiasAddr[0]);
	const float* colorW1 = reinterpret_cast<float*>(arg->colorMLPWeightsAddr[1]);
	const float* colorB1 = reinterpret_cast<float*>(arg->colorMLPBiasAddr[1]);
	const float* colorW2 = reinterpret_cast<float*>(arg->colorMLPWeightsAddr[2]);
	const float* colorB2 = reinterpret_cast<float*>(arg->colorMLPBiasAddr[2]);

	uint16_t* densityInput = reinterpret_cast<uint16_t*>(arg->densityInputScratch) + blockIdx.x * 8 * 32;
	float* densityL1Output = reinterpret_cast<float*>(arg->densityL1Output) + blockIdx.x * 8 * 64;
	uint16_t* densityL2Input = reinterpret_cast<uint16_t*>(arg->densityL2InputScratch) + blockIdx.x * 8 * 64;
	float* densityL2Output = reinterpret_cast<float*>(arg->densityL2Output) + blockIdx.x * 8 * 16;
	
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->numRays) return;

	vec3 origin = v3(arg->camOrigin[0], arg->camOrigin[1], arg->camOrigin[2]);
	vec3 direction = v3(		
		rayBufferPtr[idx * 3],    
		rayBufferPtr[idx * 3 + 1],
		rayBufferPtr[idx * 3 + 2] 
	);

	// do the slab test. the scnee is a 3x3 box on the origin
	// adapted from https://en.wikipedia.org/wiki/Slab_method#Algorithm
	// float l[3] = {-1.5f, 1.5f, 1.5f};
	// float h[3] = {1.5f, -1.5f, -1.5f};
	// float tclose = -10.0f;
	// float tfar = 10.0f;
	// for (int i = 0; i < 3; i++) {
	// 	if (abs(v3index(direction, i)) < 1e-4) continue; // close to 0

	// 	float tlow  = (l[i] - arg->camOrigin[i]) / v3index(direction, i);
	// 	float thigh = (h[i] - arg->camOrigin[i]) / v3index(direction, i);

	// 	tclose = fmax(tclose, fmin(tlow, thigh));
	// 	tfar   = fmin(tfar,   fmax(tlow, thigh));
	// }

	/*
	192 sample points go from the near plane to the far plane, but in some cases, theere
	many points wont be in the box. 

					+-------------------------------------------+
					|             								|
	near |.........................................................................| far    <--- the ray
					|             								|
					+-------------------------------------------+					
		
	normally you'd do something like "for each ray,loop throuh 192 points. if the poitn is outside the box, continue."
	thats bad here, because we do tensor operations. tensor requests are warp-wide and if only some threads in the warp do the
	tensor stuff, it fucks with the tensor tile size or some bullshit. 

	so to fix it, first, we need to calculate only the sample points on the ray that are within the box. 

	first, we do the slab test above, and figure out at what time "tclose" does the ray enter the box, and at what time "tfar"
	does it exit the box. knowing this, we now need to figure out which sample point equals tclose. 

	Each sample point is calculated as: near + (sampleNum * step + step/2) = t

	so we set it equal to tclose and solve for sampleNum:

	near + (sampleNum * step + step/2) = tclose
		   (sampleNum * step + step/2) = tclose - near
		    sampleNum * step           = tclose - near - step/2
		    sampleNum                  = (tclose - near - step/2) / step

	
	the same equation applies to tfar. so now, 


	*/



	const float near = 2.0f;
	const float far = 6.0f;
	const int numSamples = 8; // 192;
	const float step = (far - near) / (float) numSamples;
	// const float step = (tfar - tclose) / (float) numSamples;

	// int startSample = 0;//ceil((tclose - near - (step/2.0f)) / step);
	// int endSample = numSamples-1;((tfar - near - (step/2.0f)) / step);

	float accumulatedTransmittance = 1.0f;
	vec3 color = v3(0.0f, 0.0f, 0.0f);

	for (int sampleNum = numSamples / 2; sampleNum < numSamples; sampleNum += numSamples) {
	// for (int sampleNum = startSample; sampleNum <= endSample; sampleNum++) {
		// the middle of each interval
		// 2 (near plane)                                                                 6 (far plane)
		//        |----------|----------|----------|----------|----------|----------|----------|
		//             ^          ^          ^
		// first sample offset    all subsequent steps are 1 full step away.
		// by half a step
		// -----
		// thus, sampleNum*step gets the start of the interval, then you offset by half a step. 
		// then you add near, so that it starts at the near plane, and goes to the far plane
		float t = near + (sampleNum * step + (step / 2.0f));
		// float t = tclose + (sampleNum * step + (step / 2.0f));
		vec3 samplePoint = v3add(origin, v3scale(direction, t));

		// check if it sin the box
		vec3 scaledPoint = v3scale(samplePoint, 1.0f/3.0f);
		// if (scaledPoint.x < -0.5f || scaledPoint.y < -0.5f || scaledPoint.z < -0.5f || scaledPoint.x > 0.5f || scaledPoint.y > 0.5f || scaledPoint.z > 0.5f) {
		// 	continue;
		// }

		// add 0.5 so the point is in [0, 1] on all axes
		vec3 ndcPoint = v3translate(scaledPoint, 0.5f);
		
		float features[32];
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
			features[level * 2] = featureForSample.x;
			features[level * 2 + 1] = featureForSample.y;
		}

		// density mlp crap
		// write the feature vector to the memory location
		for (int i = 0; i < 32; i++) {
			densityInput[threadIdx.x * 32 + i] = fp32tofp16(features[i]);
		}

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

		// add bias, do relu
		for (int i = 0; i < 64; i++) {
			densityL2Input[threadIdx.x * 64 + i] = fp32tofp16(fmaxf(densityL1Output[threadIdx.x * 64 + i] + densityB0[i], 0.0f));
		}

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

		// read it back
		float densityOut[16];
		for (int i = 0; i < 16; i++) {
			densityOut[i] = densityL2Output[threadIdx.x * 16 + i] + densityB1[i];
		}






		// pass the feature vector through the density mlp
		// density layer 1 and 2
		// float densityH0[64];
		// for (uint32_t o = 0; o < 64; o++) {
		// 	float acc = densityB0[o];
		// 	for (uint32_t i = 0; i < 32; i++) {
		// 		acc += features[i] * densityW0[o * 32 + i];
		// 	}
		// 	densityH0[o] = std::max(acc, 0.0f);
		// }
		
		// // density layer 2
		// float densityOut[16];
		// for (uint32_t o = 0; o < 16; o++) {
		// 	float acc = densityB1[o];
		// 	for (uint32_t i = 0; i < 64; i++) {
		// 		acc += densityH0[i] * densityW1[o * 64 + i];
		// 	}
		// 	densityOut[o] = acc;
		// }

		// // combine the density vector and positional encoding bullshit
		// float colorMLPInput[43];
		// for (int i = 0; i < 16; i++) {
		// 	colorMLPInput[i] = densityOut[i];
		// }
		// colorMLPInput[16] = direction.x;
		// colorMLPInput[17] = direction.y;
		// colorMLPInput[18] = direction.z;
		// for (int i = 0; i < 4; i++) {
		// 	float freq = (float)(1 << i);   // 1, 2, 4, 8
		// 	int base = 19 + i * 6;
		// 	colorMLPInput[base + 0] = sinf(freq * direction.x);
		// 	colorMLPInput[base + 1] = sinf(freq * direction.y);
		// 	colorMLPInput[base + 2] = sinf(freq * direction.z);
		// 	colorMLPInput[base + 3] = cosf(freq * direction.x);
		// 	colorMLPInput[base + 4] = cosf(freq * direction.y);
		// 	colorMLPInput[base + 5] = cosf(freq * direction.z);
		// }

		// // pass it inot the color mlp
		// float colorH0[64];
		// for (uint32_t o = 0; o < 64; o++) {
		// 	float acc = colorB0[o];
		// 	for (uint32_t i = 0; i < 43; i++) {
		// 		acc += colorMLPInput[i] * colorW0[o * 43 + i];
		// 	}
		// 	colorH0[o] = acc > 0.0f ? acc : 0.0f;
		// }

		// float colorH1[64];
		// for (uint32_t o = 0; o < 64; o++) {
		// 	float acc = colorB1[o];
		// 	for (uint32_t i = 0; i < 64; i++) {
		// 		acc += colorH0[i] * colorW1[o * 64 + i];
		// 	}
		// 	colorH1[o] = acc > 0.0f ? acc : 0.0f;
		// }

		// float rgb[3];
		// for (uint32_t o = 0; o < 3; o++) {
		// 	float acc = colorB2[o];
		// 	for (uint32_t i = 0; i < 64; i++) {
		// 		acc += colorH1[i] * colorW2[o * 64 + i];
		// 	}
		// 	rgb[o] = 1.0f / (1.0f + expf(-acc));
		// }
		// vec3 predictedColor = v3(rgb[0], rgb[1], rgb[2]);
		vec3 predictedColor = v3(0.0f, 0.0f, 0.0f);

		float featSum = 0.0f;
		for (int k = 0; k < 32; k++) featSum += features[k];

		// // the actual density is in 0, 1-15 are other bullshit numbers it learns about the scene
		// // its the ln of the density
		// // float density = exp(densityOut[0]);
		float density = 1.0f;
		float alpha = 1.0f - exp(-density * step);
		float weight = accumulatedTransmittance * alpha;
		accumulatedTransmittance *= (1.0f - alpha);
		color = v3add(color, v3scale(predictedColor, weight));

		if (accumulatedTransmittance < 10e-4) break;
	}
	
	vec3 backgroundBullshit = v3(accumulatedTransmittance, accumulatedTransmittance, accumulatedTransmittance);
	color = v3add(color, backgroundBullshit);

	colorOut[idx * 3 ] = color.x;
	colorOut[idx * 3 + 1] = color.y;
	colorOut[idx * 3 + 2] = color.z;
}