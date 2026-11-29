#include <vx_spawn2.h>
#include <vector>
#include <math.h>
#include "common.h"

std::vector<int> resolutions = {16, 22, 30, 42, 58, 80, 111, 153, 212, 294, 406, 561, 776, 1072, 1482, 2048};

#define c000 0
#define c001 1
#define c010 2
#define c011 3
#define c100 4
#define c101 5
#define c110 6
#define c111 7

inline float lerp(float a, float b, float p) {
	float t = (a - p) / (b - a);
	return (1.0f - t) * a + t * b; 
}

inline vec2 v2lerp(vec2 a, vec2 b, float t) {
	return {lerp(a.x, b.x, t), lerp(a.y, b.y, t)};
}


// adapted from https://en.wikipedia.org/wiki/Trilinear_interpolation#Formulation
vec2 trilerp(const vec3& p, const vec3& floorP, const std::vector<vec2>& features) {
	vec3 fractional = v3sub(p, floorP);

	vec2 c00 = v2lerp(features[c000], features[c100], fractional.x);
	vec2 c01 = v2lerp(features[c001], features[c101], fractional.x);
	vec2 c10 = v2lerp(features[c010], features[c110], fractional.x);
	vec2 c11 = v2lerp(features[c011], features[c111], fractional.x);

	vec2 c0 = v2lerp(c00, c10, fractional.y);
	vec2 c1 = v2lerp(c01, c11, fractional.y);

	return v2lerp(c0, c1, fractional.z);
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	const float* rayBufferPtr = reinterpret_cast<float*>(arg->rayBuffer);
	const float* lookupTablePtr = reinterpret_cast<float*>(arg->lookupTable);
	const float* densityW0 = reinterpret_cast<float*>(arg->densityMLPWeightsAddr[0]);
	const float* densityB0 = reinterpret_cast<float*>(arg->densityMLPBiasAddr[0]);
	const float* densityW1 = reinterpret_cast<float*>(arg->densityMLPWeightsAddr[1]);
	const float* densityB1 = reinterpret_cast<float*>(arg->densityMLPBiasAddr[1]);
	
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
	const int numSamples = 192;
	const float step = (far - near) / (float) numSamples;

	std::vector<float> densities(numSamples);
	std::vector<float> colors(numSamples);

	// // big ass matrix thats the feature vector for all sample points
	// // we can multiply this by the density MLP matrices and get the densities for all poitns all at once
	// std::vector<float> featureMatrix;
	// // not all sample points are in the box, some will become 0 immediately. the ones that are in the box,
	// // end up in the feature matrix, so we need some wya to know which sample point corresponds to which row of the matrix
	// // pointToFeature[feature matrix row] = sample point number
	// std::vector<int> featureToSample;

	for (int i = 0; i < numSamples; i++) {
		// the middle of each interval
		// 2 (near plane)                                                                 6 (far plane)
		//        |----------|----------|----------|----------|----------|----------|----------|
		//             ^          ^          ^
		// first sample offset    all subsequent steps are 1 full step away.
		// by half a step
		// -----
		// thus, i*step gets the start of the interval, then you offset by half a step. 
		// then you add near, so that it starts at the near plane, and goes to the far plane
		float t = near + (i * step + (step / 2.0f));
		vec3 sample = v3add(origin, v3scale(direction, t));

		// check if it sin the box
		vec3 scaledPoint = v3scale(sample, 1.0f/3.0f);
		if (scaledPoint.x < -0.5 || scaledPoint.y < -0.5 || scaledPoint.z < -0.5 || scaledPoint.x > 0.5 || scaledPoint.y > 0.5 || scaledPoint.z > 0.5) {
			densities[i] = 0.0f; // todo: this should probably not be a float
			colors[i] = 0.0f;
			continue;
		}

		// add 0.5 so the point is in [0, 1] on all axes
		vec3 ndcPoint = v3translate(scaledPoint, 0.5f);

		// todo: hash table shit
		
		std::vector<float> features;
		features.reserve(32);

		for (int level = 0; level < 16; level++) {
			vec3 floored = v3floor(v3scale(ndcPoint, resolutions[level]));
			vec3 ceiled  = v3ceil( v3scale(ndcPoint, resolutions[level]));
			std::vector<vec3> vertices = {
				v3(floored.x, floored.y, floored.z), // c000
				v3(floored.x, floored.y,  ceiled.z), // c001
				v3(floored.x,  ceiled.y, floored.z), // c010
				v3(floored.x,  ceiled.y,  ceiled.z), // c011
				v3( ceiled.x, floored.y, floored.z), // c100
				v3( ceiled.x, floored.y,  ceiled.z), // c101
				v3( ceiled.x,  ceiled.y, floored.z), // c110
				v3( ceiled.x,  ceiled.y,  ceiled.z), // c111
			};

			std::vector<vec2> temp;
			temp.reserve(8);
			float* baseTablePtr = lookupTablePtr + (524288 * 2 * level);

			for (const vec3& vert: vertices) {
				long x = (uint32_t) vert.x * 1u;
				long y = (uint32_t) vert.y * 2654435761u;
				long z = (uint32_t) vert.z * 805459861u;
				uint32_t index = (x ^ y ^ z) % 524288u;
	
				// look up
				float feature1 = *(baseTablePtr + (index * 2));
				float feature2 = *(baseTablePtr + (index * 2 + 1));

				temp.push_back(vec2 {feature1, feature2});
			}
			
			// trilinear lerp
			vec2 featureForSample = trilerp(ndcPoint, floored, temp);
			features.push_back(featureForSample.x);
			features.push_back(featureForSample.y);
		}

		// pass the feature vector through the density mlp
		// density layer 1 and 2
		float densityH0[64];
		for (uint32_t o = 0; o < 64; o++) {
			float acc = densityB0[o];
			for (uint32_t i = 0; i < 32; i++) {
				acc += features[i] * densityW0[o * 32 + i];
			}
			densityH0[o] = std::max(acc, 0.0f);
		}
		
		// density layer 2
		std::vector<float> densityOut(16);
		for (uint32_t o = 0; o < 16; o++) {
			float acc = densityB1[o];
			for (uint32_t i = 0; i < 64; i++) {
				acc += densityH0[i] * densityW1[o * 64 + i];
			}
			densityOut[o] = acc;
		}

		// combine the density vector and positional encoding bullshit
		std::vector<float> colorMLPInput(43);
		colorMLPInput.insert(colorMLPInput.begin(), densityOut.begin(), densityOut.end());
		colorMLPInput.push_back(direction.x);
		colorMLPInput.push_back(direction.y);
		colorMLPInput.push_back(direction.z);
		for (int i = 0; i < 4; i++) {
			float exp = std::pow(2, i);
			colorMLPInput.push_back(std::sin(exp * direction.x));
			colorMLPInput.push_back(std::sin(exp * direction.y));
			colorMLPInput.push_back(std::sin(exp * direction.z));

			colorMLPInput.push_back(std::cos(exp * direction.x));
			colorMLPInput.push_back(std::cos(exp * direction.y));
			colorMLPInput.push_back(std::cos(exp * direction.z));
		}


				
	}
	// todo: density shit
	// multiply big ass feature matrix by the density MLP


	

	// todo: color shit
	
	// todo: tarnsmittence shit
	

	// rayBufferPtr[idx * 3]     = arg->camOrigin[0];//rayBufferPtr[idx * 3] * -1.0f;
	// rayBufferPtr[idx * 3 + 1] = arg->camOrigin[1];//rayBufferPtr[idx * 3 + 1] * -1.0f;
	// rayBufferPtr[idx * 3 + 2] = arg->camOrigin[2];//rayBufferPtr[idx * 3 + 2] * -1.0f;
}
