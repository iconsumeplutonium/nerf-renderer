#include <rvfloats.h>
#include <vortex2.h>
#include "common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <chrono>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {
const char* kernel_file = "kernel.vxbin";
uint32_t    size        = 16;

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "n:k:h")) != -1) {
        switch (c) {
            case 'n': size        = std::atoi(optarg); break;
            case 'k': kernel_file = optarg;            break;
            default:
                std::cout << "Usage: [-k kernel] [-n words] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
}

bool float_eq(float a, float b) {
    union fi { float f; int32_t i; };
    fi fa{a}, fb{b};
    return std::abs(fa.i - fb.i) <= 6;
}
} // namespace

std::vector<uint16_t> readFp16FromFile(const std::string& fileName, size_t count) {
    std::ifstream file(fileName, std::ios::binary);
    std::vector<float> raw(count);
    file.read(reinterpret_cast<char*>(raw.data()), count * sizeof(float));

    std::vector<uint16_t> out(count);
    for (size_t i = 0; i < count; i++) {
        uint32_t bits;
        std::memcpy(&bits, &raw[i], sizeof(bits));
        out[i] = rv_ftoh_s(bits, 0, nullptr);
    }
    return out;
}

void readFromFile(std::string fileName, char* destination, std::streamsize amountToRead) {
	std::ifstream file(fileName, std::ios::binary);
	if (!file) {
		std::cout << fileName << " does not exist" << std::endl;
		return;
	}
	file.read(destination, amountToRead);
	file.close();
}

const int WIDTH = 800;
const int HEIGHT = 800;
const int NUM_ROWS = WIDTH * HEIGHT;
const int FLOATS_PER_ROW = 9;

const int SAMPLES_PER_RAY = 16;

int main(int argc, char** argv) {
    parse_args(argc, argv);
    std::srand(50);

	std::ifstream testingData("../igp/testing_data.bin", std::ios::binary);
	if (!testingData) {
		std::cout << "file doesnt exist" << std::endl;
		return 0;
	}

	int testPositionToRead = 0;
	
	// each camera pose is 800 by 800, so 640000 rows for each ray
	// each row is 9 values (3 camera pos, 3 ray dir, 3 rgb)
	// so each new camera position is this
	testingData.seekg(((NUM_ROWS * FLOATS_PER_ROW * testPositionToRead) * sizeof(float)));
	std::vector<float> camOrigin(3);
	testingData.read(reinterpret_cast<char*>(camOrigin.data()), sizeof(float) * 3);

	std::vector<float> rays;
	// rays.resize(NUM_ROWS * 3);
	// read 3 floats for the ray dir, then skip 6 (which is the rgb and the next camera pos [todo: actually read and stoer that shit])
	// for (int i = 0; i < rays.size() / 3; i++) {
	// 	testingData.read(reinterpret_cast<char*>(rays.data() + i*3), sizeof(float) * 3);
	// 	testingData.ignore(6 * sizeof(float));
	// }

	// read 32 by 32 rays in the center of ht eimage
	const int PATCH = 64;
	const int x0 = (WIDTH  - PATCH) / 2;   // 384
	const int y0 = (HEIGHT - PATCH) / 2;   // 384
	const int numRaysToRender = PATCH * PATCH;

	const std::streamoff headerBytes = testingData.tellg();

	rays.resize(numRaysToRender * 3);
	for (int py = 0; py < PATCH; py++) {
		for (int px = 0; px < PATCH; px++) {
			std::streamoff pixel  = (std::streamoff)(y0 + py) * WIDTH + (x0 + px);
			std::streamoff offset = headerBytes + pixel * FLOATS_PER_ROW * sizeof(float);

			testingData.seekg(offset, std::ios::beg);
			testingData.read(reinterpret_cast<char*>(rays.data() + (py * PATCH + px) * 3), sizeof(float) * 3);
		}
	}
	testingData.close();
	std::cout << rays.size() << std::endl;
	const uint32_t numRays = rays.size() / 3;
	
	// lookup_tables.0 (524288, 2)
	// lookup_tables.1 (524288, 2)
	// lookup_tables.10 (524288, 2)
	// lookup_tables.11 (524288, 2)
	// lookup_tables.12 (524288, 2)
	// lookup_tables.13 (524288, 2)
	// lookup_tables.14 (524288, 2)
	// lookup_tables.15 (524288, 2)
	// lookup_tables.2 (524288, 2)
	// lookup_tables.3 (524288, 2)
	// lookup_tables.4 (524288, 2)
	// lookup_tables.5 (524288, 2)
	// lookup_tables.6 (524288, 2)
	// lookup_tables.7 (524288, 2)
	// lookup_tables.8 (524288, 2)
	// lookup_tables.9 (524288, 2)
	// density_MLP.0.weight (64, 32)  8x32 32x64 = 8x64
	// density_MLP.0.bias (64,)
	// density_MLP.2.weight (16, 64)   8x64 64x16 8x16
	// density_MLP.2.bias (16,)
	// color_MLP.0.weight (64, 43)
	// color_MLP.0.bias (64,)
	// color_MLP.2.weight (64, 64)
	// color_MLP.2.bias (64,)
	// color_MLP.4.weight (3, 64)
	// color_MLP.4.bias (3,)
	
	#pragma region read from file
	std::vector<std::vector<uint16_t>> densityMLPWeights(2);
	densityMLPWeights[0] = readFp16FromFile("./ngp/weights/density_MLP.0.weight.bin", 64 * 32);
	densityMLPWeights[1] = readFp16FromFile("./ngp/weights/density_MLP.2.weight.bin", 16 * 64);
	
	std::vector<std::vector<float>> densityMLPBias(3);
	densityMLPBias[0].resize(64);
	densityMLPBias[1].resize(16);
	readFromFile("./ngp/weights/density_MLP.0.bias.bin", reinterpret_cast<char*>(densityMLPBias[0].data()), (64) * sizeof(float));
	readFromFile("./ngp/weights/density_MLP.2.bias.bin", reinterpret_cast<char*>(densityMLPBias[1].data()), (16) * sizeof(float));

	std::vector<std::vector<float>> colorMLPWeights(3);
	colorMLPWeights[0].resize(64 * 43);
	colorMLPWeights[1].resize(64 * 64);
	colorMLPWeights[2].resize(3 * 64);
	readFromFile("./ngp/weights/color_MLP.0.weight.bin", reinterpret_cast<char*>(colorMLPWeights[0].data()), (64 * 43) * sizeof(float));
	readFromFile("./ngp/weights/color_MLP.2.weight.bin", reinterpret_cast<char*>(colorMLPWeights[1].data()), (64 * 64) * sizeof(float));
	readFromFile("./ngp/weights/color_MLP.4.weight.bin", reinterpret_cast<char*>(colorMLPWeights[2].data()), ( 3 * 64) * sizeof(float));
	
	std::vector<std::vector<float>> colorMLPBias(3);
	colorMLPBias[0].resize(64);
	colorMLPBias[1].resize(64);
	colorMLPBias[2].resize(3 );
	readFromFile("./ngp/weights/color_MLP.0.bias.bin", reinterpret_cast<char*>(colorMLPBias[0].data()), (64) * sizeof(float));
	readFromFile("./ngp/weights/color_MLP.2.bias.bin", reinterpret_cast<char*>(colorMLPBias[1].data()), (64) * sizeof(float));
	readFromFile("./ngp/weights/color_MLP.4.bias.bin", reinterpret_cast<char*>(colorMLPBias[2].data()), ( 3) * sizeof(float));
	
	// combine all 16 lookup tables into one big ass vector for simplicity
	std::vector<float> lookupTables;
	const int HASH_TABLE_SIZE = 524288;
	const int FEATURES_PER_LOOKUP = 2;

	const int VALUES_PER_TABLE = HASH_TABLE_SIZE * FEATURES_PER_LOOKUP;
	lookupTables.resize(VALUES_PER_TABLE * 16);
	for (int i = 0; i < (int) 16; i++) {
		std::string fileName = "./ngp/weights/lookup_tables." + std::to_string(i) + ".bin";
		readFromFile(fileName, reinterpret_cast<char*>(lookupTables.data() + i * VALUES_PER_TABLE), VALUES_PER_TABLE * sizeof(float));

	}
	std::cout << lookupTables.size() << std::endl;
	#pragma endregion
	
	// need 8 threads per block because something to do with the fact that the tensor's mxn nxk is 8x8 and 8x16 or something idk
	uint32_t numBlocks = (numRays + 63) / 64;
	uint32_t block[1] = {64};
	uint32_t grid[1]  = {numBlocks};
	std::cout << grid[0] << ", " << block[0] << std::endl;

	// kernel_arg_t kernelArgs {};
	// kernelArgs.numRays = numRays;
	// std::copy(camOrigin.begin(), camOrigin.end(), kernelArgs.camOrigin);
	sample_point_kernel_arg_t sampleKernelArgs {};
	sampleKernelArgs.numRays = numRays;
	std::copy(camOrigin.begin(), camOrigin.end(), sampleKernelArgs.camOrigin);
	
	
    vx_device_h device = nullptr;
    CHECK(vx_device_open(0, &device));
	
    vx_queue_h q = nullptr;
    vx_queue_info_t qInfo = { sizeof(qInfo), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    CHECK(vx_queue_create(device, &qInfo, &q));
	
	
	
	#pragma region set up all the buffers and shit
	vx_buffer_h rayBuffer = nullptr;
	CHECK(vx_buffer_create(device, rays.size() * sizeof(float), VX_MEM_READ, &rayBuffer));
	CHECK(vx_buffer_address(rayBuffer, &sampleKernelArgs.rayBuffer));
	CHECK(vx_enqueue_write(q, rayBuffer, 0, rays.data(), rays.size() * sizeof(float), 0, nullptr, nullptr));
	
	
	vx_buffer_h lookupTableBuffer = nullptr;
	CHECK(vx_buffer_create(device, lookupTables.size() * sizeof(float), VX_MEM_READ, &lookupTableBuffer));
	CHECK(vx_buffer_address(lookupTableBuffer, &sampleKernelArgs.lookupTable));
	CHECK(vx_enqueue_write(q, lookupTableBuffer, 0, lookupTables.data(), lookupTables.size() * sizeof(float), 0, nullptr, nullptr));
	
	vx_buffer_h bufferOffset = nullptr;
	CHECK(vx_buffer_create(device, sizeof(int), VX_MEM_READ_WRITE, &bufferOffset));
	CHECK(vx_buffer_address(bufferOffset, &sampleKernelArgs.bufferOffset));
	int temp = 0;
	CHECK(vx_enqueue_write(q, bufferOffset, 0, &temp, sizeof(int), 0, nullptr, nullptr));
	
	vx_buffer_h featureBuffer = nullptr;
	int numFeatures = numRays * SAMPLES_PER_RAY * 32;
	std::vector<uint16_t> tempVectorToZeroOutBuffer(numFeatures, (uint16_t) 0);
	CHECK(vx_buffer_create(device, numFeatures * sizeof(uint16_t), VX_MEM_READ_WRITE, &featureBuffer));
	CHECK(vx_buffer_address(featureBuffer, &sampleKernelArgs.featureBuffer));
	CHECK(vx_enqueue_write(q, featureBuffer, 0, tempVectorToZeroOutBuffer.data(), tempVectorToZeroOutBuffer.size() * sizeof(uint16_t), 0, nullptr, nullptr));

	// vx_buffer_h densityMLPWeightBuffers[2] = {nullptr};
	// vx_buffer_h densityMLPBiasBuffers[2] = {nullptr};
	// for (int i = 0; i < densityMLPWeights.size(); i++) {
	// 	CHECK(vx_buffer_create(device, densityMLPWeights[i].size() * sizeof(uint16_t), VX_MEM_READ, &densityMLPWeightBuffers[i]));
	// 	CHECK(vx_buffer_address(densityMLPWeightBuffers[i], &kernelArgs.densityMLPWeightsAddr[i]));
	// 	CHECK(vx_enqueue_write(q, densityMLPWeightBuffers[i], 0, densityMLPWeights[i].data(), densityMLPWeights[i].size() * sizeof(uint16_t), 0, nullptr, nullptr));

	// 	CHECK(vx_buffer_create(device, densityMLPBias[i].size() * sizeof(float), VX_MEM_READ, &densityMLPBiasBuffers[i]));
	// 	CHECK(vx_buffer_address(densityMLPBiasBuffers[i], &kernelArgs.densityMLPBiasAddr[i]));
	// 	CHECK(vx_enqueue_write(q, densityMLPBiasBuffers[i],   0, densityMLPBias[i].data(),    densityMLPBias[i].size() * sizeof(float),    0, nullptr, nullptr));
	// }
	
	// vx_buffer_h colorMLPWeightBuffers[3] = {nullptr};
	// vx_buffer_h colorMLPBiasBuffers[3] = {nullptr};
	// for (int i = 0; i < colorMLPWeights.size(); i++) {
	// 	CHECK(vx_buffer_create(device, colorMLPWeights[i].size() * sizeof(float), VX_MEM_READ, &colorMLPWeightBuffers[i]));
	// 	CHECK(vx_buffer_address(colorMLPWeightBuffers[i], &kernelArgs.colorMLPWeightsAddr[i]));
	// 	CHECK(vx_enqueue_write(q, colorMLPWeightBuffers[i], 0, colorMLPWeights[i].data(), colorMLPWeights[i].size() * sizeof(float), 0, nullptr, nullptr));

	// 	CHECK(vx_buffer_create(device, colorMLPBias[i].size() * sizeof(float), VX_MEM_READ, &colorMLPBiasBuffers[i]));
	// 	CHECK(vx_buffer_address(colorMLPBiasBuffers[i], &kernelArgs.colorMLPBiasAddr[i]));
	// 	CHECK(vx_enqueue_write(q, colorMLPBiasBuffers[i],   0, colorMLPBias[i].data(),    colorMLPBias[i].size() * sizeof(float),    0, nullptr, nullptr));
	// }

	// vx_buffer_h outputBuffer = nullptr;
	// CHECK(vx_buffer_create(device, rays.size() * sizeof(float), VX_MEM_READ_WRITE, &outputBuffer));
	// CHECK(vx_buffer_address(outputBuffer, &kernelArgs.colorOut));

	// vx_buffer_h densityInputScratch = nullptr;
	// CHECK(vx_buffer_create(device, grid[0] * 8 * 32 * sizeof(uint16_t), VX_MEM_READ_WRITE, &densityInputScratch));
	// CHECK(vx_buffer_address(densityInputScratch, &kernelArgs.densityInputScratch));
	
	// vx_buffer_h densityL1Output = nullptr;
	// CHECK(vx_buffer_create(device, grid[0] * 8 * 64 * sizeof(uint32_t), VX_MEM_READ_WRITE, &densityL1Output));
	// CHECK(vx_buffer_address(densityL1Output, &kernelArgs.densityL1Output));
	
	// vx_buffer_h densityL2InputScratch = nullptr;
	// CHECK(vx_buffer_create(device, grid[0] * 8 * 64 * sizeof(uint16_t), VX_MEM_READ_WRITE, &densityL2InputScratch));
	// CHECK(vx_buffer_address(densityL2InputScratch, &kernelArgs.densityL2InputScratch));

	// vx_buffer_h densityL2Output = nullptr;
	// CHECK(vx_buffer_create(device, grid[0] * 8 * 16 * sizeof(uint32_t), VX_MEM_READ_WRITE, &densityL2Output));
	// CHECK(vx_buffer_address(densityL2Output, &kernelArgs.densityL2Output));
	#pragma endregion 




	vx_module_h module_ = nullptr;
    vx_kernel_h samplePointKernel = nullptr;
    CHECK(vx_module_load_file(device, kernel_file, &module_));
    CHECK(vx_module_get_kernel(module_, "kernel_samplePointKernel", &samplePointKernel));



    vx_launch_info_t launchInfo {};
	launchInfo.struct_size = sizeof(launchInfo);
	launchInfo.kernel      = samplePointKernel;
	launchInfo.args_host   = &sampleKernelArgs;
	launchInfo.args_size   = sizeof(sampleKernelArgs);
	launchInfo.ndim        = 1;
	launchInfo.grid_dim[0] = grid[0];
	launchInfo.block_dim[0]= block[0];

    vx_event_h launch_ev = nullptr;
	vx_event_h read_ev = nullptr;
	// vx_event_h read_ev2 = nullptr;
	std::cout << "launching kernel" << std::endl;
	// std::vector<float> densityOutput(8 * 64);
	std::vector<uint16_t> densityInput(8 * 32); 
	// std::vector<float> densityL2Out(8 * 16);
	// vx_event_h read_ev4 = nullptr;



	auto start = std::chrono::system_clock::now();
    CHECK(vx_enqueue_launch(q, &launchInfo, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, densityInput.data(), featureBuffer, 0, sizeof(uint16_t), 1, &launch_ev, &read_ev));
    // CHECK(vx_enqueue_read(q, densityOutput.data(), densityL1Output, 0, densityOutput.size() * sizeof(float), 1, &launch_ev, &read_ev));
	// CHECK(vx_enqueue_read(q, densityL2Out.data(), densityL2Output, 0, densityL2Out.size() * sizeof(float), 1, &launch_ev, &read_ev4));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
	auto end = std::chrono::system_clock::now();
	std::chrono::duration<double> elapsed = end - start;
	std::cout << elapsed.count() << std::endl;
    // CHECK(vx_event_wait_value(read_ev2, 1, VX_TIMEOUT_INFINITE));
	// CHECK(vx_event_wait_value(read_ev4, 1, VX_TIMEOUT_INFINITE));
	// std::cout << "kernel finished, checking errors" << std::endl;
	// long errors = 0;
	// for (int i = 0; i < test.size(); i ++) {
	// 	if (test[i] != densityMLPWeights[0][i]) errors++;
	// }
	// for (int i = 0; i < densityInput.size(); i += 3) {
	// 	// if (outputBuf[i] != camOrigin[i % 3]) errors++;
	// 	std::cout << densityInput[i] << std::endl;;
	// }
	// std::cout << "errors: " << errors << std::endl

// 	auto h2f = [](uint16_t h) -> float {
// 		uint32_t sign = (h >> 15) & 1u;
// 		uint32_t exp  = (h >> 10) & 0x1Fu;
// 		uint32_t man  = h & 0x3FFu;
// 		float v;
// 		if (exp == 0)       v = std::ldexp((float)man, -24);
// 		else if (exp == 31) v = man ? NAN : INFINITY;
// 		else                v = std::ldexp((float)(man | 0x400u), (int)exp - 25);
// 		return sign ? -v : v;
// 	};

// 	auto roundToHalf = [&](float x) -> float {
//     uint32_t b; std::memcpy(&b, &x, sizeof(b));
//     return h2f(rv_ftoh_s(b, 0, nullptr));
// };

// 	int totalBad = 0;
// 	int badPerRow[8] = {0};
// 	for (int m = 0; m < 8; m++) {
// 		// layer 0 on the CPU, then bias + ReLU + fp16 rounding
// 		float hidden[64];
// 		for (int j = 0; j < 64; j++) {
// 			double acc = 0.0;
// 			for (int i = 0; i < 32; i++) {
// 				acc += (double)h2f(densityInput[m * 32 + i]) * (double)h2f(densityMLPWeights[0][j * 32 + i]);
// 			}
// 			float x = (float)acc + densityMLPBias[0][j];
// 			hidden[j] = roundToHalf(x > 0.0f ? x : 0.0f);
// 		}

// 		// layer 1: ref[m][o] = sum_i hidden[i] * W1[o*64 + i], no bias
// 		for (int o = 0; o < 16; o++) {
// 			double ref = 0.0;
// 			for (int i = 0; i < 64; i++) {
// 				ref += (double)hidden[i] * (double)h2f(densityMLPWeights[1][o * 64 + i]);
// 			}
// 			double got = densityL2Out[m * 16 + o];
// 			if (std::fabs(got - ref) > 1e-3 + 2e-2 * std::fabs(ref)) {
// 				badPerRow[m]++;
// 				if (totalBad++ < 20)
// 					std::printf("L1 MISMATCH row %d col %d: got %f, ref %f\n", m, o, got, ref);
// 			}
// 		}
// 	}
// 	std::printf("layer 1 mismatches: %d / %d\n", totalBad, 8 * 16);
// 	for (int m = 0; m < 8; m++) std::printf("  row %d bad: %d\n", m, badPerRow[m]);

    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    // vx_buffer_release(dst_buf);
    // vx_buffer_release(src1_buf);
    // vx_buffer_release(src0_buf);
	vx_buffer_release(rayBuffer);
    vx_kernel_release(samplePointKernel);
    vx_module_release(module_);
    vx_queue_release(q);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);

    // if (errors) {
    //     std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
    //     return 1;
    // }
    // std::cout << "PASSED!" << std::endl;
    return 0;
}
