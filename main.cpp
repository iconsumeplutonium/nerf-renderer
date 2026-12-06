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

const char* kernel_file = "kernel.vxbin";
vx_device_h device = nullptr;
vx_queue_h q = nullptr;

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

std::vector<uint16_t> readPaddedfp16FromFile(const std::string& fileName, int oldRows, int oldCol, int paddedRows, int paddedCols) {
	std::vector<uint16_t> raw = readFp16FromFile(fileName, oldRows * oldCol);
	std::vector<uint16_t> padded(paddedRows * paddedCols, 0);
	for (int r = 0; r < oldRows; r++) {
        for (int c = 0; c < oldCol; c++) {
            padded[r * paddedCols + c] = raw[r * oldCol + c];
        }
    }

	return padded;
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

void readRaysFromFile(std::ifstream& testingData, int PATCH, std::vector<float>& rays) {
	const int x0 = (WIDTH  - PATCH) / 2;
	const int y0 = (HEIGHT - PATCH) / 2;

	const std::streamoff headerBytes = testingData.tellg();
	for (int py = 0; py < PATCH; py++) {
		for (int px = 0; px < PATCH; px++) {
			std::streamoff pixel  = (std::streamoff)(y0 + py) * WIDTH + (x0 + px);
			std::streamoff offset = headerBytes + pixel * FLOATS_PER_ROW * sizeof(float);

			testingData.seekg(offset, std::ios::beg);
			testingData.read(reinterpret_cast<char*>(rays.data() + (py * PATCH + px) * 3), sizeof(float) * 3);
		}
	}
}

template <typename T>
void createBuffer(vx_buffer_h& buffer, std::vector<T>& data, uint64_t* kernelArgsParam, uint32_t flag = VX_MEM_READ) {
	CHECK(vx_buffer_create(device, data.size() * sizeof(T), flag, &buffer));
	CHECK(vx_buffer_address(buffer, kernelArgsParam));
	CHECK(vx_enqueue_write(q, buffer, 0, data.data(), data.size() * sizeof(T), 0, nullptr, nullptr));
}

void createEmptyBuffer(vx_buffer_h& buffer, uint64_t size, uint64_t* kernelArgsParam, uint32_t flag = VX_MEM_READ) {
	CHECK(vx_buffer_create(device, size, flag, &buffer));
	CHECK(vx_buffer_address(buffer, kernelArgsParam));
}



int main() {
	CHECK(vx_device_open(0, &device));
    
	vx_queue_info_t qInfo = { sizeof(qInfo), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    CHECK(vx_queue_create(device, &qInfo, &q));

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
	const int PATCH = 4;
	const int numRaysToRender = PATCH * PATCH;
	rays.resize(numRaysToRender * 3);
	readRaysFromFile(testingData, PATCH, rays);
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
	// color_MLP.0.weight (64, 43)   8x48  48x64 = 8x64
	// color_MLP.0.bias (64,)
	// color_MLP.2.weight (64, 64)
	// color_MLP.2.bias (64,)
	// color_MLP.4.weight (3, 64)    padded to 64x8
	// color_MLP.4.bias (3,)         
	// occpuancy is 128 by 128 by 128 bits, or 256kb
	
	#pragma region read from file
	const int occupancySize = (128 * 128 * 128) / 8;
	std::vector<uint8_t> occupancyBytes(occupancySize);
	readFromFile("./ngp/weights/occupancy_grid.bin", reinterpret_cast<char*>(occupancyBytes.data()), occupancySize);

	std::vector<std::vector<uint16_t>> densityMLPWeights(2);
	densityMLPWeights[0] = readFp16FromFile("./ngp/weights/density_MLP.0.weight.bin", 64 * 32);
	densityMLPWeights[1] = readFp16FromFile("./ngp/weights/density_MLP.2.weight.bin", 16 * 64);
	
	std::vector<std::vector<float>> densityMLPBias = {std::vector<float>(64), std::vector<float>(16)};
	readFromFile("./ngp/weights/density_MLP.0.bias.bin", reinterpret_cast<char*>(densityMLPBias[0].data()), (64) * sizeof(float));
	readFromFile("./ngp/weights/density_MLP.2.bias.bin", reinterpret_cast<char*>(densityMLPBias[1].data()), (16) * sizeof(float));

	std::vector<std::vector<uint16_t>> colorMLPWeights(3);
	colorMLPWeights[0]/*.resize(64 * 43);*/ = readPaddedfp16FromFile("./ngp/weights/color_MLP.0.weight.bin", 64, 43, 64, 48);
	colorMLPWeights[1]/*.resize(64 * 64);*/ = readFp16FromFile(      "./ngp/weights/color_MLP.2.weight.bin", 64 * 64);
	colorMLPWeights[2]/*.resize(3 * 64);*/  = readPaddedfp16FromFile("./ngp/weights/color_MLP.4.weight.bin",  3, 64, 8, 64);


	// readFromFile("./ngp/weights/color_MLP.0.weight.bin", reinterpret_cast<char*>(colorMLPWeights[0].data()), (64 * 43) * sizeof(float));
	// readFromFile("./ngp/weights/color_MLP.2.weight.bin", reinterpret_cast<char*>(colorMLPWeights[1].data()), (64 * 64) * sizeof(float));
	// readFromFile("./ngp/weights/color_MLP.4.weight.bin", reinterpret_cast<char*>(colorMLPWeights[2].data()), ( 3 * 64) * sizeof(float));
	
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
	uint32_t k1Block[1] = {64};
	uint32_t k1Grid[1]  = {numBlocks};
	std::cout << "kernel 1: " <<  k1Grid[0] << ", " << k1Block[0] << std::endl;
	
	uint32_t maxRows = numRays * SAMPLES_PER_RAY; // worst case if every sample is in the box
	uint32_t maxRowsMultipleOf8 = ((maxRows + 7) / 8) * 8; // round up to a multiple of 8
	uint32_t k2Block[1] = {8};
	uint32_t k2Grid[1]  = {(uint32_t)(maxRowsMultipleOf8 / 8)};
	std::cout << "kernel 2: " <<  k1Grid[0] << ", " << k1Block[0] << std::endl;
	
	std::cout << "kernel 3: " <<  k1Grid[0] << ", " << k1Block[0] << std::endl;

	sample_point_kernel_arg_t sampleKernelArgs {};
	sampleKernelArgs.numRays = numRays;
	std::copy(camOrigin.begin(), camOrigin.end(), sampleKernelArgs.camOrigin);
	
	
	#pragma region set up all the buffers and shit
	vx_buffer_h rayBuffer = nullptr;
	createBuffer(rayBuffer, rays, &sampleKernelArgs.rayBuffer);
		
	vx_buffer_h lookupTableBuffer = nullptr;
	createBuffer(lookupTableBuffer, lookupTables, &sampleKernelArgs.lookupTable);

	vx_buffer_h bufferOffset = nullptr;
	std::vector<int> temp = {0};
	createBuffer(bufferOffset, temp, &sampleKernelArgs.bufferOffset, VX_MEM_READ_WRITE);

	vx_buffer_h featureBuffer = nullptr;
	std::vector<uint16_t> tempVectorToZeroOutBuffer(numRays * SAMPLES_PER_RAY * 32, (uint16_t) 0);
	createBuffer(featureBuffer, tempVectorToZeroOutBuffer, &sampleKernelArgs.featureBuffer, VX_MEM_READ_WRITE);

	vx_buffer_h occupancyBuffer = nullptr;
	createBuffer(occupancyBuffer, occupancyBytes, &sampleKernelArgs.occupancyGrid);

	vx_buffer_h rayPosEncodingBuffer = nullptr;
	createEmptyBuffer(rayPosEncodingBuffer, sizeof(float) * 27 * numRays, &sampleKernelArgs.rayPosEncodingPtr, VX_MEM_READ_WRITE);

	vx_buffer_h rowRayLookupBuffer = nullptr;
	createEmptyBuffer(rowRayLookupBuffer, sizeof(uint32_t) * numRays * SAMPLES_PER_RAY, &sampleKernelArgs.rowRayLookupPtr, VX_MEM_READ_WRITE);
	
	vx_buffer_h rayToSampleOffsetBuffer = nullptr;
	createEmptyBuffer(rayToSampleOffsetBuffer, sizeof(uint32_t) * numRays, &sampleKernelArgs.rayToSampleOffsetPtr, VX_MEM_READ_WRITE);
	
	vx_buffer_h rayToNumSamplesBuffer = nullptr;
	createEmptyBuffer(rayToNumSamplesBuffer, sizeof(uint32_t) * numRays, &sampleKernelArgs.rayToNumSamplesPtr, VX_MEM_READ_WRITE);




	tensor_kernel_arg_t tensorKernelArgs = {};
	CHECK(vx_buffer_address(featureBuffer, &tensorKernelArgs.densityInput));
	CHECK(vx_buffer_address(bufferOffset, &tensorKernelArgs.totalRowsAddr));
	CHECK(vx_buffer_address(rayPosEncodingBuffer, &tensorKernelArgs.rayPosEncodingPtr));
	CHECK(vx_buffer_address(rowRayLookupBuffer, &tensorKernelArgs.rowRayLookupPtr));

	vx_buffer_h densityMLPWeightBuffers[2] = {nullptr};
	vx_buffer_h densityMLPBiasBuffers[2] = {nullptr};
	for (int i = 0; i < densityMLPWeights.size(); i++) {
		createBuffer(densityMLPWeightBuffers[i], densityMLPWeights[i], &tensorKernelArgs.densityMLPWeightsAddr[i]);
		createBuffer(densityMLPBiasBuffers[i], densityMLPBias[i], &tensorKernelArgs.densityMLPBiasAddr[i]);
	}

	vx_buffer_h densityL1Output = nullptr;
	createEmptyBuffer(densityL1Output, k2Grid[0] * 8 * 64 * sizeof(uint32_t), &tensorKernelArgs.densityL1Output, VX_MEM_READ_WRITE);
	
	vx_buffer_h densityL2InputScratch = nullptr;
	createEmptyBuffer(densityL2InputScratch, k2Grid[0] * 8 * 64 * sizeof(uint16_t), &tensorKernelArgs.densityL2InputScratch, VX_MEM_READ_WRITE);

	vx_buffer_h densityL2Output = nullptr;
	createEmptyBuffer(densityL2Output, k2Grid[0] * 8 * 16 * sizeof(uint32_t), &tensorKernelArgs.densityL2Output, VX_MEM_READ_WRITE);

	vx_buffer_h densityOutput = nullptr;
	createEmptyBuffer(densityOutput, sizeof(float) * 16 * maxRowsMultipleOf8, &tensorKernelArgs.densityOutput, VX_MEM_READ_WRITE);
	

	vx_buffer_h colorMLPWeightBuffers[3] = {nullptr};
	vx_buffer_h colorMLPBiasBuffers[3] = {nullptr};
	for (int i = 0; i < colorMLPWeights.size(); i++) {
		createBuffer(colorMLPWeightBuffers[i], colorMLPWeights[i], &tensorKernelArgs.colorMLPWeightsAddr[i], VX_MEM_READ);
		createBuffer(colorMLPBiasBuffers[i],   colorMLPBias[i],    &tensorKernelArgs.colorMLPBiasAddr[i],    VX_MEM_READ);
	}
	
	vx_buffer_h colorInputBuffer = nullptr;
	createEmptyBuffer(colorInputBuffer, k2Grid[0] * 8 * 64 * sizeof(uint16_t), &tensorKernelArgs.colorInput, VX_MEM_READ_WRITE);

	vx_buffer_h colorInputBufferFP32 = nullptr;
	createEmptyBuffer(colorInputBufferFP32, k2Grid[0] * 8 * 64 * sizeof(float), &tensorKernelArgs.colorBuf32Ptr, VX_MEM_READ_WRITE);

	vx_buffer_h colorInputBufferFP16 = nullptr;
	createEmptyBuffer(colorInputBufferFP16, k2Grid[0] * 8 * 64 * sizeof(float), &tensorKernelArgs.colorBuf16Ptr, VX_MEM_READ_WRITE);

	vx_buffer_h colorOutputBuffer = nullptr;
	createEmptyBuffer(colorOutputBuffer, sizeof(float) * 3 * maxRowsMultipleOf8, &tensorKernelArgs.colorOut, VX_MEM_READ_WRITE);

	#pragma endregion 

	accumulation_kernel_arg_t accumulationArgs = {};
	accumulationArgs.numRays = numRays;
	CHECK(vx_buffer_address(densityOutput, &accumulationArgs.densityMLPOutputPtr));
	CHECK(vx_buffer_address(colorOutputBuffer, &accumulationArgs.colorMLPOutputPtr));
	CHECK(vx_buffer_address(rayToSampleOffsetBuffer, &accumulationArgs.rayToSampleOffsetPtr));
	CHECK(vx_buffer_address(rayToNumSamplesBuffer, &accumulationArgs.rayToNumSamplesPtr));

	vx_buffer_h finalColorBuffer = nullptr;
	createEmptyBuffer(finalColorBuffer, sizeof(float) * 3 * numRays, &accumulationArgs.colorOut, VX_MEM_READ_WRITE);



	vx_module_h module_ = nullptr;
    vx_kernel_h samplePointKernel = nullptr;
	vx_kernel_h tensorKernel = nullptr;
	vx_kernel_h accumulationKernel = nullptr;
    CHECK(vx_module_load_file(device, kernel_file, &module_));
    CHECK(vx_module_get_kernel(module_, "samplePointKernel", &samplePointKernel));
    CHECK(vx_module_get_kernel(module_, "tensor_kernel_main", &tensorKernel));
    CHECK(vx_module_get_kernel(module_, "accumulation_kernel_main", &accumulationKernel));



    vx_launch_info_t sampleKernelLaunchInfo {};
	sampleKernelLaunchInfo.struct_size = sizeof(sampleKernelLaunchInfo);
	sampleKernelLaunchInfo.kernel      = samplePointKernel;
	sampleKernelLaunchInfo.args_host   = &sampleKernelArgs;
	sampleKernelLaunchInfo.args_size   = sizeof(sampleKernelArgs);
	sampleKernelLaunchInfo.ndim        = 1;
	sampleKernelLaunchInfo.grid_dim[0] = k1Grid[0];
	sampleKernelLaunchInfo.block_dim[0]= k1Block[0];

	vx_launch_info_t tensorKernelLaunchInfo {};
	tensorKernelLaunchInfo.struct_size = sizeof(tensorKernelLaunchInfo);
	tensorKernelLaunchInfo.kernel      = tensorKernel;
	tensorKernelLaunchInfo.args_host   = &tensorKernelArgs;
	tensorKernelLaunchInfo.args_size   = sizeof(tensorKernelArgs);
	tensorKernelLaunchInfo.ndim        = 1;
	tensorKernelLaunchInfo.grid_dim[0] = k2Grid[0];
	tensorKernelLaunchInfo.block_dim[0]= k2Block[0];

	vx_launch_info_t accumulationKernelLaunchInfo {};
	accumulationKernelLaunchInfo.struct_size = sizeof(accumulationKernelLaunchInfo);
	accumulationKernelLaunchInfo.kernel      = accumulationKernel;
	accumulationKernelLaunchInfo.args_host   = &accumulationArgs;
	accumulationKernelLaunchInfo.args_size   = sizeof(accumulationArgs);
	accumulationKernelLaunchInfo.ndim        = 1;
	accumulationKernelLaunchInfo.grid_dim[0] = k1Grid[0];
	accumulationKernelLaunchInfo.block_dim[0]= k1Block[0];

    vx_event_h k1LaunchEvent = nullptr;
    vx_event_h k2LaunchEvent = nullptr;
    vx_event_h k3LaunchEvent = nullptr;
	vx_event_h read_ev = nullptr;
	vx_event_h read_ev2 = nullptr;
	vx_event_h read_ev3 = nullptr;
	vx_event_h read_ev4 = nullptr;
	std::cout << "launching kernels" << std::endl;
	uint32_t counterRaw = 0;
	std::vector<float> colorReadback(3 * numRays); 
	std::vector<float> densityReadback(16 * (size_t)maxRowsMultipleOf8); 
	std::vector<float> colorMLPReadback(3 * (size_t)maxRowsMultipleOf8); 

	auto start = std::chrono::system_clock::now();
    CHECK(vx_enqueue_launch(q, &sampleKernelLaunchInfo,       0, nullptr,        &k1LaunchEvent));
    CHECK(vx_enqueue_launch(q, &tensorKernelLaunchInfo,       1, &k1LaunchEvent, &k2LaunchEvent));
    CHECK(vx_enqueue_launch(q, &accumulationKernelLaunchInfo, 1, &k2LaunchEvent, &k3LaunchEvent));

    // CHECK(vx_enqueue_read(q, colorReadback.data(), densityOutput, 0, colorReadback.size() * sizeof(float), 1, &k3LaunchEvent, &read_ev));
	CHECK(vx_enqueue_read(q, &counterRaw,             bufferOffset,     0, sizeof(uint32_t),                             1, &k3LaunchEvent, &read_ev));
	CHECK(vx_enqueue_read(q, densityReadback.data(),  densityOutput,    0, densityReadback.size()    * sizeof(float),    1, &k3LaunchEvent, &read_ev2));
	CHECK(vx_enqueue_read(q, colorMLPReadback.data(), colorOutputBuffer,0, colorMLPReadback.size()   * sizeof(float),    1, &k3LaunchEvent, &read_ev3));
	CHECK(vx_enqueue_read(q, colorReadback.data(),    finalColorBuffer, 0, colorReadback.size() * sizeof(float),         1, &k3LaunchEvent, &read_ev4));

    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    CHECK(vx_event_wait_value(read_ev2, 1, VX_TIMEOUT_INFINITE));
    CHECK(vx_event_wait_value(read_ev3, 1, VX_TIMEOUT_INFINITE));
    CHECK(vx_event_wait_value(read_ev4, 1, VX_TIMEOUT_INFINITE));
	auto end = std::chrono::system_clock::now();
	std::chrono::duration<double> elapsed = end - start;
	std::cout << elapsed.count() << std::endl;

	std::cout << "colors read back from program:" << std::endl; 
	for (int i = 0; i < colorReadback.size(); i += 3) {
		std::cout << colorReadback[i] << ", " << colorReadback[i+1] << ", " << colorReadback[i+2] << std::endl;
	}
	std::cout << "--------------" << std::endl; 

  
    vx_event_release(read_ev);
    vx_event_release(k1LaunchEvent);
    vx_event_release(k2LaunchEvent);
    vx_event_release(k3LaunchEvent);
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
