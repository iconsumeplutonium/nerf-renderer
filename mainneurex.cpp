#include <rvfloats.h>
#include <vortex2.h>
#define NEUREX_HOST
#include "common_neurex.h"
#include "neurex.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <chrono>
#include <algorithm>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

const char* kernel_file = "kernel.vxbin";
const char* testing_file = "./ngp/testing_data.bin";   // made by converting testing_data_800x800.pkl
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


const int FLOATS_PER_ROW = 9;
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



// usage: ./nerf [--no-pipeline] [--no-gc] [--fused] [--batch N] [--rpt N]
//   --fused       : one fused launch, encoder warps and MLP warps overlap inside it (no grid cache, ignores --batch/--rpt)
//   --no-pipeline : encode everything, then run the whole MLP (the original serialized flow), all on one queue
//   --no-gc       : no grid cache for the coarse levels
//   --batch N     : rows per batch (multiple of 8, default 1024 = NeuRex-Edge)
//   --rpt N       : rows per encode thread (1..8, default 8). the grid cache can only hit across rows of the same thread
int main(int argc, char** argv) {
	bool usePipeline = true, useGridCache = true, useFused = false;
	uint32_t batchRows = 1024, rowsPerThread = 8;
	for (int a = 1; a < argc; a++) {
		std::string arg = argv[a];
		if (arg == "--no-pipeline") usePipeline = false;
		else if (arg == "--no-gc") useGridCache = false;
		else if (arg == "--fused") useFused = true;
		else if (arg == "--batch" && a + 1 < argc) batchRows = (uint32_t)std::atoi(argv[++a]);
		else if (arg == "--rpt" && a + 1 < argc) rowsPerThread = (uint32_t)std::atoi(argv[++a]);
		// anything else (like the -n64 the makefile passes) is ignored
	}
	batchRows = std::max<uint32_t>(8, (batchRows / 8) * 8);
	rowsPerThread = std::min<uint32_t>(std::max<uint32_t>(1, rowsPerThread), NEUREX_MAX_RPT);
	if (useFused) useGridCache = false;   // the fused kernel handles one row per thread, so there is no grid cache

	CHECK(vx_device_open(0, &device));
    
	vx_queue_info_t qInfo = { sizeof(qInfo), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    CHECK(vx_queue_create(device, &qInfo, &q));

	std::ifstream testingData(testing_file, std::ios::binary);
	if (!testingData) {
		std::cout << testing_file << " doesnt exist" << std::endl;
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
	const int PATCH = 8;
	rays.resize(PATCH * PATCH * 3);
	readRaysFromFile(testingData, PATCH, rays);
	testingData.close();
	const uint32_t numRays = rays.size() / 3;
	
	
	#pragma region read from file
	const int occupancySize = (128 * 128 * 128) / 8;
	std::vector<uint8_t> occupancyBytes(occupancySize);
	readFromFile("./ngp/neurex-weights/occupancy_grid.bin", reinterpret_cast<char*>(occupancyBytes.data()), occupancySize);

	std::vector<std::vector<uint16_t>> densityMLPWeights(2);
	densityMLPWeights[0] = readFp16FromFile("./ngp/neurex-weights/density_MLP.0.weight.bin", 64 * 32);
	densityMLPWeights[1] = readFp16FromFile("./ngp/neurex-weights/density_MLP.2.weight.bin", 16 * 64);
	
	std::vector<std::vector<float>> densityMLPBias = {std::vector<float>(64), std::vector<float>(16)};
	readFromFile("./ngp/neurex-weights/density_MLP.0.bias.bin", reinterpret_cast<char*>(densityMLPBias[0].data()), (64) * sizeof(float));
	readFromFile("./ngp/neurex-weights/density_MLP.2.bias.bin", reinterpret_cast<char*>(densityMLPBias[1].data()), (16) * sizeof(float));

	std::vector<std::vector<uint16_t>> colorMLPWeights(3);
	colorMLPWeights[0] = readPaddedfp16FromFile("./ngp/neurex-weights/color_MLP.0.weight.bin", 64, 43, 64, 48);
	colorMLPWeights[1] = readFp16FromFile(      "./ngp/neurex-weights/color_MLP.2.weight.bin", 64 * 64);
	colorMLPWeights[2] = readPaddedfp16FromFile("./ngp/neurex-weights/color_MLP.4.weight.bin",  3, 64, 8, 64);

	std::vector<std::vector<float>> colorMLPBias(3);
	colorMLPBias[0].resize(64);
	colorMLPBias[1].resize(64);
	colorMLPBias[2].resize(3 );
	readFromFile("./ngp/neurex-weights/color_MLP.0.bias.bin", reinterpret_cast<char*>(colorMLPBias[0].data()), (64) * sizeof(float));
	readFromFile("./ngp/neurex-weights/color_MLP.2.bias.bin", reinterpret_cast<char*>(colorMLPBias[1].data()), (64) * sizeof(float));
	readFromFile("./ngp/neurex-weights/color_MLP.4.bias.bin", reinterpret_cast<char*>(colorMLPBias[2].data()), ( 3) * sizeof(float));
	
	// combine all 16 lookup tables into one big ass vector for simplicity
	std::vector<float> lookupTables;
	const int VALUES_PER_TABLE = HASH_TABLE_SIZE * FEATURES_PER_LOOKUP;
	lookupTables.resize(VALUES_PER_TABLE * 16);
	for (int i = 0; i < (int) 16; i++) {
		std::string fileName = "./ngp/neurex-weights/lookup_tables." + std::to_string(i) + ".bin";
		readFromFile(fileName, reinterpret_cast<char*>(lookupTables.data() + i * VALUES_PER_TABLE), VALUES_PER_TABLE * sizeof(float));

	}
	std::cout << lookupTables.size() << std::endl;
	#pragma endregion



	// ---------------------------------------------------------------------------------------------------------
	// sizes. every subgrid's rows are padded up to a multiple of 8, so there can be up to NUM_SUBGRIDS * 7 padding rows
	// ---------------------------------------------------------------------------------------------------------
	const uint32_t maxRows   = ((numRays * SAMPLES_PER_RAY + NUM_SUBGRIDS * 8 + 7) / 8) * 8;
	const uint32_t maxBlocks = maxRows / 8;

	uint32_t k1Block[1];
	uint32_t k1Grid[1];
	CHECK(vx_device_max_occupancy_grid(device, 1, &numRays, &k1Block[0], &k1Grid[0]));
	std::cout << "per-ray kernels: " << k1Grid[0] << ", " << k1Block[0] << std::endl;

	// a second queue so the MLP of batch i can run while the encoder works on batch i+1
	vx_queue_h q2 = q;
	if (usePipeline) {
		vx_queue_info_t q2Info = { sizeof(q2Info), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
		CHECK(vx_queue_create(device, &q2Info, &q2));
	}

	#pragma region buffers
	sample_kernel_arg_t sampleArgs {};
	sampleArgs.numRays = numRays;
	std::copy(camOrigin.begin(), camOrigin.end(), sampleArgs.camOrigin);

	vx_buffer_h rayBuffer = nullptr;
	createBuffer(rayBuffer, rays, &sampleArgs.rayBuffer);

	vx_buffer_h occupancyBuffer = nullptr;
	createBuffer(occupancyBuffer, occupancyBytes, &sampleArgs.occupancyGrid);

	vx_buffer_h rayPosEncodingBuffer = nullptr;
	createEmptyBuffer(rayPosEncodingBuffer, sizeof(float) * 27 * numRays, &sampleArgs.rayPosEncodingPtr, VX_MEM_READ_WRITE);

	std::vector<uint32_t> bucketCount(NUM_SORT_BUCKETS, 0);
	vx_buffer_h bucketCountBuffer = nullptr;
	createBuffer(bucketCountBuffer, bucketCount, &sampleArgs.bucketCountPtr, VX_MEM_READ_WRITE);

	std::vector<uint32_t> bucketCursor(NUM_SORT_BUCKETS, 0);   // overwritten once the host knows the counts
	vx_buffer_h bucketCursorBuffer = nullptr;
	createBuffer(bucketCursorBuffer, bucketCursor, &sampleArgs.bucketCursorPtr, VX_MEM_READ_WRITE);

	// zero filled, so padding rows have a defined position (0,0,0) and belong to ray 0
	std::vector<float> sortedPosInit(maxRows * 3, 0.0f);
	vx_buffer_h sortedPosBuffer = nullptr;
	createBuffer(sortedPosBuffer, sortedPosInit, &sampleArgs.sortedPosPtr, VX_MEM_READ_WRITE);

	std::vector<uint32_t> rowRayInit(maxRows, 0);
	vx_buffer_h rowRayLookupBuffer = nullptr;
	createBuffer(rowRayLookupBuffer, rowRayInit, &sampleArgs.rowRayLookupPtr, VX_MEM_READ_WRITE);

	vx_buffer_h rowOfSampleBuffer = nullptr;
	createEmptyBuffer(rowOfSampleBuffer, sizeof(uint32_t) * numRays * SAMPLES_PER_RAY, &sampleArgs.rowOfSamplePtr, VX_MEM_READ_WRITE);

	// encode kernel
	encode_kernel_arg_t encodeBaseArgs {};
	encodeBaseArgs.rowsPerThread = rowsPerThread;
	encodeBaseArgs.useGridCache  = useGridCache ? 1 : 0;
	CHECK(vx_buffer_address(sortedPosBuffer, &encodeBaseArgs.sortedPosPtr));

	vx_buffer_h lookupTableBuffer = nullptr;
	createBuffer(lookupTableBuffer, lookupTables, &encodeBaseArgs.lookupTable);

	std::vector<uint16_t> featureInit(maxRows * 32, (uint16_t) 0);
	vx_buffer_h featureBuffer = nullptr;
	createBuffer(featureBuffer, featureInit, &encodeBaseArgs.featureBuffer, VX_MEM_READ_WRITE);

	std::vector<uint32_t> statsInit(2, 0);
	vx_buffer_h statsBuffer = nullptr;
	createBuffer(statsBuffer, statsInit, &encodeBaseArgs.statsPtr, VX_MEM_READ_WRITE);

	// MLP kernel
	tensor_kernel_arg_t tensorBaseArgs = {};
	CHECK(vx_buffer_address(featureBuffer, &tensorBaseArgs.densityInput));
	CHECK(vx_buffer_address(rayPosEncodingBuffer, &tensorBaseArgs.rayPosEncodingPtr));
	CHECK(vx_buffer_address(rowRayLookupBuffer, &tensorBaseArgs.rowRayLookupPtr));

	vx_buffer_h densityMLPWeightBuffers[2] = {nullptr};
	vx_buffer_h densityMLPBiasBuffers[2] = {nullptr};
	for (int i = 0; i < densityMLPWeights.size(); i++) {
		createBuffer(densityMLPWeightBuffers[i], densityMLPWeights[i], &tensorBaseArgs.densityMLPWeightsAddr[i]);
		createBuffer(densityMLPBiasBuffers[i], densityMLPBias[i], &tensorBaseArgs.densityMLPBiasAddr[i]);
	}

	// scratch buffers are indexed by the GLOBAL block number, so batches never share scratch space
	vx_buffer_h densityL1Output = nullptr;
	createEmptyBuffer(densityL1Output, maxBlocks * 8 * 64 * sizeof(uint32_t), &tensorBaseArgs.densityL1Output, VX_MEM_READ_WRITE);

	vx_buffer_h densityL2InputScratch = nullptr;
	createEmptyBuffer(densityL2InputScratch, maxBlocks * 8 * 64 * sizeof(uint16_t), &tensorBaseArgs.densityL2InputScratch, VX_MEM_READ_WRITE);

	vx_buffer_h densityL2Output = nullptr;
	createEmptyBuffer(densityL2Output, maxBlocks * 8 * 16 * sizeof(uint32_t), &tensorBaseArgs.densityL2Output, VX_MEM_READ_WRITE);

	vx_buffer_h densityOutput = nullptr;
	createEmptyBuffer(densityOutput, sizeof(float) * 16 * maxRows, &tensorBaseArgs.densityOutput, VX_MEM_READ_WRITE);

	vx_buffer_h colorMLPWeightBuffers[3] = {nullptr};
	vx_buffer_h colorMLPBiasBuffers[3] = {nullptr};
	for (int i = 0; i < colorMLPWeights.size(); i++) {
		createBuffer(colorMLPWeightBuffers[i], colorMLPWeights[i], &tensorBaseArgs.colorMLPWeightsAddr[i], VX_MEM_READ);
		createBuffer(colorMLPBiasBuffers[i],   colorMLPBias[i],    &tensorBaseArgs.colorMLPBiasAddr[i],    VX_MEM_READ);
	}

	vx_buffer_h colorInputBuffer = nullptr;
	createEmptyBuffer(colorInputBuffer, maxBlocks * 8 * 64 * sizeof(uint16_t), &tensorBaseArgs.colorInput, VX_MEM_READ_WRITE);

	vx_buffer_h colorInputBufferFP32 = nullptr;
	createEmptyBuffer(colorInputBufferFP32, maxBlocks * 8 * 64 * sizeof(float), &tensorBaseArgs.colorBuf32Ptr, VX_MEM_READ_WRITE);

	vx_buffer_h colorInputBufferFP16 = nullptr;
	createEmptyBuffer(colorInputBufferFP16, maxBlocks * 8 * 64 * sizeof(float), &tensorBaseArgs.colorBuf16Ptr, VX_MEM_READ_WRITE);

	vx_buffer_h colorOutputBuffer = nullptr;
	createEmptyBuffer(colorOutputBuffer, sizeof(float) * 3 * maxRows, &tensorBaseArgs.colorOut, VX_MEM_READ_WRITE);

	// accumulation kernel
	accumulation_kernel_arg_t accumulationArgs = {};
	accumulationArgs.numRays = numRays;
	CHECK(vx_buffer_address(densityOutput, &accumulationArgs.densityMLPOutputPtr));
	CHECK(vx_buffer_address(colorOutputBuffer, &accumulationArgs.colorMLPOutputPtr));
	CHECK(vx_buffer_address(rowOfSampleBuffer, &accumulationArgs.rowOfSamplePtr));

	vx_buffer_h finalColorBuffer = nullptr;
	createEmptyBuffer(finalColorBuffer, sizeof(float) * 3 * numRays, &accumulationArgs.colorOut, VX_MEM_READ_WRITE);
	#pragma endregion

	vx_module_h module_ = nullptr;
	vx_kernel_h countKernel = nullptr, scatterKernel = nullptr, encodeKernel = nullptr, tensorKernel = nullptr, accumulationKernel = nullptr, fusedKernel = nullptr;
	CHECK(vx_module_load_file(device, kernel_file, &module_));
	CHECK(vx_module_get_kernel(module_, "sampleCountKernel", &countKernel));
	CHECK(vx_module_get_kernel(module_, "sampleScatterKernel", &scatterKernel));
	CHECK(vx_module_get_kernel(module_, "encodeKernel", &encodeKernel));
	CHECK(vx_module_get_kernel(module_, "tensor_kernel_main", &tensorKernel));
	CHECK(vx_module_get_kernel(module_, "accumulation_kernel_main", &accumulationKernel));
	CHECK(vx_module_get_kernel(module_, "fusedKernel", &fusedKernel));

	auto makeLaunch = [](vx_kernel_h kernel, void* args, size_t argsSize, uint32_t grid, uint32_t block) {
		vx_launch_info_t info {};
		info.struct_size  = sizeof(info);
		info.kernel       = kernel;
		info.args_host    = args;
		info.args_size    = argsSize;
		info.ndim         = 1;
		info.grid_dim[0]  = grid;
		info.block_dim[0] = block;
		return info;
	};

	std::cout << "launching kernels (" << (useFused ? "fused" : usePipeline ? "pipelined" : "serialized") << ", grid cache " << (useGridCache ? "on" : "off")
	          << ", restricted hashing from level " << RH_START_LEVEL << ", batch " << batchRows << " rows)" << std::endl;
	auto start = std::chrono::system_clock::now();

	// ---- 1. count how many samples land in each subgrid
	vx_launch_info_t countInfo = makeLaunch(countKernel, &sampleArgs, sizeof(sampleArgs), k1Grid[0], k1Block[0]);
	vx_event_h countEvent = nullptr, histEvent = nullptr;
	CHECK(vx_enqueue_launch(q, &countInfo, 0, nullptr, &countEvent));
	std::vector<uint32_t> hist(NUM_SORT_BUCKETS, 0);
	CHECK(vx_enqueue_read(q, hist.data(), bucketCountBuffer, 0, hist.size() * sizeof(uint32_t), 1, &countEvent, &histEvent));
	CHECK(vx_event_wait_value(histEvent, 1, VX_TIMEOUT_INFINITE));   // the host needs these counts to size everything else

	// ---- host: sorted layout + batches
	NeurexLayout layout = neurexBuildLayout(hist, batchRows);
	uint32_t usedSubgrids = 0, realRows = 0;
	for (uint32_t c : layout.subgridCount) { usedSubgrids += (c > 0); realRows += c; }
	std::cout << "samples: " << realRows << " (padded to " << layout.totalRows << ") in " << usedSubgrids << "/" << NUM_SUBGRIDS
	          << " subgrids, " << layout.batches.size() << " batches" << std::endl;

	// ---- 2. scatter samples into subgrid-sorted order
	vx_event_h cursorEvent = nullptr, scatterEvent = nullptr;
	CHECK(vx_enqueue_write(q, bucketCursorBuffer, 0, layout.cursorInit.data(), layout.cursorInit.size() * sizeof(uint32_t), 0, nullptr, &cursorEvent));
	vx_launch_info_t scatterInfo = makeLaunch(scatterKernel, &sampleArgs, sizeof(sampleArgs), k1Grid[0], k1Block[0]);
	CHECK(vx_enqueue_launch(q, &scatterInfo, 1, &cursorEvent, &scatterEvent));

	// ---- 3 + 4. hash encoding and MLP, per batch (or all at once when not pipelined)
	// all arg structs and launch infos are built up front and stay alive (and don't move) until the queues are drained
	std::vector<NeurexBatch> work = layout.batches;
	if (!usePipeline && layout.totalRows > 0) work = { NeurexBatch{0, layout.totalRows} };   // one big batch covering the padding too
	std::vector<encode_kernel_arg_t> encodeArgs(work.size(), encodeBaseArgs);
	std::vector<tensor_kernel_arg_t> tensorArgs(work.size(), tensorBaseArgs);
	std::vector<vx_launch_info_t> encodeInfos(work.size()), tensorInfos(work.size());
	for (size_t b = 0; b < work.size(); b++) {
		encodeArgs[b].rowBase  = work[b].rowStart;
		encodeArgs[b].rowCount = work[b].rows;

		uint32_t threads = (work[b].rows + rowsPerThread - 1) / rowsPerThread;
		uint32_t eBlock[1], eGrid[1];
		CHECK(vx_device_max_occupancy_grid(device, 1, &threads, &eBlock[0], &eGrid[0]));
		encodeInfos[b] = makeLaunch(encodeKernel, &encodeArgs[b], sizeof(encode_kernel_arg_t), eGrid[0], eBlock[0]);

		tensorArgs[b].totalRows = layout.totalRows;
		tensorArgs[b].blockBase = work[b].rowStart / 8;
		// need 8 threads per block because the tensor core tile is 8 rows
		tensorInfos[b] = makeLaunch(tensorKernel, &tensorArgs[b], sizeof(tensor_kernel_arg_t), (work[b].rows + 7) / 8, 8);
	}

	std::vector<vx_event_h> encodeEvents(work.size(), nullptr), mlpEvents(work.size(), nullptr);
	fused_kernel_arg_t fusedArgs {};   // has to stay alive until the queue drains, so it lives at this scope
	if (useFused) {
		// one launch: CTA 2p encodes tile s while CTA 2p+1 runs the MLP on tile s-1 (see fusedKernel in kernel.cpp)
		fusedArgs.e = encodeBaseArgs;
		fusedArgs.t = tensorBaseArgs;
		fusedArgs.t.totalRows = layout.totalRows;
		fusedArgs.t.blockBase = 0;
		fusedArgs.numPairs    = 2;   // 1 core x 4 warps -> 2 encoder/MLP pairs, all 4 CTAs resident
		fusedArgs.barrierBase = 0;
		vx_launch_info_t fusedInfo = makeLaunch(fusedKernel, &fusedArgs, sizeof(fusedArgs), 2 * fusedArgs.numPairs, 8);
		vx_event_h fusedEvent = nullptr;
		CHECK(vx_enqueue_launch(q, &fusedInfo, 1, &scatterEvent, &fusedEvent));
		mlpEvents.assign(1, fusedEvent);   // the accumulation kernel below waits on this one event
	} else {
		vx_event_h prev = scatterEvent;
		for (size_t b = 0; b < work.size(); b++) {
			// two queues, but each encode waits for the previous MLP, so nothing overlaps (the version that renders correctly).
			// letting encode b+1 run while MLP b runs gave wrong images in simx
			CHECK(vx_enqueue_launch(q,  &encodeInfos[b], 1, &prev,            &encodeEvents[b]));
			CHECK(vx_enqueue_launch(q2, &tensorInfos[b], 1, &encodeEvents[b], &mlpEvents[b]));
			prev = mlpEvents[b];
		}
	}

	// ---- 5. accumulate. waits for every MLP batch
	vx_launch_info_t accumulationInfo = makeLaunch(accumulationKernel, &accumulationArgs, sizeof(accumulationArgs), k1Grid[0], k1Block[0]);
	vx_event_h accumulationEvent = nullptr, read_ev = nullptr, stats_ev = nullptr;
	std::vector<vx_event_h> accWait = mlpEvents;
	if (accWait.empty()) accWait.push_back(scatterEvent);   // nothing was sampled at all
	CHECK(vx_enqueue_launch(q2, &accumulationInfo, accWait.size(), accWait.data(), &accumulationEvent));

	std::vector<float> colorReadback(3 * numRays);
	std::vector<uint32_t> stats(2, 0);
	CHECK(vx_enqueue_read(q2, colorReadback.data(), finalColorBuffer, 0, colorReadback.size() * sizeof(float), 1, &accumulationEvent, &read_ev));
	CHECK(vx_enqueue_read(q2, stats.data(), statsBuffer, 0, stats.size() * sizeof(uint32_t), 1, &accumulationEvent, &stats_ev));
	CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

	for (uint32_t r = 0; r < numRays; r++) {
		std::cout << "ray " << r << ": ("
		          << colorReadback[r * 3 + 0] << ", "
		          << colorReadback[r * 3 + 1] << ", "
		          << colorReadback[r * 3 + 2] << ")\n";
	}
	CHECK(vx_event_wait_value(stats_ev, 1, VX_TIMEOUT_INFINITE));

	auto end = std::chrono::system_clock::now();
	std::chrono::duration<double> elapsed = end - start;
	std::cout << "took " << elapsed.count() << " seconds" << std::endl;
	if (useGridCache) {
		uint64_t total = (uint64_t)stats[0] + stats[1];
		std::cout << "grid cache: " << stats[0] << " hits, " << stats[1] << " misses"
		          << (total ? " (" + std::to_string(100.0 * stats[0] / total) + "% hit rate)" : "") << std::endl;
	}

	const int outW = PATCH, outH = PATCH;
	std::ofstream img("render3.ppm", std::ios::binary);
	img << "P6\n" << outW << " " << outH << "\n255\n";
	for (int y = 0; y < outH; y++) {
		for (int x = 0; x < outW; x++) {
			size_t ray = (size_t)y * PATCH + x;
			for (int c = 0; c < 3; c++) {
				float v = std::clamp(colorReadback[ray * 3 + c], 0.0f, 1.0f);
				unsigned char b = (unsigned char)(v * 255.0f + 0.5f);
				img.write(reinterpret_cast<char*>(&b), 1);
			}
		}
	}

	for (vx_event_h e : encodeEvents) if (e) vx_event_release(e);
	for (vx_event_h e : mlpEvents) if (e) vx_event_release(e);
	vx_event_release(stats_ev);
	vx_event_release(read_ev);
	vx_event_release(accumulationEvent);
	vx_event_release(scatterEvent);
	vx_event_release(cursorEvent);
	vx_event_release(histEvent);
	vx_event_release(countEvent);
	vx_buffer_release(rayBuffer);
	vx_kernel_release(countKernel);
	vx_kernel_release(scatterKernel);
	vx_kernel_release(encodeKernel);
	vx_kernel_release(tensorKernel);
	vx_kernel_release(accumulationKernel);
	vx_kernel_release(fusedKernel);
	vx_module_release(module_);
	if (usePipeline) vx_queue_release(q2);
	vx_queue_release(q);
	vx_device_dump_perf(device, stdout);
	vx_device_release(device);
	return 0;
}