import numpy as np
import torch
from torch import Tensor
from collections import OrderedDict
import os
from pathlib import Path
from neurex_hash import SUBGRID_RES, subgridIdFromCells, vertexIndex

WEIGHTS_DIR = Path(__file__).resolve().parent / "neurex-weights"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESOLUTIONS = [16, 22, 30, 42, 58, 80, 111, 153, 212, 294, 406, 561, 776, 1072, 1482, 2048]
HASH_MASK = (1 << 19) - 1
PRIME_Y = 2654435761
PRIME_Z = 805459861
GRID_RES: int = 128
NEAR: float = 2.0
FAR: float = 6.0
OUTPUT_PATH: Path = WEIGHTS_DIR.parent / "occupancy_grid.bin"


def loadBin(name: str, shape: tuple) -> torch.Tensor:
	path: Path = WEIGHTS_DIR / f"{name}.bin"
	data: np.ndarray = np.fromfile(path, dtype=np.float32)
	expected: int = int(np.prod(shape))
	if data.size != expected:
		raise ValueError(f"{path}: expected {expected} floats, found {data.size}")
	return torch.from_numpy(data).reshape(shape).to(device)


def loadDensityMLP() -> dict:
	return {
		"w0": loadBin("density_MLP.0.weight", (64, 32)),
		"b0": loadBin("density_MLP.0.bias",   (64,)),
		"w2": loadBin("density_MLP.2.weight", (16, 64)),
		"b2": loadBin("density_MLP.2.bias",   (16,)),
	}


# evaluates the density mlp. features is Nx32 features, result is a single value,t he density
def densityMLP(features: torch.Tensor, mlp: dict) -> torch.Tensor:
	h: Tensor = torch.relu(features @ mlp["w0"].T + mlp["b0"])
	out: Tensor = h @ mlp["w2"].T + mlp["b2"]
	return torch.exp(out[:, 0])  # output 0 is ln(density)


def loadLookupTables() -> torch.Tensor:
	return torch.stack([loadBin(f"lookup_tables.{i}", (524288, 2)) for i in range(16)])

def lerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
	return (1.0 - t) * a + t * b

def hashEncode(points: Tensor, tables: Tensor) -> Tensor:
	N: int = points.shape[0]
	feats: Tensor = torch.empty((N, 32), device=points.device, dtype=torch.float32)
	sid: Tensor = subgridIdFromCells(torch.floor(points * SUBGRID_RES).long().clamp(0, SUBGRID_RES - 1))
	for level, res in enumerate(RESOLUTIONS):
		p: Tensor = points * res
		base: Tensor = torch.floor(p)
		frac: Tensor = p - base
		b: Tensor = base.to(torch.int64)

		corner: list[Tensor] = []
		for c in range(8):
			x: Tensor = b[:, 0] + ((c >> 2) & 1)
			y: Tensor = b[:, 1] + ((c >> 1) & 1)
			z: Tensor = b[:, 2] + (c & 1)
			idx: Tensor = vertexIndex(level, sid, x, y, z)
			corner.append(tables[level][idx])  # (N, 2)

		fx: Tensor = frac[:, 0:1]
		fy: Tensor = frac[:, 1:2]
		fz: Tensor = frac[:, 2:3]

		c00: Tensor = lerp(corner[0b000], corner[0b100], fx)
		c01: Tensor = lerp(corner[0b001], corner[0b101], fx)
		c10: Tensor = lerp(corner[0b010], corner[0b110], fx)
		c11: Tensor = lerp(corner[0b011], corner[0b111], fx)
		c0: Tensor = lerp(c00, c10, fy)
		c1: Tensor = lerp(c01, c11, fy)
		feats[:, 2 * level : 2 * level + 2] = lerp(c0, c1, fz)

	return feats

@torch.no_grad()
def createOccupancyGrid(
	samplesPerRay: int = 16,
	samplesPerCell: int = 8,
	opacityThreshold: float = 0.01,
	chunkSize: int = 1 << 17,
	seed: int = 0,
) -> Tensor:
	mlp: dict[str, Tensor] = loadDensityMLP()
	tables: Tensor = loadLookupTables()
	gen: torch.Generator = torch.Generator(device=device)
	gen.manual_seed(seed)

	step: float = (FAR - NEAR) / samplesPerRay
	total: int = GRID_RES ** 3
	maxDensity: Tensor = torch.zeros(total, device=device)

	for start in range(0, total, chunkSize):
		end: int = min(start + chunkSize, total)
		n: int = end - start
		cellIdx: Tensor = torch.arange(start, end, device=device)

		cx: Tensor = (cellIdx % GRID_RES).float()
		cy: Tensor = ((cellIdx // GRID_RES) % GRID_RES).float()
		cz: Tensor = (cellIdx // (GRID_RES * GRID_RES)).float()
		cellCorner: Tensor = torch.stack([cx, cy, cz], dim=1)

		best: Tensor = torch.zeros(n, device=device)
		for _ in range(samplesPerCell):
			jitter: Tensor = torch.rand((n, 3), device=device, generator=gen)
			points: Tensor = ((cellCorner + jitter) / GRID_RES).clamp(max=0.999999)
			density: Tensor = densityMLP(hashEncode(points, tables), mlp)
			best = torch.maximum(best, density)

		maxDensity[start:end] = best

	opacity: Tensor = 1.0 - torch.exp(-maxDensity * step)
	grid: Tensor = (opacity > opacityThreshold).to(torch.uint8)

	packed: np.ndarray = np.packbits(grid.cpu().numpy(), bitorder="little")
	packed.tofile(OUTPUT_PATH)
	occupiedFraction: float = grid.float().mean().item()
	print(f"occupied: {int(grid.sum().item())} / {total} cells ({100.0 * occupiedFraction:.2f}%)")
	print(f"wrote {OUTPUT_PATH}")
	return grid


# Counts random points whose true opacity exceeds the threshold but whose cell is marked empty
@torch.no_grad()
def checkGrid(
	grid: Tensor,
	samplesPerRay: int = 16,
	opacityThreshold: float = 0.01,
	numPoints: int = 200_000,
) -> None:
	mlp: dict[str, Tensor] = loadDensityMLP()
	tables: Tensor = loadLookupTables()
	step: float = (FAR - NEAR) / samplesPerRay

	points: Tensor = torch.rand((numPoints, 3), device=device).clamp(max=0.999999)
	density: Tensor = densityMLP(hashEncode(points, tables), mlp)
	opacity: Tensor = 1.0 - torch.exp(-density * step)

	cell: Tensor = (points * GRID_RES).long().clamp(max=GRID_RES - 1)
	flat: Tensor = cell[:, 0] + GRID_RES * (cell[:, 1] + GRID_RES * cell[:, 2])
	missed: Tensor = (opacity > opacityThreshold) & (grid.to(device)[flat] == 0)

	missedOpacity: Tensor = opacity[missed]
	totalMass: float = opacity.sum().item()
	missedMass: float = missedOpacity.sum().item()
	print(f"missed opacity mass: {100.0 * missedMass / totalMass:.3f}% of total")
	if missedOpacity.numel() > 0:
		print(f"max missed opacity: {missedOpacity.max().item():.4f}, median: {missedOpacity.median().item():.4f}")

	significant: int = int((opacity > opacityThreshold).sum().item())
	print(f"points above threshold: {significant}, in empty cells: {int(missed.sum().item())}")



if __name__ == "__main__":
	#testingFile = np.load('testing_data_800x800.pkl', allow_pickle=True)
	#testingFile.astype(np.float32, copy=False).tofile('testing_data.bin')

	os.makedirs('neurex-weights', exist_ok=True)
	stateDict: OrderedDict[str, Tensor] = torch.load('./ngpneurex_weights.pt', map_location='cpu')
	for name, t in stateDict.items():
		t.detach().contiguous().numpy().astype('<f4').tofile(f'neurex-weights/{name}.bin')
		print(name, tuple(t.shape))
	
	SAMPLES_PER_RAY: int = 16
	grid: Tensor = createOccupancyGrid(SAMPLES_PER_RAY)
	checkGrid(grid, SAMPLES_PER_RAY)
