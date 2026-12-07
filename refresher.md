## The short version

Fire a ray from the camera through a pixel. Pick a bunch of points along it. For each point, look up learned features from the hash grid, run them through two small neural networks to get a density and a color, and then blend all the points along the ray into one final color. That color is the pixel.

## Step 1: pick sample points along the ray

For each ray, choose a number of evenly spread points on the ray between a near distance (2) and a far distance (6). The script uses 192 of them.

During training, each sample point is chosen randomly within each interval. For repeatable renders, always choose the middle of the interval. 

## Step 2: skip points outside the bounding box

The scene lives inside a cube of size 3x3x3 centered on the origin. Divide the point by 3, to make the cube -0.5 to 0.5 on every axis. If any coordinate is outside that range, those get density 0, color 0. For points inside, add 0.5 so the coordinates run 0 to 1, which is what the hash grid expects.

## Step 3: look up features from the hash grid

* For each sample point, look up its cell position in the grid
* Find the corners of the cell
* for each corner, look up its 2 learned numbers in the hash table
* interpolate between all 8 to get 2 learned numbers for our sample point
* repeat this for all grid resolutions 

After all 16 levels, the point has 16 x 2 = 32 numbers. This is the hash encoding of the point's position.

## Step 4: density network

The 32 numbers are passed into the density MLP. 32-in, ReLU, then 16 out.

The first of the 16 outputs is the log of the density. Take `exp` of it to get the actual density, which is always positive. 

## Step 5: color network

* Encode the ray direction with positional encoding at different frequencies, which produces 27 numbers.
* Combine the 16 density MLP outputs and the 27 direction numbers together, which gives 43 numbers
* Pass that vector into the color MLP. The result is an RGB triple between 0 and 1, represeting predicted color for that sample point

The camera origin is never an input to either MLP. It is only used to place the sample points in step 1. After that the model knows a 3D position and a viewing direction, and nothing about where the camera is.

## Step 6: combine the samples into one pixel

Now every sample on the ray has a color and a density. The sample points outside the box scene were at density 0 and color 0, while the ones inside the box got their predicted density and color from the MLP. The ray's color is built front to back.

* Opacity for each sample is calculated as `alpha = 1 - exp(-density * distance between samples)`.
* The transmittance for each sample is calculated by accumulating `(1 - alpha)` repeatedly. So the transmittance of the first point is 1, the second point is 1 * (1-alpha_2), then the third point is 1 * (1-alpha_2) * (1-alpha_3), etc. 
* The weight for each sample is calculated as `transmittence * alpha`
* The color for the ray is calculated by adding up all `weight * predictedColor`
* Then we need to fill in the background, because the background is white not black. So you add `(1 - sum(weight for each sample))` to add that white back in

## Same thing as a loop

```
color = (0, 0, 0)
T = 1
for each sample, near to far:
    point = origin + t * direction
    if point is outside the box: continue
    features = hash grid lookup, 16 levels x 2 numbers
    h = density_network(features)            (16 numbers)
    density = exp(h[0])
    rgb = color_network(h + encoded direction)
    alpha = 1 - exp(-density * delta)
    color += T * alpha * rgb
    T *= (1 - alpha)
    if T is tiny: stop early
pixel = color + T          (T is the unblocked fraction, which shows white)
```


things to do:

* make a better version that uses the tensor cores for mlp shit
* make an even better version that calculates sample points all at once via a big matrix (the way pytorch does it)
* figure out the neurex optimization shit and do that
* instant ngp 3 kernels? also 

>  In large scenes, we additionally cascade the occupancy grid and distribute samples exponentially rather than uniformly along the ray.


### tensor core slop

So normally, for evaulating density, each thread produces a 32-element feature vector, and multiplies that by the first layer of the density matrix (32 x 64). 

to tensorcoreify this, first, each thread writes its 32-vector into a scratch buffer or something, and creates a big 8x32 matrix. This is because we're using 8 threads per warp (something something tensor core tile size)

this 8x32 matrix and the 32x64 density matrix are then sent to the tensor core to be multiplied. This returns a 8x64 matrix, where each row `i` is thread `i`'s 64 element vector representing the output of its density layer 1 MLP. 

each row reads back its row, adds the bias and does the relu, then writes it back to another buffer, producing an 8x64 matrix. this is multiplied by the second layer, which is 64x16, and the output is an 8x16 matrix. each row reads that back. 


### kernel stuff

kernel 1 is launched such that 1 thread = 1 ray. the output of this kernel is the feature matrix. Each ray has n sample points, and for each sample point, there is a 32-element vector for its hash encoding. so the feature matrix looks like:

```
row 0  <- ray 0, sample 0's 32-elem vector
row 1  <- ray 0, sample 1's 32-elem vector
row 2  <- ray 0, sample 2's 32-elem vector
row 3  <- ray 1, sample 0's 32-elem vector
row 4  <- ray 1, sample 1's 32-elem vector
row 5  <- ray 2, sample 0's 32-elem vector
row 6  <- ray 2, sample 1's 32-elem vector
row 7  <- ray 2, sample 2's 32-elem vector
row 8  <- ray 2, sample 3's 32-elem vector
```

(note: remember that not all n sample points are actually done per ray. ray 0 has 3 sample point sin the box, so it gets 3 rows. ray 1 only has 2 in the box, so it only has rows).

kernel 2 is launched such that 1 thread = 1 row in that feature matrix. 







* lookup_tables.0 (524288, 2)
* lookup_tables.1 (524288, 2)
* lookup_tables.10 (524288, 2)
* lookup_tables.11 (524288, 2)
* lookup_tables.12 (524288, 2)
* lookup_tables.13 (524288, 2)
* lookup_tables.14 (524288, 2)
* lookup_tables.15 (524288, 2)
* lookup_tables.2 (524288, 2)
* lookup_tables.3 (524288, 2)
* lookup_tables.4 (524288, 2)
* lookup_tables.5 (524288, 2)
* lookup_tables.6 (524288, 2)
* lookup_tables.7 (524288, 2)
* lookup_tables.8 (524288, 2)
* lookup_tables.9 (524288, 2)
* density_MLP.0.weight (64, 32)  8x32 32x64 = 8x64
* density_MLP.0.bias (64,)
* density_MLP.2.weight (16, 64)   8x64 64x16 8x16
* density_MLP.2.bias (16,)
* color_MLP.0.weight (64, 43)   8x48  48x64 = 8x64
* color_MLP.0.bias (64,)
* color_MLP.2.weight (64, 64)
* color_MLP.2.bias (64,)
* color_MLP.4.weight (3, 64)    padded to 64x8
* color_MLP.4.bias (3,)         
* occpuancy is 128 by 128 by 128 bits, or 256kb