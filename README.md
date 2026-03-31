CS 576 – Assignment 2 (Spring 2026)
USC Net Id: 9385042692
Author: Gaurvi Vishnoi


--------------------------------------------------------------------------------
COMPILATION
--------------------------------------------------------------------------------

Requires: MinGW GCC (e.g. Strawberry Perl) with C++17 support.
No external libraries are needed.

  g++ -O2 -std=c++17 -o myProgram main.cpp -lgdi32 -luser32

This produces the executable: myProgram.exe (Windows)

--------------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------------

  myProgram InputImage M Q B

  InputImage  : Path to a raw planar RGB file (512x512, 3x262144 bytes).
                Format: all R bytes, then all G bytes, then all B bytes.

  M           : Mode
                  1 = Fixed 8x8 block DCT (standard JPEG-style pipeline)
                  2 = Adaptive NxN block DCT (quadtree content-based)

  Q           : Quantisation exponent. DCT coefficients are divided by 2^Q.
                  >= 0  : use this value directly
                  -1    : auto-compute Q to meet the target bits/pixel B

  B           : Target compressed bits per pixel.
                  -1.0  : not used (Q controls quality)
                  > 0.0 : auto-search for Q so that zip(output.DCT)/(W*H) <= B

  NOTE: Exactly one of Q or B must be -1. Both cannot be positive at once.

--------------------------------------------------------------------------------
THE 5 REQUIRED TEST CASES
--------------------------------------------------------------------------------

Replace "sample_images/test1_512x512.rgb" with any of test1 through test5.

  1. Fixed 8x8, no quantisation (output should look identical to input):

       ./myProgram "sample_images/test1_512x512.rgb" 1 0 -1

  2. Fixed 8x8, heavy quantisation (very lossy output):

       ./myProgram "sample_images/test1_512x512.rgb" 1 10 -1

  3. Adaptive NxN blocks, light quantisation:

       ./myProgram "sample_images/test1_512x512.rgb" 2 1 -1

  4. Fixed 8x8, auto-Q targeting 1.5 bits/pixel:

       ./myProgram "sample_images/test1_512x512.rgb" 1 -1 1.5

  5. Adaptive NxN, auto-Q targeting 1.5 bits/pixel
     (expected better visual quality than case 4 at the same bitrate):

       ./myProgram "sample_images/test1_512x512.rgb" 2 -1 1.5

--------------------------------------------------------------------------------
OUTPUT FILES
--------------------------------------------------------------------------------

For input "sample_images/test1_512x512.rgb" the program produces:

  sample_images/test1_512x512.DCT
      Binary file of quantised DCT coefficients for all 3 channels.
      Format: int32 mode, int32 numBlocks,
              per-block int16 x/y/N,
              then channel-major int16 coefficients row-by-row.
      This is the file used for compression metric evaluation:
          compressed_bpp = gzip(test1_512x512.DCT) / (512 * 512)

  sample_images/test1_512x512_reconstructed.ppm
      PPM image of the decoded result (dequantise + IDCT).

  sample_images/test1_512x512_reconstructed_boundaries.ppm
      Same image with block boundary overlay drawn on top.

--------------------------------------------------------------------------------
INTERACTIVE DISPLAY
--------------------------------------------------------------------------------

After encoding/decoding, a native Windows window opens showing the result.

  B or b    Toggle block boundary overlay on/off.
            Boundary colours indicate block size:
              Blue   = 32x32
              Green  = 16x16
              Yellow =  8x8
              Red    =  4x4

  Q, q      Quit the viewer.
  Esc       Quit the viewer.

--------------------------------------------------------------------------------
ALGORITHM: ADAPTIVE BLOCK DECISION (Mode 2)
--------------------------------------------------------------------------------

The image is divided using a luminance-variance quadtree:

  1. The image is first converted to a greyscale luminance plane
     (L = 0.299*R + 0.587*G + 0.114*B).

  2. Starting from 32x32 candidate tiles, each tile is recursively split
     into four equal quadrants if its per-pixel luminance variance exceeds
     a size-dependent threshold:
       - 32x32 blocks: threshold = 150  (low — split even mild texture)
       - 16x16 blocks: threshold = 300
       -  8x8 blocks:  threshold = 600  (high — only split strong edges)

  3. Recursion stops at 4x4 (MIN_BLOCK), which is kept regardless of variance.

  Result: large blocks (32x32, 16x16) cover smooth/flat regions where DCT
  energy compacts efficiently into few low-frequency coefficients. Small
  blocks (8x8, 4x4) cover edges and texture where large blocks would cause
  visible ringing artefacts. This yields better visual quality than fixed
  8x8 blocks at the same compressed bitrate.

--------------------------------------------------------------------------------
COMPRESSION METRIC
--------------------------------------------------------------------------------

The program estimates compressed bits/pixel internally using a pure C++
LZ77 sliding-window compressor (32KB window, identical parameters to the
DEFLATE stage inside gzip). This gives compression ratios close to actual
gzip and is used to drive the auto-Q binary search when B > 0.

To verify the final metric externally (as the assignment specifies):

  gzip -c sample_images/test1_512x512.DCT > tmp.gz
  # compressed_bpp = file_size(tmp.gz) * 8 / (512 * 512)

================================================================================

For Simplicity just run these 6 commands in order keeping the Sample sample_images folder in the
assignment:

1. g++ -O2 -std=c++17 -o myProgram main.cpp -lgdi32 -luser32
2. ./myProgram "sample_images/test1_512x512.rgb" 1 0 -1
3. ./myProgram "sample_images/test1_512x512.rgb" 1 10 -1
4. ./myProgram "sample_images/test1_512x512.rgb" 2 1 -1
5. ./myProgram "sample_images/test1_512x512.rgb" 1 -1 1.5
6. ./myProgram "sample_images/test1_512x512.rgb" 2 -1 1.5