// main.cpp
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/stat.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

using namespace std;
// Global constants
static const int IMG_W     = 512;
static const int IMG_H     = 512;
static const int MIN_BLOCK = 4;     
static const int MAX_BLOCK = 32;  

// DCT precomputed tables
static unordered_map<int, vector<vector<double>>> COS_TABLE;
static unordered_map<int, vector<double>>         NORM_TABLE;

static void precompute_dct_tables()
{
    // All block sizes we may ever use
    for (int N : {2, 4, 8, 16, 32, 64})
    {
        vector<vector<double>> c(N, vector<double>(N));
        vector<double>         a(N);
        for (int k = 0; k < N; ++k)
        {
            a[k] = (k == 0) ? sqrt(1.0 / N) : sqrt(2.0 / N);
            for (int n = 0; n < N; ++n)
                c[k][n] = cos(M_PI * (2.0 * n + 1.0) * k / (2.0 * N));
        }
        COS_TABLE[N]  = move(c);
        NORM_TABLE[N] = move(a);
    }
}
// Utility
static inline int clamp255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

// 1-D forward / inverse DCT
static vector<double> dct1d(const vector<double>& x)
{
    int N = (int)x.size();
    const auto& c = COS_TABLE[N];
    const auto& a = NORM_TABLE[N];
    vector<double> X(N, 0.0);
    for (int k = 0; k < N; ++k)
    {
        double s = 0.0;
        for (int n = 0; n < N; ++n) s += x[n] * c[k][n];
        X[k] = a[k] * s;
    }
    return X;
}

static vector<double> idct1d(const vector<double>& X)
{
    int N = (int)X.size();
    const auto& c = COS_TABLE[N];
    const auto& a = NORM_TABLE[N];
    vector<double> x(N, 0.0);
    for (int n = 0; n < N; ++n)
    {
        double s = 0.0;
        for (int k = 0; k < N; ++k) s += a[k] * X[k] * c[k][n];
        x[n] = s;
    }
    return x;
}

// 2-D separable DCT (rows then columns)
static vector<vector<double>> dct2d(const vector<vector<double>>& blk)
{
    int N = (int)blk.size();
    // transform rows
    vector<vector<double>> tmp(N, vector<double>(N));
    for (int i = 0; i < N; ++i) tmp[i] = dct1d(blk[i]);
    // transform columns
    vector<vector<double>> out(N, vector<double>(N, 0.0));
    for (int j = 0; j < N; ++j)
    {
        vector<double> col(N);
        for (int i = 0; i < N; ++i) col[i] = tmp[i][j];
        vector<double> dc = dct1d(col);
        for (int i = 0; i < N; ++i) out[i][j] = dc[i];
    }
    return out;
}

// 2-D separable inverse DCT (rows then columns)
static vector<vector<double>> idct2d(const vector<vector<double>>& coeff)
{
    int N = (int)coeff.size();
    vector<vector<double>> tmp(N, vector<double>(N));
    for (int i = 0; i < N; ++i) tmp[i] = idct1d(coeff[i]);
    vector<vector<double>> out(N, vector<double>(N, 0.0));
    for (int j = 0; j < N; ++j)
    {
        vector<double> col(N);
        for (int i = 0; i < N; ++i) col[i] = tmp[i][j];
        vector<double> ic = idct1d(col);
        for (int i = 0; i < N; ++i) out[i][j] = ic[i];
    }
    return out;
}

// Image I/O
// Read planar RGB: R plane (W*H bytes), G plane, B plane
static bool read_planar_rgb(const string& path, vector<uint8_t>& out)
{
    ifstream in(path, ios::binary);
    if (!in) { cerr << "Cannot open " << path << "\n"; return false; }
    in.seekg(0, ios::end);
    size_t sz  = (size_t)in.tellg();  in.seekg(0);
    size_t exp = (size_t)IMG_W * IMG_H * 3;
    if (sz < exp)
    {
        cerr << "File too small: expected " << exp << " bytes, got " << sz << "\n";
        return false;
    }
    out.resize(exp);
    in.read(reinterpret_cast<char*>(out.data()), (streamsize)exp);
    return true;
}

// Write PPM P6 (interleaved RGB)
static bool write_ppm(const string& path, int w, int h, const vector<uint8_t>& rgb)
{
    ofstream out(path, ios::binary);
    if (!out) { cerr << "Cannot write " << path << "\n"; return false; }
    out << "P6\n" << w << " " << h << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), (streamsize)w * h * 3);
    return !out.fail();
}

// Block decision: quadtree subdivision (Mode 2)
static double block_variance(const vector<double>& lum,
                             int w, int h,
                             int bx, int by, int sz)
{
    double sum = 0, sumsq = 0;
    int n = 0;
    for (int y = by; y < by + sz && y < h; ++y)
        for (int x = bx; x < bx + sz && x < w; ++x)
        {
            double v = lum[y * w + x];
            sum  += v;
            sumsq += v * v;
            ++n;
        }
    if (n == 0) return 0.0;
    double mean = sum / n;
    return sumsq / n - mean * mean;
}

static void subdivide_quadtree(const vector<double>& lum,
                               int w, int h,
                               int bx, int by, int sz,
                               vector<array<int,3>>& blocks)
{
    // Clamp sz to available image area
    int avail_w = min(sz, w - bx);
    int avail_h = min(sz, h - by);
    int usable  = min(avail_w, avail_h);
    if (usable <= 0) return;

    // At minimum size or below, just add the block
    if (usable <= MIN_BLOCK)
    {
        // Round down to largest power-of-2 that fits (must be >= 2)
        int s = 1;
        while ((s << 1) <= usable) s <<= 1;
        if (s < 2) s = 2;
        blocks.push_back({bx, by, s});
        return;
    }

    double var = block_variance(lum, w, h, bx, by, sz);

    // Variance thresholds — tuned empirically
    double threshold;
    if      (sz >= 32) threshold = 150.0;
    else if (sz >= 16) threshold = 300.0;
    else               threshold = 600.0;

    if (var <= threshold)
    {
        // Smooth region — keep the whole block
        blocks.push_back({bx, by, sz});
    }
    else
    {
        // Split into four quadrants
        int hsz = sz / 2;
        subdivide_quadtree(lum, w, h, bx,       by,       hsz, blocks);
        subdivide_quadtree(lum, w, h, bx + hsz, by,       hsz, blocks);
        subdivide_quadtree(lum, w, h, bx,       by + hsz, hsz, blocks);
        subdivide_quadtree(lum, w, h, bx + hsz, by + hsz, hsz, blocks);
    }
}

// Build adaptive block map for Mode 2
static vector<array<int,3>> compute_adaptive_blocks(const vector<uint8_t>& planar,
                                                     int w, int h)
{
    // Build luminance plane
    vector<double> lum(w * h);
    const uint8_t* R = planar.data();
    const uint8_t* G = planar.data() + w * h;
    const uint8_t* B = planar.data() + 2 * w * h;
    for (int i = 0; i < w * h; ++i)
        lum[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];

    // Quadtree subdivision
    vector<array<int,3>> raw_blocks;
    for (int by = 0; by < h; by += MAX_BLOCK)
        for (int bx = 0; bx < w; bx += MAX_BLOCK)
        {
            int avail = min(MAX_BLOCK, min(w - bx, h - by));
            int maxSz = 1;
            while ((maxSz << 1) <= avail) maxSz <<= 1;
            if (maxSz < 2) maxSz = 2;
            subdivide_quadtree(lum, w, h, bx, by, maxSz, raw_blocks);
        }

    // Remove overlaps and ensure full coverage using a coverage map
    vector<vector<bool>> covered(h, vector<bool>(w, false));
    vector<array<int,3>> final_blocks;
    final_blocks.reserve(raw_blocks.size());

    for (auto& b : raw_blocks)
    {
        int bx = b[0], by = b[1], sz = b[2];
        if (bx < 0 || by < 0 || bx >= w || by >= h) continue;

        int ex = min(bx + sz, w);
        int ey = min(by + sz, h);
        // Check for any already-covered pixel
        bool overlap = false;
        for (int y = by; y < ey && !overlap; ++y)
            for (int x = bx; x < ex; ++x)
                if (covered[y][x]) { overlap = true; break; }
        if (overlap) continue;

        // Mark covered
        for (int y = by; y < ey; ++y)
            for (int x = bx; x < ex; ++x)
                covered[y][x] = true;

        final_blocks.push_back({bx, by, sz});
    }

    // Fill any leftover pixels with MIN_BLOCK x MIN_BLOCK blocks
    // (or smaller at image edges) — scan in MIN_BLOCK strides
    for (int by = 0; by < h; by += MIN_BLOCK)
        for (int bx = 0; bx < w; bx += MIN_BLOCK)
        {
            if (covered[by][bx]) continue;
            int sz = min(MIN_BLOCK, min(w - bx, h - by));
            if (sz < 2) sz = 2;
            for (int y = by; y < min(by + sz, h); ++y)
                for (int x = bx; x < min(bx + sz, w); ++x)
                    covered[y][x] = true;
            final_blocks.push_back({bx, by, sz});
        }

    return final_blocks;
}

// Build fixed 8x8 block map for Mode 1
static vector<array<int,3>> compute_fixed_blocks(int w, int h)
{
    vector<array<int,3>> blocks;
    for (int by = 0; by < h; by += 8)
        for (int bx = 0; bx < w; bx += 8)
        {
            int sz = min(8, min(w - bx, h - by));
            if (sz < 2) sz = 2;
            blocks.push_back({bx, by, sz});
        }
    return blocks;
}

// Forward DCT over all blocks / channels
//   rawDCT[channel][block_index] = flat array of sz*sz doubles
static void compute_all_dct(const vector<uint8_t>& planar,
                             int w, int h,
                             const vector<array<int,3>>& blocks,
                             vector<vector<vector<double>>>& rawDCT)
{
    size_t nb = blocks.size();
    rawDCT.assign(3, vector<vector<double>>(nb));

    const uint8_t* planes[3] = {
        planar.data(),
        planar.data() + w * h,
        planar.data() + 2 * w * h
    };

    for (size_t bi = 0; bi < nb; ++bi)
    {
        int bx = blocks[bi][0], by = blocks[bi][1], sz = blocks[bi][2];
        for (int c = 0; c < 3; ++c)
        {
            vector<vector<double>> blk(sz, vector<double>(sz, 0.0));
            for (int j = 0; j < sz; ++j)
                for (int i = 0; i < sz; ++i)
                {
                    int px = bx + i, py = by + j;
                    double v = (px < w && py < h) ? (double)planes[c][py * w + px] : 0.0;
                    blk[j][i] = v - 128.0;   // level-shift
                }
            auto coeff = dct2d(blk);
            rawDCT[c][bi].resize(sz * sz);
            for (int j = 0; j < sz; ++j)
                for (int i = 0; i < sz; ++i)
                    rawDCT[c][bi][j * sz + i] = coeff[j][i];
        }
    }
}

// Quantize rawDCT by 2^Q  →  qDCT  (int16_t)
static void quantize(int Q,
                     const vector<vector<vector<double>>>& rawDCT,
                     vector<vector<vector<int16_t>>>& qDCT)
{
    double div = pow(2.0, Q);
    size_t nb = rawDCT[0].size();
    qDCT.assign(3, vector<vector<int16_t>>(nb));
    for (int c = 0; c < 3; ++c)
        for (size_t bi = 0; bi < nb; ++bi)
        {
            size_t len = rawDCT[c][bi].size();
            qDCT[c][bi].resize(len);
            for (size_t i = 0; i < len; ++i)
            {
                long long v = llround(rawDCT[c][bi][i] / div);
                if (v < INT16_MIN) v = INT16_MIN;
                if (v > INT16_MAX) v = INT16_MAX;
                qDCT[c][bi][i] = (int16_t)v;
            }
        }
}

// Write .DCT file
//   Header: int32 mode,  int32 numBlocks
//   Block table: per block  int16 x, int16 y, int16 N
//   Coefficients: channel-major, then block order, row-major int16
static bool write_dct_file(const string& path,
                           int mode,
                           const vector<array<int,3>>& blocks,
                           const vector<vector<vector<int16_t>>>& qDCT)
{
    ofstream out(path, ios::binary);
    if (!out) { cerr << "Cannot write " << path << "\n"; return false; }

    auto write32 = [&](int32_t v)  { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto write16 = [&](int16_t v)  { out.write(reinterpret_cast<const char*>(&v), 2); };

    write32((int32_t)mode);
    write32((int32_t)blocks.size());
    for (const auto& b : blocks)
    {
        write16((int16_t)b[0]);
        write16((int16_t)b[1]);
        write16((int16_t)b[2]);
    }
    for (int c = 0; c < 3; ++c)
        for (size_t bi = 0; bi < blocks.size(); ++bi)
            for (int16_t v : qDCT[c][bi])
                write16(v);

    return !out.fail();
}


// Simple but effective LZ77 compressor:
// Scans for the longest match in a sliding window (32KB),
// outputs (literal) or (offset, length) tokens, counts output bits.
static size_t lz77_compressed_size(const vector<uint8_t>& src)
{
    const size_t N      = src.size();
    if (N == 0) return 0;

    // Parameters matching DEFLATE's LZ77 stage
    const int WIN       = 32768;  
    const int MAX_LEN   = 258;    
    const int MIN_LEN   = 3;     

    // Hash table: maps 3-byte hash -> most recent position
    const int HTAB      = 65536;
    vector<int> htab(HTAB, -1);
    vector<int> prev(N, -1);      

    auto hash3 = [&](size_t i) -> int {
        if (i + 2 >= N) return 0;
        return (int)(((uint32_t)src[i] * 31337u +
                      (uint32_t)src[i+1] * 317u +
                      (uint32_t)src[i+2]) & (HTAB - 1));
    };

    // Bit-cost model (approximate DEFLATE Huffman costs):
    //   literal byte  ~ 9 bits  (fixed Huffman average)
    //   match(len,dist) ~ 15 bits (length code + dist code)
    size_t bits = 0;
    size_t i = 0;
    while (i < N)
    {
        int h = hash3(i);
        int best_len = 0, best_off = 0;

        // Search previous occurrences via hash chain (limit depth)
        int depth = 64;
        int j = htab[h];
        while (j >= 0 && (int)i - j <= WIN && depth-- > 0)
        {
            // Compare from j and i
            int len = 0;
            while (len < MAX_LEN && i + len < N && src[j + len] == src[i + len])
                ++len;
            if (len > best_len) { best_len = len; best_off = (int)i - j; }
            j = prev[j];
        }

        if (best_len >= MIN_LEN)
        {
            // Match token: ~15 bits
            bits += 15;
            // Update hash for skipped positions
            for (int k = 0; k < best_len; ++k)
            {
                int hk = hash3(i + k);
                prev[i + k] = htab[hk];
                htab[hk]    = (int)(i + k);
            }
            i += best_len;
        }
        else
        {
            // Literal token: ~9 bits
            bits += 9;
            prev[i] = htab[h];
            htab[h] = (int)i;
            ++i;
        }
    }

    // Add gzip header/trailer overhead (~18 bytes = 144 bits)
    bits += 144;
    return (bits + 7) / 8;
}

static double compute_compressed_bpp(const string& dctPath, int w, int h)
{
    ifstream fin(dctPath, ios::binary);
    if (!fin) return 1e30;
    fin.seekg(0, ios::end);
    size_t fsz = (size_t)fin.tellg();
    fin.seekg(0);
    vector<uint8_t> raw(fsz);
    fin.read(reinterpret_cast<char*>(raw.data()), (streamsize)fsz);
    fin.close();
    size_t compSz = lz77_compressed_size(raw);
    return (double)compSz * 8.0 / (double)(w * h);
}

// Auto-search for the smallest Q where compressed bpp <= target
// Uses binary search over Q in [0..30].
// Larger Q  =>  more quantisation  =>  smaller file  =>  lower bpp.
static int find_q_for_bpp(double targetBpp,
                          const vector<vector<vector<double>>>& rawDCT,
                          const vector<array<int,3>>& blocks,
                          int mode,
                          const string& dctPath,
                          int w, int h)
{
    int lo = 0, hi = 30, best = 30;
    vector<vector<vector<int16_t>>> qDCT;

    while (lo <= hi)
    {
        int mid = (lo + hi) / 2;
        quantize(mid, rawDCT, qDCT);
        write_dct_file(dctPath, mode, blocks, qDCT);
        double bpp = compute_compressed_bpp(dctPath, w, h);
        cerr << "  Q=" << setw(2) << mid
             << "  compressed_bpp=" << fixed << setprecision(4) << bpp << "\n";

        if (bpp <= targetBpp + 1e-6)
        {
            best = mid;
            hi   = mid - 1;   
        }
        else
        {
            lo = mid + 1;    
        }
    }

    if (best == 30)
        cerr << "  Warning: could not fully meet target bpp. Using Q=30.\n";
    return best;
}


// Decode: dequantize + IDCT  →  interleaved RGB image
static vector<uint8_t> decode_image(int Q,
                                    const vector<vector<vector<int16_t>>>& qDCT,
                                    const vector<array<int,3>>& blocks,
                                    int w, int h)
{
    double mul = pow(2.0, Q);
    vector<double> rec[3];
    for (int c = 0; c < 3; ++c) rec[c].assign(w * h, 0.0);

    for (size_t bi = 0; bi < blocks.size(); ++bi)
    {
        int bx = blocks[bi][0], by = blocks[bi][1], sz = blocks[bi][2];
        for (int c = 0; c < 3; ++c)
        {
            vector<vector<double>> coeff(sz, vector<double>(sz, 0.0));
            const auto& q = qDCT[c][bi];
            for (int j = 0; j < sz; ++j)
                for (int i = 0; i < sz; ++i)
                    coeff[j][i] = (double)q[j * sz + i] * mul;

            auto blk = idct2d(coeff);
            for (int j = 0; j < sz; ++j)
                for (int i = 0; i < sz; ++i)
                {
                    int px = bx + i, py = by + j;
                    if (px < w && py < h)
                        rec[c][py * w + px] = blk[j][i] + 128.0;  
                }
        }
    }

    // Pack to interleaved uint8 RGB
    vector<uint8_t> out(w * h * 3);
    for (int i = 0; i < w * h; ++i)
    {
        out[3 * i + 0] = (uint8_t)clamp255((int)lround(rec[0][i]));
        out[3 * i + 1] = (uint8_t)clamp255((int)lround(rec[1][i]));
        out[3 * i + 2] = (uint8_t)clamp255((int)lround(rec[2][i]));
    }
    return out;
}


// Render block boundaries onto an RGB buffer (red lines)
// Colour by block size: 32=blue, 16=green, 8=yellow, <=4=red
static void draw_boundaries(vector<uint8_t>& rgb,
                             const vector<array<int,3>>& blocks,
                             int w, int h)
{
    auto set_pixel = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b)
    {
        if (x < 0 || x >= w || y < 0 || y >= h) return;
        int idx = (y * w + x) * 3;
        rgb[idx + 0] = r;
        rgb[idx + 1] = g;
        rgb[idx + 2] = b;
    };

    for (const auto& bl : blocks)
    {
        int bx = bl[0], by = bl[1], sz = bl[2];
        uint8_t cr = 255, cg = 40, cb = 40;   // default red (<= 4)
        if      (sz >= 32) { cr =   0; cg = 120; cb = 255; }  // blue
        else if (sz >= 16) { cr =   0; cg = 220; cb =  60; }  // green
        else if (sz >=  8) { cr = 255; cg = 220; cb =   0; }  // yellow

        int ex = bx + sz - 1, ey = by + sz - 1;
        for (int x = bx; x <= ex; ++x)
        {
            set_pixel(x, by, cr, cg, cb);   // top edge
            set_pixel(x, ey, cr, cg, cb);   // bottom edge
        }
        for (int y = by; y <= ey; ++y)
        {
            set_pixel(bx, y, cr, cg, cb);   // left edge
            set_pixel(ex, y, cr, cg, cb);   // right edge
        }
    }
}

#ifdef _WIN32

struct Win32ViewerState
{
    HBITMAP hbmNormal;     // reconstructed image
    HBITMAP hbmBounds;     // reconstructed + boundaries overlay
    bool    showBounds;
    int     w, h;
};

static LRESULT CALLBACK Win32WndProc(HWND hwnd, UINT msg,
                                     WPARAM wParam, LPARAM lParam)
{
    Win32ViewerState* st =
        reinterpret_cast<Win32ViewerState*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

    switch (msg)
    {
    case WM_KEYDOWN:
        if (!st) break;
        if (wParam == 'B')
        {
            st->showBounds = !st->showBounds;
            InvalidateRect(hwnd, NULL, TRUE);
        }
        else if (wParam == VK_ESCAPE || wParam == 'Q')
        {
            PostQuitMessage(0);
        }
        return 0;

    case WM_PAINT:
    {
        PAINTSTRUCT ps;
        HDC dc  = BeginPaint(hwnd, &ps);
        HDC mem = CreateCompatibleDC(dc);
        HBITMAP cur = (st && st->showBounds) ? st->hbmBounds : st->hbmNormal;
        HBITMAP old = (HBITMAP)SelectObject(mem, cur);
        RECT rc; GetClientRect(hwnd, &rc);
        SetStretchBltMode(dc, HALFTONE);
        StretchBlt(dc, 0, 0, rc.right, rc.bottom,
                   mem, 0, 0, st->w, st->h, SRCCOPY);
        SelectObject(mem, old);
        DeleteDC(mem);
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProc(hwnd, msg, wParam, lParam);
}

// Build HBITMAP from interleaved RGB (top-down)
static HBITMAP make_hbitmap(const uint8_t* rgb, int w, int h)
{
    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth       = w;
    bmi.bmiHeader.biHeight      = -h;   
    bmi.bmiHeader.biPlanes      = 1;
    bmi.bmiHeader.biBitCount    = 24;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* bits = nullptr;
    HDC hdc = GetDC(NULL);
    HBITMAP hbm = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    ReleaseDC(NULL, hdc);
    if (!hbm) return NULL;

    // GDI expects BGR order
    uint8_t* dst = reinterpret_cast<uint8_t*>(bits);
    for (int i = 0; i < w * h; ++i)
    {
        dst[3 * i + 0] = rgb[3 * i + 2];
        dst[3 * i + 1] = rgb[3 * i + 1];
        dst[3 * i + 2] = rgb[3 * i + 0];
    }
    return hbm;
}

static void show_window_win32(const vector<uint8_t>& imgNormal,
                              const vector<uint8_t>& imgBounds,
                              int w, int h,
                              const string& title)
{
    HINSTANCE hInst = GetModuleHandle(NULL);
    const char* cls = "CS576_DCT_Viewer";

    WNDCLASSA wc = {};
    wc.lpfnWndProc   = Win32WndProc;
    wc.hInstance     = hInst;
    wc.lpszClassName = cls;
    wc.hCursor       = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    RegisterClassA(&wc);

    HWND hwnd = CreateWindowA(cls, title.c_str(),
                              WS_OVERLAPPEDWINDOW,
                              CW_USEDEFAULT, CW_USEDEFAULT,
                              w + 16, h + 39,
                              NULL, NULL, hInst, NULL);
    if (!hwnd) return;

    Win32ViewerState st;
    st.hbmNormal  = make_hbitmap(imgNormal.data(),  w, h);
    st.hbmBounds  = make_hbitmap(imgBounds.data(),  w, h);
    st.showBounds = false;
    st.w = w;  st.h = h;
    SetWindowLongPtr(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&st));

    ShowWindow(hwnd, SW_SHOWNORMAL);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessage(&msg, NULL, 0, 0) > 0)
    {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }

    DeleteObject(st.hbmNormal);
    DeleteObject(st.hbmBounds);
    DestroyWindow(hwnd);
    UnregisterClassA(cls, hInst);
}

#else

#include <unistd.h>

// Attempt to open a PPM with a common image viewer
static void open_ppm_viewer(const string& normalPPM,
                             const string& boundsPPM)
{
    // Try several viewers; the first found will be used.
    const char* viewers[] = {
        "eog", "feh", "display", "gpicview",
        "xdg-open", "open",   // macOS 'open'
        nullptr
    };

    // Write a tiny shell script that toggles between the two files
    // using a terminal key-press is impractical without ncurses.
    // Instead we: open normal image, then ask user to press Enter
    // to toggle to boundaries, then Enter again to quit.

    cerr << "\n=== Image viewer ===\n"
            "  Normal image   : " << normalPPM << "\n"
            "  Boundary image : " << boundsPPM << "\n"
            "Press ENTER to show boundary overlay, ENTER again to quit.\n\n";

    // Open normal image
    for (int vi = 0; viewers[vi]; ++vi)
    {
        string cmd = string(viewers[vi]) + " \"" + normalPPM + "\" &>/dev/null &";
        if (system(cmd.c_str()) == 0) break;
    }

    // Wait for first Enter → show boundaries
    string line;
    getline(cin, line);

    for (int vi = 0; viewers[vi]; ++vi)
    {
        string cmd = string(viewers[vi]) + " \"" + boundsPPM + "\" &>/dev/null &";
        if (system(cmd.c_str()) == 0) break;
    }

    cerr << "Showing boundary overlay.  Press ENTER to quit.\n";
    getline(cin, line);
}
#endif  // _WIN32

// Main pipeline
static int run(const string& infile, int mode, int qParam, double bParam)
{
    // ------ Input ------
    vector<uint8_t> planar;
    if (!read_planar_rgb(infile, planar)) return 1;
    int w = IMG_W, h = IMG_H;

    // ------ Block layout ------
    cerr << "Computing block layout (mode=" << mode << ") ...\n";
    vector<array<int,3>> blocks;
    if (mode == 1)
        blocks = compute_fixed_blocks(w, h);
    else
        blocks = compute_adaptive_blocks(planar, w, h);

    // Print block size distribution
    map<int,int> dist;
    for (const auto& b : blocks) dist[b[2]]++;
    cerr << "  Block size distribution: ";
    for (const auto& kv : dist)
        cerr << kv.first << "x" << kv.first << "=" << kv.second << "  ";
    cerr << "(total=" << blocks.size() << ")\n";

    // ------ Forward DCT ------
    cerr << "Forward DCT on all blocks ...\n";
    vector<vector<vector<double>>> rawDCT;
    compute_all_dct(planar, w, h, blocks, rawDCT);

    // ------ Determine Q ------
    // Derive basename for output files
    string basename = infile;
    size_t dot = basename.find_last_of('.');
    if (dot != string::npos) basename = basename.substr(0, dot);
    // Strip directory prefix for output name (optional — keeps files local)
    string dctPath = basename + ".DCT";

    int finalQ;
    vector<vector<vector<int16_t>>> qDCT;

    if (qParam >= 0)
    {
        finalQ = qParam;
        quantize(finalQ, rawDCT, qDCT);
        write_dct_file(dctPath, mode, blocks, qDCT);
    }
    else  // Q == -1  →  auto-search for B
    {
        cerr << "Searching for Q to meet target bpp <= " << bParam << " ...\n";
        finalQ = find_q_for_bpp(bParam, rawDCT, blocks, mode, dctPath, w, h);
        cerr << "  Selected Q = " << finalQ << "\n";
        // Re-quantize and save with the chosen Q
        quantize(finalQ, rawDCT, qDCT);
        write_dct_file(dctPath, mode, blocks, qDCT);
    }

    // ------ Report compression metric ------
    double finalBpp = compute_compressed_bpp(dctPath, w, h);
    struct stat st;
    long rawBytes = 0;
    if (stat(dctPath.c_str(), &st) == 0) rawBytes = (long)st.st_size;
    cerr << fixed << setprecision(4)
         << "DCT file: " << rawBytes << " bytes | "
         << "Compressed bpp: " << finalBpp << "\n";

    // ------ Decode ------
    cerr << "Inverse quantisation + IDCT ...\n";
    vector<uint8_t> imgNormal = decode_image(finalQ, qDCT, blocks, w, h);

    // ------ Make boundary-overlay image ------
    vector<uint8_t> imgBounds = imgNormal;  
    draw_boundaries(imgBounds, blocks, w, h);

    // ------ Save PPM outputs ------
    string ppmNormal = basename + "_reconstructed.ppm";
    string ppmBounds = basename + "_reconstructed_boundaries.ppm";
    write_ppm(ppmNormal, w, h, imgNormal);
    write_ppm(ppmBounds, w, h, imgBounds);
    cerr << "Wrote " << ppmNormal << "\n";
    cerr << "Wrote " << ppmBounds << "\n";

    // ------ Display ------
    string title = "DCT Codec | Mode=" + to_string(mode)
                 + "  Q=" + to_string(finalQ)
                 + "  BPP=" + to_string(finalBpp).substr(0, 6)
                 + "  Blocks=" + to_string(blocks.size())
                 + "  [B=toggle boundaries  Q/Esc=quit]";

    cerr << "\nDisplaying result. Press 'B' to toggle block boundaries.\n";

#ifdef _WIN32
    show_window_win32(imgNormal, imgBounds, w, h, title);
#else
    open_ppm_viewer(ppmNormal, ppmBounds);
#endif

    return 0;
}

// Entry point
int main(int argc, char* argv[])
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    if (argc != 5)
    {
        cerr << "Usage: " << argv[0] << " InputImage M Q B\n"
             << "  M : 1 = fixed 8x8 DCT,  2 = adaptive NxN quadtree\n"
             << "  Q : quantise by 2^Q  (>= 0),  or -1 (auto to meet B)\n"
             << "  B : target compressed bits/pixel (> 0),  or -1.0 (use Q)\n"
             << "  NOTE: exactly one of Q or B must be -1\n";
        return 1;
    }

    string infile  = argv[1];
    int    mode    = atoi(argv[2]);
    int    qParam  = atoi(argv[3]);
    double bParam  = atof(argv[4]);

    // Validate
    if (mode != 1 && mode != 2)
    { cerr << "Error: M must be 1 or 2\n"; return 1; }
    if (qParam < -1)
    { cerr << "Error: Q must be -1 or >= 0\n"; return 1; }
    if (bParam != -1.0 && bParam <= 0.0)
    { cerr << "Error: B must be -1.0 or > 0\n"; return 1; }
    if (qParam != -1 && bParam != -1.0)
    { cerr << "Error: exactly one of Q or B must be -1\n"; return 1; }
    if (qParam == -1 && bParam == -1.0)
    { cerr << "Error: Q and B cannot both be -1\n"; return 1; }

    precompute_dct_tables();

    cerr << "Reading " << infile
         << "  (expected planar RGB " << IMG_W << "x" << IMG_H << ")\n";

    return run(infile, mode, qParam, bParam);
}
