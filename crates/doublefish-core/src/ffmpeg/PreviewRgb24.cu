// Coordinates use the preview sampler's half-pixel convention.
struct Position { float x, y, opacity; };
struct Bands { float red, green, blue; };
struct DisplayResponse { const float* decode; const unsigned char* tone; const float* gamut; int last; };

__device__ int range(int value, int minimum, int maximum)
{
    return value < minimum ? minimum : value > maximum ? maximum : value;
}

__device__ int decodeLimited(int sample, int span)
{
    return range(((sample - 64) * 1023 + span / 2) / span, 0, 1023);
}

__device__ int rgbCode(float value, int scale)
{
    return range(__float2int_rn(value * scale), 0, scale * 1024 - 1);
}

__device__ float displayCode(float value, DisplayResponse response)
{
    return (float)response.tone[range(__float2int_rn(value), 0, response.last)];
}

__device__ int readChroma420(const unsigned char* source, int pitch, int height, int y, int x)
{
    int center = y >> 1;
    int direction = (y & 1) != 0 ? 1 : -1;
    int maxRow = (height >> 1) - 1;
    int toward = range(center + direction, 0, maxRow);
    int far = range(center + 2 * direction, 0, maxRow);
    int away = range(center - direction, 0, maxRow);
    const unsigned char* chroma = source + height * pitch;
    int a = ((const unsigned short*)(chroma + center * pitch))[x] >> 6;
    int b = ((const unsigned short*)(chroma + toward * pitch))[x] >> 6;
    int c = ((const unsigned short*)(chroma + far * pitch))[x] >> 6;
    int d = ((const unsigned short*)(chroma + away * pitch))[x] >> 6;
    return range((111 * a + 29 * b - 3 * c - 9 * d + 64) >> 7, 0, 1023);
}

template<bool assisted, bool chroma420, bool packedRgb>
__device__ Bands rgb(const unsigned char* source, int pitch, int height, int x, int y,
                     int full, float redCr, float greenCb, float greenCr, float blueCb, DisplayResponse response)
{
    if (packedRgb)
    {
        const unsigned short* pixel = (const unsigned short*)(source + y * pitch) + 3 * x;
        return {(float)(pixel[0] >> 8), (float)(pixel[1] >> 8), (float)(pixel[2] >> 8)};
    }
    const unsigned short* luma = (const unsigned short*)(source + y * pitch);
    const unsigned short* chroma = (const unsigned short*)(source + (height + (chroma420 ? y >> 1 : y)) * pitch);
    int sampleY = luma[x] >> 6;
    int sampleCb = chroma420 ? readChroma420(source, pitch, height, y, x & ~1) : chroma[x & ~1] >> 6;
    int sampleCr = chroma420 ? readChroma420(source, pitch, height, y, x | 1) : chroma[x | 1] >> 6;
    float l = full ? sampleY : decodeLimited(sampleY, 876);
    float cb = (full ? sampleCb : decodeLimited(sampleCb, 896)) - 512;
    float cr = (full ? sampleCr : decodeLimited(sampleCr, 896)) - 512;
    float r = l + cr * redCr;
    float g = l - cb * greenCb - cr * greenCr;
    float b = l + cb * blueCb;
    if (!assisted)
        return {(float)(rgbCode(r, 1) >> 2), (float)(rgbCode(g, 1) >> 2), (float)(rgbCode(b, 1) >> 2)};

    const float* gamut = response.gamut;
    int scale = (int)gamut[9];
    float red = response.decode[rgbCode(r, scale)];
    float green = response.decode[rgbCode(g, scale)];
    float blue = response.decode[rgbCode(b, scale)];
    return {
        displayCode(gamut[0] * red + gamut[1] * green + gamut[2] * blue, response),
        displayCode(gamut[3] * red + gamut[4] * green + gamut[5] * blue, response),
        displayCode(gamut[6] * red + gamut[7] * green + gamut[8] * blue, response)
    };
}

__device__ void weights(float fraction, float* filter)
{
    float first = 1.0f + fraction;
    float middle = 1.0f - fraction;
    float last = 2.0f - fraction;
    filter[0] = ((5.0f - first) * first - 8.0f) * first + 4.0f;
    filter[1] = (fraction - 2.0f) * fraction * fraction + 1.0f;
    filter[2] = (middle - 2.0f) * middle * middle + 1.0f;
    filter[3] = ((5.0f - last) * last - 8.0f) * last + 4.0f;
}

__device__ unsigned char quantize(float channel, float total, float opacity)
{
    return (unsigned char)__float2int_rz(fminf(fmaxf(__fdiv_rn(channel,total), 0.0f), 255.0f) * opacity);
}

template<bool assisted, bool chroma420, bool packedRgb = false, bool separable = false>
__device__ void projectPixel(const unsigned char* src, const Position* map, unsigned char* output,
                             int pitch, int width, int height, int count, int full, int bt2020, DisplayResponse response,
                             const float* columns = nullptr, const float* rows = nullptr)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    Position at;
    if (separable)
    {
        constexpr unsigned int canvasWidth = 8192;
        unsigned int position = (unsigned int)index;
        float x = columns[position % canvasWidth];
        at = {x, rows[position / canvasWidth], isnan(x) ? 0.0f : 1.0f};
    }
    else
    {
        at = map[index];
    }
    unsigned char* pixel = output + index * 3;
    if (!(at.opacity > 0.0f))
    {
        pixel[0] = pixel[1] = pixel[2] = 0;
        return;
    }

    float x = at.x - 0.5f;
    float y = at.y - 0.5f;
    int firstX = __float2int_rd(x - 1.0f);
    int firstY = __float2int_rd(y - 1.0f);
    float horizontal[4], vertical[4];
    weights(x - floorf(x), horizontal);
    weights(y - floorf(y), vertical);
    float total = 0.0f;
    Bands result = {0.0f, 0.0f, 0.0f};
    float redCr = bt2020 ? 1.474609f : 1.5748f;
    float greenCb = bt2020 ? 0.164551f : 0.1873f;
    float greenCr = bt2020 ? 0.571289f : 0.4681f;
    float blueCb = bt2020 ? 1.881348f : 1.8556f;
    for (int dy = 0; dy < 4; dy++)
    {
        int row = range(firstY + dy, 0, height - 1);
        int column = range(firstX, 0, width - 1);
        for (int dx = 0; dx < 4; dx++)
        {
            float weight = vertical[dy] * horizontal[dx];
            Bands sample = rgb<assisted, chroma420, packedRgb>(src, pitch, height, column, row, full, redCr, greenCb, greenCr, blueCb, response);
            result.red += sample.red * weight;
            result.green += sample.green * weight;
            result.blue += sample.blue * weight;
            total += weight;
            if ((unsigned int)(firstX + dx + 1) < (unsigned int)width) column++;
        }
    }
    pixel[0] = quantize(result.red, total, at.opacity);
    pixel[1] = quantize(result.green, total, at.opacity);
    pixel[2] = quantize(result.blue, total, at.opacity);
}

extern "C" __global__ void project422(const unsigned char* src, const Position* map, unsigned char* output,
                                      int pitch, int width, int height, int count, int full, int bt2020)
{
    projectPixel<false, false>(src, map, output, pitch, width, height, count, full, bt2020, {});
}

extern "C" __global__ void project420(const unsigned char* src, const Position* map, unsigned char* output,
                                      int pitch, int width, int height, int count, int full, int bt2020)
{
    projectPixel<false, true>(src, map, output, pitch, width, height, count, full, bt2020, {});
}

extern "C" __global__ void projectAssisted422(const unsigned char* src, const Position* map, unsigned char* output,
                                              int pitch, int width, int height, int count, int full, int bt2020,
                                              const float* decode, const unsigned char* tone, const float* gamut, int last)
{
    projectPixel<true, false>(src, map, output, pitch, width, height, count, full, bt2020, {decode, tone, gamut, last});
}

extern "C" __global__ void projectPackedRgb48(const unsigned char* src, const Position* map, unsigned char* output,
                                             int width, int height, int count)
{
    projectPixel<false, false, true>(src, map, output, width * 6, width, height, count, 1, 0, {});
}

extern "C" __global__ void projectPackedRgb48Separable(const unsigned char* src, const float* columns, unsigned char* output,
                                                      int width, int height, int count, const float* rows)
{
    projectPixel<false, false, true, true>(src, nullptr, output, width * 6, width, height, count, 1, 0, {}, columns, rows);
}

// This entry point is used only for the qualified 8192 x 4320 RAW source and the fixed sensor view sizes.
__device__ unsigned char roundSensorChannel(unsigned int sum, unsigned int count)
{
    unsigned int code16 = (sum + count / 2) / count;
    unsigned int code8 = (code16 + 128) / 256;
    return (unsigned char)(code8 > 255 ? 255 : code8);
}

extern "C" __global__ void reduceRawSensorRgb48(const unsigned short* src, unsigned char* output, int width, int height)
{
    const int sourceWidth = 8192;
    const int sourceHeight = 4320;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;
    int x = index % width;
    int y = index / width;
    int xStart = x * sourceWidth / width;
    int xEnd = (x + 1) * sourceWidth / width;
    int yStart = y * sourceHeight / height;
    int yEnd = (y + 1) * sourceHeight / height;
    unsigned int red = 0, green = 0, blue = 0;
    for (int row = yStart; row < yEnd; row++)
    {
        const unsigned short* samples = src + 3 * (row * sourceWidth + xStart);
        for (int column = xStart; column < xEnd; column++, samples += 3)
        {
            red += samples[0];
            green += samples[1];
            blue += samples[2];
        }
    }

    unsigned int count = (xEnd - xStart) * (yEnd - yStart);
    output[index * 3] = roundSensorChannel(red, count);
    output[index * 3 + 1] = roundSensorChannel(green, count);
    output[index * 3 + 2] = roundSensorChannel(blue, count);
}
