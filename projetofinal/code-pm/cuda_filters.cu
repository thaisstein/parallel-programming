#include "cuda_filters.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>

namespace Cuda {

// Error checking macro
#define CUDA_CHECK_ERROR(err) \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    }

__global__ void grayscaleKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels);
__global__ void negativeKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels);
__global__ void blurKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels);
__global__ void sobelKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels);
__global__ void horizontalFlipKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels);
__global__ void sepiaKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels);

// Helper function to launch CUDA kernels com DEBUG
template<typename KernelFunc>
void launchKernel(KernelFunc kernel, const cv::Mat& input, cv::Mat& output) {
    output.create(input.size(), input.type());
    
    int width = input.cols;
    int height = input.rows;
    int channels = input.channels();
    size_t imageSize = width * height * channels * sizeof(unsigned char);
        
    cv::Mat inputContinuous;
    if (!input.isContinuous()) {
        std::cout << "Input is not continuous, creating continuous copy..." << std::endl;
        inputContinuous = input.clone();
    } else {
        inputContinuous = input;
    }
    
    unsigned char *d_input, *d_output;
    CUDA_CHECK_ERROR(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK_ERROR(cudaMalloc(&d_output, imageSize));
    CUDA_CHECK_ERROR(cudaMemcpy(d_input, inputContinuous.data, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);
        
    kernel<<<gridDim, blockDim>>>(d_input, d_output, width, height, channels);
    CUDA_CHECK_ERROR(cudaDeviceSynchronize());
    CUDA_CHECK_ERROR(cudaMemcpy(output.data, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK_ERROR(cudaFree(d_input));
    CUDA_CHECK_ERROR(cudaFree(d_output));    
}

// Apply filters
void applyGrayscaleFilter(const cv::Mat& input, cv::Mat& output) {
    launchKernel(grayscaleKernel, input, output);
}

void applyNegativeFilter(const cv::Mat& input, cv::Mat& output) {
    launchKernel(negativeKernel, input, output);
}

void applyBlurFilter(const cv::Mat& input, cv::Mat& output) {
    launchKernel(blurKernel, input, output);
}

void applySobelFilter(const cv::Mat& input, cv::Mat& output) {
    launchKernel(sobelKernel, input, output);
}

void applyHorizontalFlipFilter(const cv::Mat& input, cv::Mat& output) {
    launchKernel(horizontalFlipKernel, input, output);
}

void applySepiaFilter(const cv::Mat& input, cv::Mat& output) {
    launchKernel(sepiaKernel, input, output);
}

// Kernels
__global__ void grayscaleKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = (y * width + x) * channels;
        
        if (idx + channels - 1 >= width * height * channels) {
            return;
        }
        
        unsigned char r = input[idx + 2];  // R
        unsigned char g = input[idx + 1];  // G
        unsigned char b = input[idx];      // B
        
        unsigned char gray = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
        
        output[idx] = gray;     // B
        output[idx + 1] = gray; // G
        output[idx + 2] = gray; // R
        
        if (channels == 4) {
            output[idx + 3] = input[idx + 3]; // A
        }
    }
}

__global__ void negativeKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = (y * width + x) * channels;
        
        for (int c = 0; c < channels; c++) {
            output[idx + c] = 255 - input[idx + c];
        }
    }
}

__global__ void blurKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    const int kSize = 25;
    const int kRadius = kSize / 2;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    for (int c = 0; c < channels; c++) {
        float sum = 0.0f;

        for (int ky = -kRadius; ky <= kRadius; ky++) {
            int yy = y + ky;
            if (yy < 0) yy = 0;
            if (yy >= height) yy = height - 1;

            for (int kx = -kRadius; kx <= kRadius; kx++) {
                int xx = x + kx;
                if (xx < 0) xx = 0;
                if (xx >= width) xx = width - 1;

                int idx = (yy * width + xx) * channels + c;
                sum += (float)input[idx];
            }
        }

        int out_idx = (y * width + x) * channels + c;
        output[out_idx] = static_cast<unsigned char>(sum / (kSize * kSize));
    }
}

__global__ void old_sobelKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    const int kRadius = 1;
    int gx = 0;
    int gy = 0;

    for (int ky = -kRadius; ky <= kRadius; ky++) {
        int yy = y + ky;
        if (yy < 0) yy = 0;
        if (yy >= height) yy = height - 1;

        for (int kx = -kRadius; kx <= kRadius; kx++) {
            int xx = x + kx;
            if (xx < 0) xx = 0;
            if (xx >= width) xx = width - 1;

            int idx = yy * width + xx;
            unsigned char pixel = input[idx];

            int kx_val = 0;
            if (ky == -1) {
                if (kx == -1) kx_val = -1;
                else if (kx == 0) kx_val = 0;
                else if (kx == 1) kx_val = 1;
            } else if (ky == 0) {
                if (kx == -1) kx_val = -2;
                else if (kx == 0) kx_val = 0;
                else if (kx == 1) kx_val = 2;
            } else if (ky == 1) {
                if (kx == -1) kx_val = -1;
                else if (kx == 0) kx_val = 0;
                else if (kx == 1) kx_val = 1;
            }

            int ky_val = 0;
            if (ky == -1) {
                if (kx == -1) ky_val = -1;
                else if (kx == 0) ky_val = -2;
                else if (kx == 1) ky_val = -1;
            } else if (ky == 0) {
                ky_val = 0;
            } else if (ky == 1) {
                if (kx == -1) ky_val = 1;
                else if (kx == 0) ky_val = 2;
                else if (kx == 1) ky_val = 1;
            }

            gx += pixel * kx_val;
            gy += pixel * ky_val;
        }
    }

    float magnitude = sqrtf((float)(gx * gx + gy * gy));
    if (magnitude > 255.0f) magnitude = 255.0f;

    output[y * width + x] = (unsigned char)(magnitude);
}

__global__ void sobelKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Handle border pixels - set to 0 for edge detection
    if (x == 0 || x == width-1 || y == 0 || y == height-1) {
        int idx = (y * width + x) * channels;
        for (int c = 0; c < channels; c++) {
            output[idx + c] = 0;
        }
        return;
    }

    // Pre-calculate base index for current pixel
    int base_idx = y * width + x;
    
    // Process each channel
    for (int c = 0; c < channels; c++) {
        // Load 3x3 neighborhood with coalesced memory access pattern
        // Row above (y-1)
        unsigned char p00 = input[((y-1) * width + (x-1)) * channels + c];
        unsigned char p01 = input[((y-1) * width + x) * channels + c];
        unsigned char p02 = input[((y-1) * width + (x+1)) * channels + c];
        
        // Current row (y)
        unsigned char p10 = input[(y * width + (x-1)) * channels + c];
        unsigned char p12 = input[(y * width + (x+1)) * channels + c];
        
        // Row below (y+1)
        unsigned char p20 = input[((y+1) * width + (x-1)) * channels + c];
        unsigned char p21 = input[((y+1) * width + x) * channels + c];
        unsigned char p22 = input[((y+1) * width + (x+1)) * channels + c];

        // Sobel X kernel: [-1 0 1; -2 0 2; -1 0 1]
        int gx = -p00 + p02 - 2*p10 + 2*p12 - p20 + p22;
        
        // Sobel Y kernel: [-1 -2 -1; 0 0 0; 1 2 1]
        int gy = -p00 - 2*p01 - p02 + p20 + 2*p21 + p22;

        // Calculate magnitude using integer approximation: |gx| + |gy|
        // This is faster than sqrt and often sufficient for edge detection
        int magnitude = abs(gx) + abs(gy);
        
        // Clamp to 255
        magnitude = min(magnitude, 255);

        output[base_idx * channels + c] = (unsigned char)magnitude;
    }
}

__global__ void horizontalFlipKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int inputIdx  = (y * width + x) * channels;
        int outputIdx = (y * width + (width - 1 - x)) * channels;

        for (int c = 0; c < channels; ++c) {
            output[outputIdx + c] = input[inputIdx + c];
        }
    }
}
__global__ void sepiaKernel(const unsigned char* input, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * channels;

        float b = input[idx];
        float g = input[idx + 1];
        float r = input[idx + 2];

        unsigned char out_r = min(255.0f, 0.393f * r + 0.769f * g + 0.189f * b);
        unsigned char out_g = min(255.0f, 0.349f * r + 0.686f * g + 0.168f * b);
        unsigned char out_b = min(255.0f, 0.272f * r + 0.534f * g + 0.131f * b);

        output[idx]     = out_b;
        output[idx + 1] = out_g;
        output[idx + 2] = out_r;

        if (channels == 4) {
            output[idx + 3] = input[idx + 3];
        }
    }
}

}
