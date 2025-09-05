#include "cpp_filters.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <algorithm>
#include <cmath>

void applyGrayscaleFilter(const cv::Mat& input, cv::Mat& output) {
    output.create(input.size(), input.type());
    
    if (input.channels() >= 3) {
        const unsigned char* inputPtr = input.ptr<unsigned char>();
        unsigned char* outputPtr = output.ptr<unsigned char>();
        
        int totalPixels = input.rows * input.cols;
        int channels = input.channels();
        
        for (int i = 0; i < totalPixels; i++) {
            int idx = i * channels;
            unsigned char b = inputPtr[idx];
            unsigned char g = inputPtr[idx + 1];
            unsigned char r = inputPtr[idx + 2];
            
            unsigned char gray = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
            
            outputPtr[idx] = gray;     // B
            outputPtr[idx + 1] = gray; // G
            outputPtr[idx + 2] = gray; // R
            
            if (channels == 4) {
                outputPtr[idx + 3] = inputPtr[idx + 3]; // Alpha
            }
        }
    } else {
        input.copyTo(output);
    }
}

void applyNegativeFilter(const cv::Mat& input, cv::Mat& output) {
    output.create(input.size(), input.type());
    
    int width = input.cols;
    int height = input.rows;
    int channels = input.channels();
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (channels >= 3) {
                cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);
                output.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    255 - pixel[0],  // B
                    255 - pixel[1],  // G
                    255 - pixel[2]   // R
                );
            } else if (channels == 1) {
                unsigned char pixel = input.at<unsigned char>(y, x);
                output.at<unsigned char>(y, x) = 255 - pixel;
            }
        }
    }
}

void applyBlurFilter(const cv::Mat& input, cv::Mat& output) {
    output.create(input.size(), input.type());
    
    int width = input.cols;
    int height = input.rows;
    int channels = input.channels();
    
    const int kSize = 25;
    const int kRadius = kSize / 2;
    const float kernelWeight = 1.0f / (kSize * kSize);
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (channels >= 3) {
                float sumB = 0.0f, sumG = 0.0f, sumR = 0.0f;
                
                for (int ky = -kRadius; ky <= kRadius; ky++) {
                    int yy = std::max(0, std::min(height - 1, y + ky));
                    
                    for (int kx = -kRadius; kx <= kRadius; kx++) {
                        int xx = std::max(0, std::min(width - 1, x + kx));
                        
                        cv::Vec3b pixel = input.at<cv::Vec3b>(yy, xx);
                        sumB += pixel[0];
                        sumG += pixel[1];
                        sumR += pixel[2];
                    }
                }
                
                output.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    static_cast<unsigned char>(sumB * kernelWeight),
                    static_cast<unsigned char>(sumG * kernelWeight),
                    static_cast<unsigned char>(sumR * kernelWeight)
                );
            } else if (channels == 1) {
                float sum = 0.0f;
                
                for (int ky = -kRadius; ky <= kRadius; ky++) {
                    int yy = std::max(0, std::min(height - 1, y + ky));
                    
                    for (int kx = -kRadius; kx <= kRadius; kx++) {
                        int xx = std::max(0, std::min(width - 1, x + kx));
                        sum += input.at<unsigned char>(yy, xx);
                    }
                }
                
                output.at<unsigned char>(y, x) = static_cast<unsigned char>(sum * kernelWeight);
            }
        }
    }
}

void applySobelFilter(const cv::Mat& input, cv::Mat& output) {
    // Convert to grayscale first if not already
    cv::Mat grayInput;
    if (input.channels() > 1) {
        cv::cvtColor(input, grayInput, cv::COLOR_BGR2GRAY);
    } else {
        grayInput = input;
    }
    
    output.create(grayInput.size(), CV_8UC1);
    
    int width = grayInput.cols;
    int height = grayInput.rows;
    
    // Sobel X kernel: [-1 0 1; -2 0 2; -1 0 1]
    const int sobelX[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
    
    // Sobel Y kernel: [-1 -2 -1; 0 0 0; 1 2 1]
    const int sobelY[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            // Handle border pixels
            if (x == 0 || x == width-1 || y == 0 || y == height-1) {
                output.at<unsigned char>(y, x) = 0;
                continue;
            }
            
            int gx = 0, gy = 0;
            
            // Apply Sobel kernels
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    unsigned char pixel = grayInput.at<unsigned char>(y + ky, x + kx);
                    gx += pixel * sobelX[ky + 1][kx + 1];
                    gy += pixel * sobelY[ky + 1][kx + 1];
                }
            }
            
            // Calculate magnitude using L1 norm (faster than L2)
            int magnitude = std::abs(gx) + std::abs(gy);
            magnitude = std::min(magnitude, 255);
            
            output.at<unsigned char>(y, x) = static_cast<unsigned char>(magnitude);
        }
    }
}

void applyHorizontalFlipFilter(const cv::Mat& input, cv::Mat& output) {
    output.create(input.size(), input.type());
    
    int width = input.cols;
    int height = input.rows;
    int channels = input.channels();
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int flippedX = width - 1 - x;
            
            if (channels >= 3) {
                cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);
                output.at<cv::Vec3b>(y, flippedX) = pixel;
            } else if (channels == 1) {
                unsigned char pixel = input.at<unsigned char>(y, x);
                output.at<unsigned char>(y, flippedX) = pixel;
            }
        }
    }
}

void applySepiaFilter(const cv::Mat& input, cv::Mat& output) {
    output.create(input.size(), input.type());
    
    int width = input.cols;
    int height = input.rows;
    int channels = input.channels();
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (channels >= 3) {
                cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);
                float b = pixel[0];
                float g = pixel[1];
                float r = pixel[2];
                
                // Sepia transformation matrix
                unsigned char out_r = static_cast<unsigned char>(std::min(255.0f, 0.393f * r + 0.769f * g + 0.189f * b));
                unsigned char out_g = static_cast<unsigned char>(std::min(255.0f, 0.349f * r + 0.686f * g + 0.168f * b));
                unsigned char out_b = static_cast<unsigned char>(std::min(255.0f, 0.272f * r + 0.534f * g + 0.131f * b));
                
                output.at<cv::Vec3b>(y, x) = cv::Vec3b(out_b, out_g, out_r);
            } else if (channels == 1) {
                // For grayscale, apply a simple sepia-like tint
                unsigned char pixel = input.at<unsigned char>(y, x);
                output.at<unsigned char>(y, x) = static_cast<unsigned char>(std::min(255.0f, pixel * 1.1f));
            }
        }
    }
}

// Alternative optimized versions using OpenCV's direct memory access
namespace OpenCV {
    
// Apply filters
void applyGrayscaleFilter(const cv::Mat& input, cv::Mat& output) {
    if (input.channels() == 1) {
        // Already grayscale, just copy
        input.copyTo(output);
    } else if (input.channels() >= 3) {
        // Convert to grayscale but keep as 3-channel (BGR format with same values in all channels)
        cv::Mat grayTemp;
        cv::cvtColor(input, grayTemp, cv::COLOR_BGR2GRAY);
        cv::cvtColor(grayTemp, output, cv::COLOR_GRAY2BGR);
    } else {
        // Fallback for unusual channel counts
        input.copyTo(output);
    }
}

void applyBlurFilter(const cv::Mat& input, cv::Mat& output) {
    // Use OpenCV's optimized Gaussian blur for better performance
    cv::GaussianBlur(input, output, cv::Size(25, 25), 0, 0);
}

void applySobelFilter(const cv::Mat& input, cv::Mat& output) {
    cv::Mat grayInput;
    if (input.channels() > 1) {
        cv::cvtColor(input, grayInput, cv::COLOR_BGR2GRAY);
    } else {
        grayInput = input;
    }
    
    cv::Mat gradX, gradY;
    cv::Sobel(grayInput, gradX, CV_16S, 1, 0, 3);
    cv::Sobel(grayInput, gradY, CV_16S, 0, 1, 3);
    
    cv::Mat absGradX, absGradY;
    cv::convertScaleAbs(gradX, absGradX);
    cv::convertScaleAbs(gradY, absGradY);
    
    cv::addWeighted(absGradX, 0.5, absGradY, 0.5, 0, output);
}

void applyHorizontalFlipFilter(const cv::Mat& input, cv::Mat& output) {
    cv::flip(input, output, 1); // 1 for horizontal flip
}

} // namespace Optimized
