#ifndef CUDA_FILTERS_H
#define CUDA_FILTERS_H

#include <opencv2/opencv.hpp>

namespace Cuda {

void applyGrayscaleFilter(const cv::Mat& input, cv::Mat& output);
void applyNegativeFilter(const cv::Mat& input, cv::Mat& output);
void applyBlurFilter(const cv::Mat& input, cv::Mat& output);
void applySobelFilter(const cv::Mat& input, cv::Mat& output);
void applyHorizontalFlipFilter(const cv::Mat& input, cv::Mat& output);
void applySepiaFilter(const cv::Mat& input, cv::Mat& output);

}

#endif
