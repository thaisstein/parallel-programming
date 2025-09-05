#ifndef CPP_FILTERS_H
#define CPP_FILTERS_H

#include <opencv2/opencv.hpp>

// Standard implementations using nested loops
void applyGrayscaleFilter(const cv::Mat& input, cv::Mat& output);
void applyNegativeFilter(const cv::Mat& input, cv::Mat& output);
void applyBlurFilter(const cv::Mat& input, cv::Mat& output);
void applySobelFilter(const cv::Mat& input, cv::Mat& output);
void applyHorizontalFlipFilter(const cv::Mat& input, cv::Mat& output);
void applySepiaFilter(const cv::Mat& input, cv::Mat& output);

// Optimized implementations using direct pointer access and OpenCV functions
namespace OpenCV {
    void applyGrayscaleFilter(const cv::Mat& input, cv::Mat& output);
    void applyBlurFilter(const cv::Mat& input, cv::Mat& output);
    void applySobelFilter(const cv::Mat& input, cv::Mat& output);
    void applyHorizontalFlipFilter(const cv::Mat& input, cv::Mat& output);
}

#endif // CPP_FILTERS_H
