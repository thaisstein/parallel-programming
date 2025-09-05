#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "cuda_filters.h"
#include "cpp_filters.h"
#include <chrono>
#include <iomanip>

namespace fs = std::filesystem;

typedef enum {
    IMPL_CUDA,
    IMPL_OPENCV,
    IMPL_CPP
} impl_e;

impl_e implementation = IMPL_CPP;
std::string impl_name = "serial";

void printUsage(const char* programName) {
    std::cout << "Usage: " << programName << "[--cuda|--opencv|--serial] <filter_code> <frames_number>" << std::endl;
    std::cout << "Filter codes:" << std::endl;
    std::cout << "  1: Grayscale" << std::endl;
    std::cout << "  2: Negative" << std::endl;
    std::cout << "  3: Blur" << std::endl;
    std::cout << "  4: Sobel" << std::endl;
    std::cout << "  5: Horizontal Flip" << std::endl;
    std::cout << "  6: Sepia" << std::endl;
}

void applyProcess(int total_frames, int filterCode,
                  const std::string& inputDir = "frames_in",
                  const std::string& outputDir = "frames_out") {
    for (int i = 0; i < total_frames; ++i) {
        float progress = (float)(i + 1) / total_frames * 100.0f;
        std::cout << std::fixed << std::setprecision(2)
                  << "    " << progress << "% ---- Processing frame "
                  << (i + 1) << " de " << total_frames << "    \r";
        std::cout.flush();

        std::stringstream ss;
        ss << std::setfill('0') << std::setw(4) << i;
        std::string frameName = "frame_" + ss.str() + ".ppm";

        std::string inputPath = inputDir + "/" + frameName;
        std::string outputPath = outputDir + "/" + frameName;

        cv::Mat inputFrame = cv::imread(inputPath, cv::IMREAD_UNCHANGED);
        cv::Mat outputFrame;

        if (inputFrame.empty()) {
            std::cerr << "\nError loading" << inputPath << std::endl;
            continue;
        }

        switch (filterCode) {
        case 1:
            switch (implementation) {
            case IMPL_CPP:
                applyGrayscaleFilter(inputFrame, outputFrame);
                break;
            case IMPL_CUDA:
                Cuda::applyGrayscaleFilter(inputFrame, outputFrame);
                break;
            case IMPL_OPENCV:
                OpenCV::applyGrayscaleFilter(inputFrame, outputFrame);
                break;
            }
            break;
        case 2:
            switch (implementation) {
            case IMPL_CPP:
                applyNegativeFilter(inputFrame, outputFrame);
                break;
            case IMPL_CUDA:
                Cuda::applyNegativeFilter(inputFrame, outputFrame);
                break;
            case IMPL_OPENCV:
                std::cerr << "No opencv implementation of negative filter" << std::endl;
                break;
            }
            break;
        case 3:
            switch (implementation) {
            case IMPL_CPP:
                applyBlurFilter(inputFrame, outputFrame);
                break;
            case IMPL_CUDA:
                Cuda::applyBlurFilter(inputFrame, outputFrame);
                break;
            case IMPL_OPENCV:
                OpenCV::applyBlurFilter(inputFrame, outputFrame);
                break;
            }
            break;
        case 4: {
            switch (implementation) {
            case IMPL_CPP:
                applySobelFilter(inputFrame, outputFrame);
                break;
            case IMPL_CUDA:
                cv::Mat inputFrameGray;
                cv::cvtColor(inputFrame, inputFrameGray, cv::COLOR_BGR2GRAY);
                Cuda::applySobelFilter(inputFrame, outputFrame);
                break;
            case IMPL_OPENCV:
                OpenCV::applySobelFilter(inputFrame, outputFrame);
                break;
            }
            cv::cvtColor(outputFrame, outputFrame, cv::COLOR_GRAY2BGR);
            break;
        }
        case 5:
            switch (implementation) {
            case IMPL_CPP:
                applyHorizontalFlipFilter(inputFrame, outputFrame);
                break;
            case IMPL_CUDA:
                Cuda::applyHorizontalFlipFilter(inputFrame, outputFrame);
                break;
            case IMPL_OPENCV:
                OpenCV::applyHorizontalFlipFilter(inputFrame, outputFrame);
                break;
            }
            break;
        case 6:
            switch (implementation) {
            case IMPL_CPP:
                applySepiaFilter(inputFrame, outputFrame);
                break;
            case IMPL_CUDA:
                Cuda::applySepiaFilter(inputFrame, outputFrame);
                break;
            case IMPL_OPENCV:
                std::cerr << "No opencv implementation of sepia filter" << std::endl;
                break;
            }
            break;
        default:
            std::cerr << "Unknown filter code: " << filterCode << std::endl;
            continue;
        }

        cv::imwrite(outputPath, outputFrame);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        printUsage(argv[0]);
        return 1;
    }

    if(strcmp(argv[1], "--cuda") == 0) {
        implementation = IMPL_CUDA;
        impl_name = "cuda";
        std::cout << "-------- CUDA Implementation --------" << std::endl;
    }
    else if(strcmp(argv[1], "--opencv") == 0) {
        implementation = IMPL_OPENCV;
        impl_name = "opencv";
        std::cout << "-------- OpenCV Implementation --------" << std::endl;
    }
    else {
        std::cout << "-------- Serial C++ Implementation --------" << std::endl;
    }

    int filterCode = std::stoi(argv[2]);
    std::filesystem::path outputDir = "frames_out";
    
    if (!fs::exists(outputDir))
        fs::create_directory(outputDir);
    if (!fs::exists(outputDir / impl_name))
        fs::create_directory(outputDir / impl_name);
    
    int total_frames = atoi(argv[3]);
    std::filesystem::path inputDir = "frames_in";

    auto start = std::chrono::high_resolution_clock::now();
    applyProcess(total_frames, filterCode, inputDir, outputDir / impl_name);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;

    std::cout << std::endl << "Process complete!" << std::endl;
    std::cout << "\nProcessing time: " 
            << std::fixed << std::setprecision(4) 
            << duration.count() << " segundos                   " << std::endl;
    return 0;
}
