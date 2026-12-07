#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/ndt.h>

using Json = nlohmann::json;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;

Cloud::Ptr load_scan(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot read scan " + path);
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % (3 * sizeof(float)) != 0)
        throw std::runtime_error("Scan must contain packed float32 XYZ");
    file.seekg(0);
    std::vector<float> xyz(static_cast<size_t>(bytes) / sizeof(float));
    if (!file.read(reinterpret_cast<char*>(xyz.data()), bytes))
        throw std::runtime_error("Incomplete scan file");
    auto cloud = Cloud::Ptr(new Cloud);
    cloud->reserve(xyz.size() / 3);
    for (size_t i = 0; i < xyz.size(); i += 3) {
        if (std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]))
            cloud->emplace_back(xyz[i], xyz[i + 1], xyz[i + 2]);
    }
    return cloud;
}

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "ndt_worker map.pcd resolution epsilon step_size max_iterations map_voxel\n";
        return 2;
    }
    try {
        auto map = Cloud::Ptr(new Cloud);
        if (pcl::io::loadPCDFile(argv[1], *map) < 0 || map->empty())
            throw std::runtime_error("Cannot load PCD map");
        const size_t original_points = map->size();
        const float map_voxel = std::stof(argv[6]);
        pcl::VoxelGrid<pcl::PointXYZ> filter;
        filter.setInputCloud(map);
        filter.setLeafSize(map_voxel, map_voxel, map_voxel);
        auto target = Cloud::Ptr(new Cloud);
        filter.filter(*target);
        map.reset();

        pcl::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ> ndt;
        ndt.setResolution(std::stof(argv[2]));
        ndt.setTransformationEpsilon(std::stod(argv[3]));
        ndt.setStepSize(std::stod(argv[4]));
        ndt.setMaximumIterations(std::stoi(argv[5]));
        ndt.setInputTarget(target);
        std::cout << Json({{"ready", true}, {"map_points", original_points},
                           {"target_points", target->size()}, {"pcl", PCL_VERSION_PRETTY}}).dump() << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                const Json request = Json::parse(line);
                auto source = load_scan(request.at("scan").get<std::string>());
                const auto values = request.at("initial").get<std::vector<double>>();
                if (values.size() != 16 || source->size() < 30)
                    throw std::runtime_error("Need 16 matrix elements and at least 30 scan points");
                Eigen::Matrix4f initial;
                for (int row = 0; row < 4; ++row)
                    for (int col = 0; col < 4; ++col)
                        initial(row, col) = values[row * 4 + col];
                const auto started = std::chrono::steady_clock::now();
                ndt.setInputSource(source);
                Cloud aligned;
                ndt.align(aligned, initial);
                const auto matrix = ndt.getFinalTransformation();
                std::vector<double> transformation;
                for (int row = 0; row < 4; ++row)
                    for (int col = 0; col < 4; ++col)
                        transformation.push_back(matrix(row, col));
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                std::cout << Json({{"transform", transformation}, {"converged", ndt.hasConverged()},
                    {"iterations", ndt.getFinalNumIteration()},
                    {"likelihood", ndt.getTransformationLikelihood()}, {"seconds", elapsed}}).dump() << std::endl;
            } catch (const std::exception& error) {
                std::cout << Json({{"error", error.what()}}).dump() << std::endl;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
