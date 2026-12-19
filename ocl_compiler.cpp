
#ifdef  OPENCLEAR_R_BUILD
#undef  OPENCLEAR_R_BUILD
#endif
#ifdef OPENCLEAR_NO_OUTPUT
#undef OPENCLEAR_NO_OUTPUT
#endif

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cctype>
#include <cstdlib>
#include <unistd.h> // für _exit() unter Linux

#ifdef __APPLE__
  #define CL_TARGET_OPENCL_VERSION 120
  #define CL_HPP_TARGET_OPENCL_VERSION 120
  #define CL_HPP_MINIMUM_OPENCL_VERSION 120
#else
  #define CL_TARGET_OPENCL_VERSION 300
  #define CL_HPP_TARGET_OPENCL_VERSION 300
  #define CL_HPP_MINIMUM_OPENCL_VERSION 100
#endif
#ifndef CL_HPP_ENABLE_EXCEPTIONS
  #define CL_HPP_ENABLE_EXCEPTIONS
#endif


// the global storage variable for the library
static std::string global_math_library_code = "\n";

// the file is output dynamically here
inline std::string get_opencl_c_code() { 
    return global_math_library_code; 
}

#include "src/OpenCL/include/CL/opencl.hpp"
#include "src/opencl.hpp"

void print_usage() {
  std::cout << "Usage: ocl_compiler [-k <kernel_path>] -i <kernel.cl> -c <cache_base_dir> "
            << "-p <platform_idx> -d <device_idx> [-P <platform_name>] [-D <device_name>] "
            << "[-l <library_file.cl>] [-f] [-o <options>] [-v]" << std::endl;
}

int main(int argc, char* argv[]) {
    std::string input_path = "";
    std::string kernel_dir  = "";
    std::string cache_base = "./.cl_cache";
    std::string library_file_path = ""; 
    std::string build_opts = ""; 
    
    std::string rcpp_platform_name = "";
    std::string rcpp_device_name = "";

    int platform_idx = 0;
    int device_idx = 0;
    bool force_float = false; 

    // The CLI parser intercepts all arguments in a non-blocking manner
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if ((arg == "-i" || arg == "--input") && i + 1 < argc) input_path = argv[++i];
        else if ((arg == "-c" || arg == "--cache") && i + 1 < argc) cache_base = argv[++i];
        else if ((arg == "-p" || arg == "--platform") && i + 1 < argc) platform_idx = std::stoi(argv[++i]);
        else if ((arg == "-d" || arg == "--device") && i + 1 < argc) device_idx = std::stoi(argv[++i]);
        else if ((arg == "-l" || arg == "--library") && i + 1 < argc) library_file_path = argv[++i]; 
        else if ((arg == "-k" || arg == "--kernel-dir") && i + 1 < argc) kernel_dir = argv[++i];
        else if ((arg == "-o" || arg == "--options") && i + 1 < argc) build_opts = argv[++i]; 
        else if ((arg == "-P" || arg == "--platform-name") && i + 1 < argc) rcpp_platform_name = argv[++i];
        else if ((arg == "-D" || arg == "--device-name") && i + 1 < argc) rcpp_device_name = argv[++i];
        else if (arg == "-f" || arg == "--force-float") force_float = true; 
        else if (arg == "-v" || arg == "--verbose") {
            get_opencl_print_enabled() = true; 
        }
        else if ((arg == "-h" || arg == "--help")) print_usage();
    }
    
    if (input_path.empty()) {
        print_usage();
        return(1);
    }

    std::string kernel_file_name = input_path; 
    std::string kernel_dir_path  = kernel_dir;  
    std::string kernel_path_final = "";

    bool starts_with_dot = (kernel_file_name.rfind("./", 0) == 0 || kernel_file_name.rfind(".\\", 0) == 0);

    if (starts_with_dot) {
        std::ifstream test_file(kernel_file_name);
        if (test_file.good()) {
            kernel_path_final = kernel_file_name;
        } else {
            std::cerr << "[ocl_compiler] Explicitly requested local kernel file not found: " << kernel_file_name << std::endl;
            _exit(1);
        }
    } else {
        std::ifstream local_file(kernel_file_name);
        if (local_file.good()) {
            kernel_path_final = kernel_file_name;
        } else {
            std::string fallback_path = kernel_dir_path + "/" + kernel_file_name;
            std::ifstream package_file(fallback_path);
            if (package_file.good()) {
                kernel_path_final = fallback_path;
            } else {
                std::cerr << "[ocl_compiler] Kernel file not found locally or at " << fallback_path << "!" << std::endl;
                _exit(1);
            }
        }
    }


    std::ifstream kernel_file(kernel_path_final);
    if (!kernel_file.good()) {
        std::cerr << "Error: Could not open kernel file: " << kernel_path_final << "\n";
        return(1);
    }
    std::stringstream str_stream;
    str_stream << kernel_file.rdbuf();
    std::string core_kernel = str_stream.str();
    kernel_file.close();

    if (!library_file_path.empty()) {
        std::ifstream lib_file(library_file_path);
        if (lib_file.good()) {
            std::stringstream lib_stream;
            lib_stream << lib_file.rdbuf();
            global_math_library_code = lib_stream.str() + "\n";
            lib_file.close();
        } else {
            std::cerr << " Warning: Math-Library '" << library_file_path << "' could not be opened! Continue without.\n";
        }
    }

    // =========================================================================
    // OS ​​AND ARCH LABELS
    // =========================================================================
    std::string os_label = "unknown";
    std::string arch_label = "x86_64";
#if defined(__x86_64__) || defined(_M_X64)
    arch_label = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    arch_label = "arm64";
#endif

#if defined(_WIN32)
    os_label = "windows_" + arch_label;
#elif defined(__APPLE__)
    os_label = "macos_" + arch_label;
#elif defined(__linux__)
    os_label = "linux_" + arch_label;
#endif

    auto clean_str = [](std::string s) {
        std::string res = "";
        for (char c : s) {
            if (std::isalnum(c)) res += std::tolower(c);
            else if (c == ' ' || c == '-' || c == '_') res += '_';
        }
        return res;
    };

    size_t last_slash = input_path.find_last_of("/\\");
    std::string raw_file = (last_slash == std::string::npos) ? input_path : input_path.substr(last_slash + 1);
    std::string base_filename = raw_file.substr(0, raw_file.find_last_of("."));
    std::string filename = base_filename + (force_float ? "_float" : "_double");
    if (build_opts.find("USE_FAST_RNG") != std::string::npos) {
       filename += "_xor";
    } else {
       filename += "_mt";
    }

    //  EXTERNAL VARIABLES: Visible to the scope
    cl::Device device;
    cl::Program cl_program;
    std::string output_path = "";
    try {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platform_idx >= (int)platforms.size()) {
            std::cerr << "Error: Platform index " << platform_idx << " does not exist.\n";
            return(1);
        }
        cl::Platform platform = platforms[platform_idx];

        std::vector<cl::Device> devices;
        platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
        if (device_idx >= (int)devices.size()) {
            std::cerr << "Error: Device index " << device_idx << " does not exist.\n";
            return(1);
        }
        device = devices[device_idx];

        cl::Context context(device);
        cl_int err = 0;
        cl::CommandQueue queue(context, device, 0, &err);

        // 1. STRATEGIC PATH DECISION:
        // Did we have explicit names dictated from Rcpp? If so, let's use them!
        std::string final_platform_folder = rcpp_platform_name.empty() ? clean_str(platform.getInfo<CL_PLATFORM_NAME>()) : rcpp_platform_name;
        std::string final_device_folder   = rcpp_device_name.empty()   ? clean_str(device.getInfo<CL_DEVICE_NAME>())   : rcpp_device_name;

        // This is where the target path is created
        output_path = cache_base + "/" + os_label + "/" + 
                      final_platform_folder + "/" + 
                      final_device_folder + "/" + 
                      filename + ".bin";

        std::string platform_name = platform.getInfo<CL_PLATFORM_NAME>();
        std::string platform_lower = "";
        for (char c : platform_name) platform_lower += std::tolower(c);
        
        bool is_amd = (platform_lower.find("amd") != std::string::npos);
        bool is_cpu = (device.getInfo<CL_DEVICE_TYPE>() == CL_DEVICE_TYPE_CPU);

        // =========================================================================
        // the proactive amd-gpu special path (now 100% coupled to rcpp!)
        // =========================================================================
        if (is_amd && !is_cpu) {

            // AUTOMATIC FOLDER CREATE (Prevents 'No such file or directory')
            size_t final_slash = output_path.find_last_of("/\\");
            if (final_slash != std::string::npos) {
                std::string target_dir = output_path.substr(0, final_slash);
#ifdef _WIN32
                // Windows-compatible creation of folders (cmd.exe does not accept -p)
                // We replace slashes with backslashes for the system call
                std::replace(target_dir.begin(), target_dir.end(), '/', '\\');
                std::string mkdir_cmd = "if not exist \"" + target_dir + "\" mkdir \"" + target_dir + "\"";
#else
                std::string mkdir_cmd = "mkdir -p " + target_dir;
#endif
                int r1 = std::system(mkdir_cmd.c_str()); 
                (void)r1; // Silences GCC warn_unused_result
             }

            // Emulate complete OpenCL-C source code in RAM
            std::string tmp_cl_source = cache_base + "/amd_temp_jit.cl";
            std::ofstream tmp_out(tmp_cl_source);
            
            tmp_out << "#define cl_workgroup_size 64u\n"
                    << (force_float ? "typedef float real;\n" : "typedef double real;\n")
                    << "typedef " << (force_float ? "float2" : "double2") << " real2;\n"
                    << "typedef " << (force_float ? "float3" : "double3") << " real3;\n"
                    << "typedef " << (force_float ? "float4" : "double4") << " real4;\n"
                    << "typedef " << (force_float ? "float8" : "double8") << " real8;\n"
                    << global_math_library_code << "\n" << core_kernel;
            tmp_out.close();

            // Command line for the native AMD compiler frontend (Target is fed from Rcpp specification!)
            std::string clang_cmd = "/opt/rocm/llvm/bin/clang -x cl -cl-std=CL2.0 " 
                                    "-Xclang -finclude-default-header " 
                                    "-target amdgcn-amd-amdhsa -mcpu=" + final_device_folder + 
                                    " " + build_opts + " " + tmp_cl_source + " -o " + output_path;
            
            int exit_code = std::system(clang_cmd.c_str());
            std::remove(tmp_cl_source.c_str()); // Delete temporary source code corpse

            if (exit_code == 0) {
                _exit(0); 
            } else {
                std::cerr << "Error: Proactive AMD clang build failed with code: " << exit_code << std::endl;
                return(1);
            }
        }

        // =========================================================================
        // STANDARD PATH (For Nvidia, Intel GPU, Intel CPU and AMD CPU via PoCL)
        // =========================================================================
        Device physx_device(context(), device(), queue());

 
        if (force_float) {
          physx_device.info.is_fp64_capable = 0; 
        } 
    
        physx_device.set_kernel_source(core_kernel);


        // ======================================================================
        // WRAPPED COMPILER CALL AGAINST ABORTS
        // ======================================================================
        try {
            physx_device.compile_kernel(build_opts, false);
        } 
        catch (const std::exception &e) {
            std::cerr << "[ocl_compiler] Exception during compile_kernel: " << e.what() << "\n";
            // Despite the crash: Try to press the log out of the driver immediately!
            cl_program = physx_device.get_cl_program();
            if (device() != nullptr) {
                size_t log_size = 0;
                clGetProgramBuildInfo(cl_program(), device(), CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
                if (log_size > 0) {
                    std::vector<char> raw_log(log_size);
                    clGetProgramBuildInfo(cl_program(), device(), CL_PROGRAM_BUILD_LOG, log_size, raw_log.data(), NULL);
                    std::cerr << "\n=================== NATIVE OPENCL COMPILER LOG (FATAL) ===========\n"
                              << raw_log.data()
                              << "\n==================================================================\n\n";
                    std::cerr.flush();
                }
            }
            _exit(1); // Exit in a controlled manner so that R reads the pipes!
        }

        cl_program = physx_device.get_cl_program();

        cl_program = physx_device.get_cl_program();

        //  NOW DIRECTLY: Read out the log while the device and program are still in scope!
        if (device() != nullptr) {
            try {
                std::string build_log = cl_program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                // If the log is not completely empty, immediately throw it out to std::cerr
                if (!build_log.empty() && build_log != "\n") {
                    std::cerr << "\n=================== NATIVE OPENCL COMPILER LOG ===================\n"
                              << build_log
                              << "==================================================================\n\n";
                    std::clog.flush(); // Force unbuffered writes at the OS level
                    std::cerr.flush();
                }
            } catch (...) {
                // Fallback via raw C API if the C++ wrapper class bugs
                size_t log_size = 0;
                clGetProgramBuildInfo(cl_program(), device(), CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
                if (log_size > 0) {
                    std::vector<char> raw_log(log_size);
                    clGetProgramBuildInfo(cl_program(), device(), CL_PROGRAM_BUILD_LOG, log_size, raw_log.data(), NULL);
                    std::cerr << "\n=================== NATIVE OPENCL COMPILER LOG (RAW) =============\n"
                              << raw_log.data()
                              << "\n==================================================================\n\n";
                    std::cerr.flush();
                }
            }
        }

        // If we weren't in the AMD special route, let's make sure folders exist
        size_t final_slash = output_path.find_last_of("/\\");
        if (final_slash != std::string::npos) {
            std::string target_dir = output_path.substr(0, final_slash);
#ifdef _WIN32
            std::replace(target_dir.begin(), target_dir.end(), '/', '\\');
            std::string mkdir_cmd = "if not exist \"" + target_dir + "\" mkdir \"" + target_dir + "\"";
#else
            std::string mkdir_cmd = "mkdir -p " + target_dir;
#endif
            int r2 = std::system(mkdir_cmd.c_str()); 
            (void)r2; 
        }

        auto bin_data = cl_program.getInfo<CL_PROGRAM_BINARIES>();
        if (!bin_data[0].empty() && bin_data[0].size() > 0) {
            std::ofstream out(output_path, std::ios::binary | std::ios::out);
            out.write(reinterpret_cast<const char*>(bin_data[0].data()), bin_data[0].size());
            out.close();
            
            std::cerr << std::flush;
            std::cout << std::flush;
            
            #if defined(OPENCLEAR_R_BUILD)
              return(0); 
            #else
              _exit(0); // Safe now, since the log above has already been squeezed out via std::cerr.flush()!
            #endif
        } else {
            std::cerr << "Error: No valid OpenCL binaries returned from driver.\n" << std::flush;
            return(1);
        }
    }
    catch (cl::Error &err) {
        if (err.err() == CL_BUILD_PROGRAM_FAILURE && device() != nullptr) {
            std::cerr << "\n=================== NATIVE OPENCL COMPILER LOG ===================\n";
            try {
                std::string build_log = cl_program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                std::cerr << build_log << "\n";
            } 
            catch (const cl::Error &log_err) {
                std::cerr << "Error retrieving log via C++ wrapper: " << log_err.what() << "\n";
                std::cerr << "Trying raw C API query...\n";
                
                size_t log_size = 0;
                clGetProgramBuildInfo(cl_program(), device(), CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
                if (log_size > 0) {
                    std::vector<char> raw_log(log_size);
                    clGetProgramBuildInfo(cl_program(), device(), CL_PROGRAM_BUILD_LOG, log_size, raw_log.data(), NULL);
                    std::cerr << raw_log.data() << "\n";
                }
            }
            std::cerr << "==================================================================\n\n" << std::flush;
        }
      
        return(1);
    }

    return(0);
}
