#pragma once
/**
 * @file opencl.hpp
 * @brief C++ host-device wrapper for OpenCL execution in OpenCLeaR.
 *
 * Adapted from ProjectPhysX/OpenCL-Wrapper with CRAN-compliant output routing,
 * dynamic FP32/FP64 `real` precision switching, Windows WDDM handle wrapping,
 * and persistent binary caching (`.cl_cache`).
 *
 * @defgroup cpp_api C++ Host-Device API (Rcpp Interface)
 * @brief Classes available inside `oclFunction()` Rcpp interface snippets (`*device`, `Memory<real>`, `Kernel`).
 */

#include <new>
#include <future>
#include <thread>
#include <chrono>
#include <sys/stat.h>
#ifdef __APPLE__
#include <sys/utsname.h>
#endif

#define WORKGROUP_SIZE 64 // needs to be 64 to fully use AMD GPUs
//#define PTX
#define LOG

// https://github.com/KhronosGroup/OpenCL-Headers
// https://github.com/KhronosGroup/OpenCL-CLHPP
#define CL_HPP_MINIMUM_OPENCL_VERSION 100
#if !defined(__APPLE__) // Windows/Linux/Android
#if !defined CL_HPP_TARGET_OPENCL_VERSION
#define CL_HPP_TARGET_OPENCL_VERSION 300 // Windows/Linux/Android can use OpenCL 3.0
#endif
#else // macOS
#if !defined CL_HPP_TARGET_OPENCL_VERSION
#define CL_HPP_TARGET_OPENCL_VERSION 120 // macOS only supports OpenCL 1.2
#endif
#endif // macOS

//#ifndef CL_HPP_ENABLE_EXCEPTIONS
//#define CL_HPP_ENABLE_EXCEPTIONS
//#endif

// =============================================================================
// 🛡️ fix CRAN notes: Disables deprecated warnings for the Khronos headers
// =============================================================================
#if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include <CL/opencl.hpp>

#if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic pop
#endif

#include "utilities.hpp"
using cl::Event;

static const string driver_installation_instructions =
#ifdef _WIN32
  R"(|----------------.------------------------------------------------------------'
    |       AMD GPUs | https://www.amd.com/en/support/download/drivers.html
    |     Intel GPUs | https://www.intel.com/content/www/us/en/download/785597/intel-arc-iris-xe-graphics-windows.html
    |    Nvidia GPUs | https://www.nvidia.com/Download/index.aspx
    | AMD/Intel CPUs | https://www.intel.com/content/www/us/en/developer/articles/technical/intel-cpu-runtime-for-opencl-applications-with-sycl-support.html
    |----------------'------------------------------------------------------------.
    | Don't forget to reboot after installation! Press Enter to exit.             |
    '-----------------------------------------------------------------------------')""\n";
#else // Linux
string("'-----------------------------------------------------------------------------'\n")+R"(
    )"+string("\033[31m")+R"(.-----------------------------------------------------------------------------.
    | AMD GPU Drivers, which contain the OpenCL Runtime                           |
    '-----------------------------------------------------------------------------'
    sudo apt update && sudo apt upgrade -y
    sudo apt install -y g++ git make ocl-icd-libopencl1 ocl-icd-opencl-dev
    mkdir -p ~/amdgpu
    wget -P ~/amdgpu https://repo.radeon.com/amdgpu-install/25.35/ubuntu/noble/amdgpu-install_7.2.70200-1_all.deb
    sudo apt install -y ~/amdgpu/amdgpu-install*.deb
    sudo amdgpu-install -y --usecase=graphics,rocm,opencl --opencl=rocr
    sudo usermod -a -G render,video $(whoami)
    rm -r ~/amdgpu
    sudo shutdown -r now

    )"+string("\033[36m")+R"(.-----------------------------------------------------------------------------.
    | Intel GPU Drivers are already installed, only the OpenCL Runtime is needed  |
    '-----------------------------------------------------------------------------'
    sudo apt update && sudo apt upgrade -y
    sudo apt install -y g++ git make ocl-icd-libopencl1 ocl-icd-opencl-dev intel-opencl-icd
    sudo usermod -a -G render $(whoami)
    sudo shutdown -r now

    )"+string("\033[32m")+R"(.-----------------------------------------------------------------------------.
    | Nvidia GPU Drivers, which contain the OpenCL Runtime                        |
    '-----------------------------------------------------------------------------'
    sudo apt update && sudo apt upgrade -y
    sudo apt install -y g++ git make ocl-icd-libopencl1 ocl-icd-opencl-dev nvidia-driver-580
    sudo shutdown -r now

    )"+string("\033[96m")+R"(.-----------------------------------------------------------------------------.
    | CPU Option 1: Intel CPU Runtime for OpenCL (works for both AMD/Intel CPUs)  |
    '-----------------------------------------------------------------------------'
    export OCLV="oclcpuexp-2025.21.10.0.10_160000_rel"
    export TBBV="oneapi-tbb-2022.3.0"
    sudo apt update && sudo apt upgrade -y
    sudo apt install -y g++ git make ocl-icd-libopencl1 ocl-icd-opencl-dev
    sudo mkdir -p ~/cpurt /opt/intel/${OCLV} /etc/OpenCL/vendors /etc/ld.so.conf.d
    sudo wget -P ~/cpurt https://github.com/intel/llvm/releases/download/2025-WW45/${OCLV}.tar.gz
    sudo wget -P ~/cpurt https://github.com/uxlfoundation/oneTBB/releases/download/v2022.3.0/${TBBV}-lin.tgz
    sudo tar -zxvf ~/cpurt/${OCLV}.tar.gz -C /opt/intel/${OCLV}
    sudo tar -zxvf ~/cpurt/${TBBV}-lin.tgz -C /opt/intel
    echo /opt/intel/${OCLV}/x64/libintelocl.so | sudo tee /etc/OpenCL/vendors/intel_expcpu.icd
    echo /opt/intel/${OCLV}/x64 | sudo tee /etc/ld.so.conf.d/libintelopenclexp.conf
    sudo ln -sf /opt/intel/${TBBV}/lib/intel64/gcc4.8/libtbb.so /opt/intel/${OCLV}/x64
    sudo ln -sf /opt/intel/${TBBV}/lib/intel64/gcc4.8/libtbbmalloc.so /opt/intel/${OCLV}/x64
    sudo ln -sf /opt/intel/${TBBV}/lib/intel64/gcc4.8/libtbb.so.12 /opt/intel/${OCLV}/x64
    sudo ln -sf /opt/intel/${TBBV}/lib/intel64/gcc4.8/libtbbmalloc.so.2 /opt/intel/${OCLV}/x64
    sudo ldconfig -f /etc/ld.so.conf.d/libintelopenclexp.conf
    sudo rm -r ~/cpurt

    )"+string("\033[33m")+R"(.-----------------------------------------------------------------------------.
     | CPU Option 2: PoCL                                                          |
    '-----------------------------------------------------------------------------'
    sudo apt update && sudo apt upgrade -y
    sudo apt install -y g++ git make ocl-icd-libopencl1 ocl-icd-opencl-dev pocl-opencl-icd

    )"+string("\033[0m");
#endif // Linux

/**
 * @ingroup cpp_api
 * @brief Hardware metadata and capability flags for an OpenCL device.
 */
struct Device_Info {
  cl::Device cl_device;           ///< Underlying Khronos OpenCL device handle.
  cl::Context cl_context;         ///< OpenCL context associated with this device.
  uint id = 0u;                   ///< Unique global device ID assigned by `get_devices()`.
  int platform_idx = 0;           ///< Zero-based OpenCL platform index.
  int device_idx = 0;             ///< Zero-based device index within the platform.
  string name = "";               ///< Device model name (board name on AMD GPUs).
  string vendor = "";             ///< Hardware vendor name.
  string driver_version = "";     ///< Installed OpenCL driver version string.
  string opencl_c_version = "";   ///< Highest supported OpenCL C version (e.g. `"1.2"`, `"3.0"`).
  uint memory = 0u;               ///< Total global device memory (VRAM/RAM) in MB.
  uint memory_used = 0u;          ///< Currently allocated device memory tracked by `Memory` in MB.
  uint global_cache = 0u;         ///< Global memory cache size in KB.
  uint local_cache = 0u;          ///< Local (shared) workgroup memory size in KB.
  uint max_global_buffer = 0u;    ///< Maximum single global buffer allocation size in MB.
  uint max_constant_buffer = 0u;  ///< Maximum constant buffer size in KB.
  uint compute_units = 0u;        ///< Number of compute units (SMs / EUs / CUs).
  uint clock_frequency = 0u;      ///< Maximum core clock frequency in MHz.
  bool is_cpu = false;            ///< `true` if the device is a CPU.
  bool is_gpu = false;            ///< `true` if the device is a GPU.
  bool uses_ram = false;          ///< `true` if device shares host RAM (CPU or integrated GPU).
  uint is_fp64_capable = 0u;      ///< Non-zero if double-precision (`double` / `real`) is supported.
  uint is_fp32_capable = 0u;      ///< Native FP32 vector width.
  uint is_fp16_capable = 0u;      ///< Non-zero if half-precision (`half`) is supported.
  uint is_int64_capable = 0u;     ///< Native 64-bit integer vector width.
  uint is_int32_capable = 0u;     ///< Native 32-bit integer vector width.
  uint is_int16_capable = 0u;     ///< Native 16-bit integer vector width.
  uint is_int8_capable = 0u;      ///< Native 8-bit integer vector width.
  uint is_dp4a_capable = 0u;      ///< Non-zero if 4x8-bit packed integer dot product is supported.
  uint cores = 0u;                ///< Estimated physical compute cores.
  float tflops = 0.0f;            ///< Estimated peak FP32 performance in TFLOPs/s.
  uint intel_compute_capability = 0u;  ///< Encoded Intel GPU IP version (`major*100000 + minor*100 + rev`).
  uint nvidia_compute_capability = 0u; ///< Encoded NVIDIA Compute Capability (`major*10 + minor`, e.g. `89`).
  bool patch_intel_gpu_above_4gb = false; ///< Enables `>4 GB` allocations on Intel GPUs.
  bool patch_nvidia_fp16 = false;         ///< Enables FP16 arithmetic on NVIDIA Pascal+ GPUs.
  bool patch_legacy_gpu_fma = false;      ///< Replaces slow `fma(a,b,c)` with `a*b+c` on legacy GPUs.
  inline Device_Info(const cl::Device& cl_device, const cl::Context& cl_context, const uint id) {
    this->cl_device = cl_device; // see https://www.khronos.org/registry/OpenCL/sdk/1.2/docs/man/xhtml/clGetDeviceInfo.html
    this->cl_context = cl_context;
    this->id = id;
    name = trim(cl_device.getInfo<CL_DEVICE_NAME>()); // device name
    vendor = trim(cl_device.getInfo<CL_DEVICE_VENDOR>()); // device vendor
    driver_version = trim(cl_device.getInfo<CL_DRIVER_VERSION>()); // device driver version
    opencl_c_version = cl_device.getInfo<CL_DEVICE_OPENCL_C_VERSION>().substr(9, 3);
    memory = (uint)(cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>()/1048576ull); // global memory in MB
    global_cache = (uint)(cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_CACHE_SIZE>()/1024ull); // global cache in KB
    local_cache = (uint)(cl_device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>()/1024ull); // local cache in KB
    max_global_buffer = (uint)(min(cl_device.getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>()/1048576ull, (ulong)memory)); // maximum global buffer size in MB
    max_constant_buffer = (uint)(cl_device.getInfo<CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE>()/1024ull); // maximum constant buffer size in KB
    compute_units = (uint)cl_device.getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>(); // compute units (CUs) can contain multiple cores depending on the microarchitecture
    clock_frequency = (uint)cl_device.getInfo<CL_DEVICE_MAX_CLOCK_FREQUENCY>(); // in MHz
    is_fp64_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE>()*(uint)contains(cl_device.getInfo<CL_DEVICE_EXTENSIONS>(), "cl_khr_fp64");
    if(is_fp64_capable==0) // also check amd flags:
      is_fp64_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE>()*(uint)contains(cl_device.getInfo<CL_DEVICE_EXTENSIONS>(), "cl_amd_fp64");
    is_fp32_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT>();
    is_fp16_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF>()*(uint)contains(cl_device.getInfo<CL_DEVICE_EXTENSIONS>(), "cl_khr_fp16");
    is_int64_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG>();
    is_int32_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_INT>();
    is_int16_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT>();
    is_int8_capable = (uint)cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR>();
    is_cpu = cl_device.getInfo<CL_DEVICE_TYPE>()==CL_DEVICE_TYPE_CPU;
    is_gpu = cl_device.getInfo<CL_DEVICE_TYPE>()==CL_DEVICE_TYPE_GPU;
    uses_ram = is_cpu||(bool)cl_device.getInfo<CL_DEVICE_HOST_UNIFIED_MEMORY>(); // CPUs or iGPUs
    const int vendor_id = (int)cl_device.getInfo<CL_DEVICE_VENDOR_ID>(); // AMD=0x1002, Intel=0x8086, Nvidia=0x10DE, Apple=0x1027F00
    uint ipc = is_gpu ? 2u : 32u; // IPC (instructions per cycle) is 2 for most GPUs and 32 for most modern CPUs
    float cores_per_cu = 1.0f;
#if !defined(__APPLE__) // macOS only supports OpenCL 1.2, OpenCL extensions are missing before OpenCL 3.0
    uint max_opencl_c_version = 0u; // device OpenCL C version; cl_device.getInfo<CL_DEVICE_OPENCL_C_VERSION>().substr(9, 3) is unreliable as it will report 1.2 if 3.0 is available but not 2.X
#if !defined(_WIN32)
    for(auto& v : cl_device.getInfo<CL_DEVICE_OPENCL_C_ALL_VERSIONS>()) max_opencl_c_version = max(max_opencl_c_version, 10u*(uint)CL_VERSION_MAJOR(v.version)+CL_VERSION_MINOR(v.version));
#endif
    if(max_opencl_c_version>=10u) opencl_c_version = to_string(max_opencl_c_version/10u)+"."+to_string(max_opencl_c_version%10u);
    is_dp4a_capable = (uint)contains(cl_device.getInfo<CL_DEVICE_EXTENSIONS>(), "cl_khr_integer_dot_product");
    int dp4a_error = 0;
    is_dp4a_capable = is_dp4a_capable&&(uint)(cl_device.getInfo<CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR>(&dp4a_error)==3);
    is_dp4a_capable = is_dp4a_capable&&dp4a_error==0;
    const auto idpap = cl_device.getInfo<CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR>(&dp4a_error);
    const cl_bool* idpap_bits = (cl_bool*)&idpap; // on some unsupported devices, values are random, so only claim is_dp4a_capable if all bits are set correctly
    is_dp4a_capable = is_dp4a_capable&&dp4a_error==0&&idpap_bits[0]==1&&idpap_bits[1]==1&&idpap_bits[2]==1&&idpap_bits[3]==1&&idpap_bits[4]==1&&idpap_bits[5]==1;
    if(vendor_id==0x1002) { // AMD GPU/CPU
      const bool is_full_profile = trim(cl_device.getInfo<CL_DEVICE_PROFILE>())=="FULL_PROFILE"; // rusticl reports "EMBEDDED_PROFILE"
      const bool amd_dual_cu = is_gpu&&is_full_profile&&contains_any(to_lower(name), {"gfx10", "gfx11", "gfx12"}); // identify RDNA/RDNA2/RDNA3/RDNA4 GPUs where dual CUs are reported
      const bool amd_ipc_4 = is_gpu&&contains_any(to_lower(name), {"gfx11", "gfx12", "gfx942", "gfx950"}); // identify RDNA3/RDNA4 GPUs (can dual-issue float2) and CDNA3/CDNA4 GPUs (ipc=4 for scalar float)
      if(amd_dual_cu) compute_units *= 2u; // some AMD GPUs wrongly report the number of dual CUs as the number of CUs
      if(amd_ipc_4) ipc = 4u; // some AMD GPUs support dual-issuging of float2 vector type, or have ipc=4 for scalar float
      cores_per_cu = is_gpu ? 64.0f : 0.5f; // 64 cores/CU (GPUs), 1/2 core/CU (CPUs)
      const string amd_device_name = trim(cl_device.getInfo<CL_DEVICE_BOARD_NAME_AMD>());
      if(is_gpu&&length(amd_device_name)>0u) name = amd_device_name; // for AMD GPUs, CL_DEVICE_NAME wrongly outputs chip codename, and CL_DEVICE_BOARD_NAME_AMD outputs actual device name
    } else if(vendor_id==0x8086) { // Intel GPU/CPU
      const uint intel_device_ip_version = (uint)cl_device.getInfo<CL_DEVICE_IP_VERSION_INTEL>()&0xFFFFC03Fu; // bits 22-31: major, bits 14-21: minor, bits 0-5: revision, https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_gpu/src/runtime/ocl/ocl_device.cpp#L150-L158
      intel_compute_capability = 100000u*(intel_device_ip_version>>22)+100u*((intel_device_ip_version>>14)&0xFFu)+(intel_device_ip_version&0x3Fu); // for example 2000100 means compute capability 20.001.00, https://github.com/intel/compute-runtime/blob/master/third_party/aot_config_headers/platforms.h
      const bool intel_16_cores_per_cu = (intel_compute_capability>=1206000u&&intel_compute_capability<1207000u)||(intel_compute_capability>=2000000u); // (PVC/Xe2/Xe3)
      cores_per_cu = is_gpu ? (intel_16_cores_per_cu ? 16.0f : 8.0f) : 0.5f; // Intel GPUs have 16 cores/CU (PVC/Xe2/Xe3) or 8 cores/CU (Xe1), Intel CPUs (with HT) have 1/2 core/CU
      if(is_gpu&&!uses_ram) { // fix wrong global memory capacity reporting for Intel dGPUs
#if defined(_WIN32)
        memory = (uint)((cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>()*50ull/49ull)/1048576ull); // 98% on Windows https://github.com/intel/compute-runtime/blob/master/shared/source/os_interface/windows/wddm_memory_manager.cpp#L953
#elif defined(__linux__)
        memory = (uint)((cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>()*20ull/19ull)/1048576ull); // 95% on Linux   https://github.com/intel/compute-runtime/blob/master/shared/source/os_interface/linux/drm_memory_manager.cpp#L1547
#endif // Linux
      }
      patch_intel_gpu_above_4gb = patch_intel_gpu_above_4gb||(is_gpu&&memory>4096u); // enable memory allocations greater than 4GB for Intel GPUs with >4GB VRAM
      if(is_cpu) is_dp4a_capable = 0u; // native dp4a in Intel CPU Runtime for OpenCL is slower than emulated dp4a
    } else if(vendor_id==0x10DE||vendor_id==0x13B5) { // Nvidia GPU/CPU
      if(is_gpu) nvidia_compute_capability = 10u*(uint)cl_device.getInfo<CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV>()+(uint)cl_device.getInfo<CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV>();
      const bool nvidia__32_cores_per_cu = (nvidia_compute_capability <30u); // identify Fermi GPUs
      const bool nvidia_192_cores_per_cu = (nvidia_compute_capability>=30u&&nvidia_compute_capability< 50u); // identify Kepler GPUs
      const bool nvidia__64_cores_per_cu = (nvidia_compute_capability>=70u&&nvidia_compute_capability<=80u)||nvidia_compute_capability==60u; // identify Volta, Turing, P100, A100, A30
      cores_per_cu = is_gpu ? (nvidia__32_cores_per_cu ? 32.0f : nvidia_192_cores_per_cu ? 192.0f : nvidia__64_cores_per_cu ? 64.0f : 128.0f) : 1.0f; // 32 (Fermi), 192 (Kepler), 64 (Volta, Turing, P100, A100, A30), 128 (Maxwell, Pascal, Ampere, Hopper, Ada, Blackwell) or 1 (CPUs)
      patch_nvidia_fp16 = patch_nvidia_fp16||(nvidia_compute_capability>=60&&atof(driver_version.substr(0, 6).c_str())>=520.00); // enable for all Nvidia Pascal or newer GPUs with driver>=520.00
      if(patch_nvidia_fp16) is_fp16_capable = 2u;
      is_dp4a_capable = (uint)(nvidia_compute_capability>=61u); // Nvidia GPUs with nvidia_compute_capability>=61 don't report dp4a support through cl_khr_integer_dot_product extension, but support it via inline PTX assembly
    } else
#endif // Windows / Linux / Android
      if(vendor_id==0x1027F00) { // Apple iGPU
        cores_per_cu = 128.0f; // Apple ARM GPUs usually have 128 cores/CU
      } else if(vendor_id==0x1022||vendor_id==0x10006||vendor_id==0x6C636F70) { // x86 CPUs with PoCL runtime
        cores_per_cu = 0.5f; // CPUs typically have 1/2 cores/CU due to SMT/hyperthreading
      } else if(contains(to_lower(vendor), "arm")) { // ARM
        cores_per_cu = is_gpu ? 8.0f : 1.0f; // ARM GPUs usually have 8 cores/CU, ARM CPUs have 1 core/CU
        uses_ram = false; // CL_MEM_USE_HOST_PTR is broken on ARM iGPUs, so disable zero-copy there
        patch_legacy_gpu_fma = true; // enable for all ARM GPUs
      }
    cores = to_uint((float)compute_units*cores_per_cu); // for CPUs, compute_units is the number of threads (twice the number of cores with hyperthreading)
    tflops = 1E-6f*(float)cores*(float)ipc*(float)clock_frequency; // estimated device floating point performance in TeraFLOPs/s
  }
  // dummy constructor
  inline Device_Info(const int dummy) {
    this->id = -1;
    name = trim("NULL device"); // device name
    vendor = trim("Nobody");
    opencl_c_version = "0.0";
    memory = 0;
    is_cpu = false;
    is_gpu = false,
      cores =0;
    tflops = 0.0;
  }
  inline Device_Info() {}; // default constructor
};

string get_opencl_c_code(); // implemented in kernel.hpp
inline void print_device_info(const Device_Info& d) { // print OpenCL device info
#if defined(_WIN32)
  const string os = "Windows";
#elif defined(__linux__)
  const string os = "Linux";
#elif defined(__APPLE__)
  const string os = "macOS";
#else // unknown operating system
  const string os = "unknown operating system";
#endif // operating system
  println("\r|----------------.------------------------------------------------------------|");
  println("| Device ID      | "+alignl(58, to_string(d.id)                             )+" |");
  println("| Device Name    | "+alignl(58, d.name                                      )+" |");
  println("| Device Vendor  | "+alignl(58, d.vendor                                    )+" |");
  println("| Device Driver  | "+alignl(58, d.driver_version+" ("+os+")"                )+" |");
  println("| OpenCL Version | "+alignl(58, "OpenCL C "+d.opencl_c_version              )+" |");
  println("| Compute Units  | "+alignl(58, to_string(d.compute_units)+" at "+to_string(d.clock_frequency)+" MHz ("+to_string(d.cores)+" cores, "+to_string(d.tflops, 3)+" TFLOPs/s)")+" |");
  println("| Memory, Cache  | "+alignl(58, to_string(d.memory)+" MB "+(d.uses_ram ? "" : "V")+"RAM, "+to_string(d.global_cache)+" KB global / "+to_string(d.local_cache)+" KB local")+" |");
  println("| Buffer Limits  | "+alignl(58, to_string(d.max_global_buffer)+" MB global, "+to_string(d.max_constant_buffer)+" KB constant")+" |");
  println("| Double Width   | "+alignl(58, to_string(d.cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE>()))+" |");
  println("| Device Extens.                                                              |");
  print_info(to_string(d.cl_device.getInfo<CL_DEVICE_EXTENSIONS>()));
  println("| FP64 capable   | "+alignl(58, to_string(d.is_fp64_capable))+" |");
  println("|----------------'------------------------------------------------------------|");
}
inline vector<Device_Info> get_devices(const bool print_info=true) { // returns a vector of all available OpenCL devices
  set_environment_variable((char*)"GPU_SINGLE_ALLOC_PERCENT=100"); // fix maximum buffer allocation size limit for AMD GPUs
  set_environment_variable((char*)"CL_CONFIG_CPU_FORCE_MAX_MEM_ALLOC_SIZE=17179869183GB"); // fix maximum buffer allocation size limit in Intel CPU Runtime for OpenCL, 2^34-1 is max non-overflowing value
  vector<Device_Info> devices; // get all devices of all platforms
  vector<cl::Platform> cl_platforms; // get all platforms (drivers)
  cl::Platform::get(&cl_platforms);
  uint id = 0u;
  for(uint i=0u; i<(uint)cl_platforms.size(); i++) {
    vector<cl::Device> cl_devices;
    cl_platforms[i].getDevices(CL_DEVICE_TYPE_ALL, &cl_devices);
    //cl::Context cl_context(cl_devices); // same cl::Context for all devices (allocates extra VRAM on all other unused Nvidia GPUs)
    for(uint j=0u; j<(uint)cl_devices.size(); j++) {
#ifdef __APPLE__
      // From macOS 11 Big Sur (Darwin Kernel Major >= 20) OpenCL delivers on Intel CPU
      // only CVMS pointer binaries that cannot be loaded across processes.
      if (cl_devices[j].getInfo<CL_DEVICE_TYPE>() == CL_DEVICE_TYPE_CPU) {
        struct utsname sysinfo;
        if (uname(&sysinfo) == 0) {
          int darwin_major = std::atoi(sysinfo.release);
          if (darwin_major >= 20) { // Darwin 20 = macOS 11.0 Big Sur
            continue;               // skip this
          }
        }
      }
#endif	    
      cl::Context cl_context(cl_devices[j]); // separate cl::Context for each device
      Device_Info info(cl_devices[j], cl_context, id++);
      info.platform_idx = (int)i; // real platform driver index
      info.device_idx = (int)j;   // real device driver index
      devices.push_back(info);      
    }
  }
  if((uint)cl_platforms.size()==0u||(uint)devices.size()==0u) {
    print_message("No OpenCL devices are available. Please install the drivers for your GPU(s) and/or the CPU Runtime for OpenCL. Instructions:", "Error", 12);
    print(driver_installation_instructions);
#ifdef _WIN32
    wait();
#endif // Windows
    return devices;
  }
  if(print_info) {
    println("\r|----------------.------------------------------------------------------------|");
    for(uint i=0u; i<(uint)devices.size(); i++) println("| Device ID "+alignr(4u, i)+" | "+alignl(58u, devices[i].name)+" |");
    println("|----------------'------------------------------------------------------------|");
  }
  return devices;
}
inline Device_Info select_device_with_most_flops(const vector<Device_Info>& devices=get_devices()) { // returns device with best floating-point performance
  float best_value = 0.0f;
  uint best_i = 0u;
  if(devices.size()>0){
    for(uint i=0u; i<(uint)devices.size(); i++) { // find device with highest (estimated) floating point performance
      if(devices[i].tflops>best_value) {
        best_value = devices[i].tflops;
        best_i = i;
      }
    }
    return devices[best_i];
  } else {
    return Device_Info(-1);
  }
}
inline Device_Info select_device_with_most_memory(const vector<Device_Info>& devices=get_devices()) { // returns device with largest memory capacity
  uint best_value = 0u;
  uint best_i = 0u;
  if(devices.size()>0){
    for(uint i=0u; i<(uint)devices.size(); i++) { // find device with most memory
      if(devices[i].memory>best_value) {
        best_value = devices[i].memory;
        best_i = i;
      }
    }
    return devices[best_i];
  } else {
    return Device_Info(-1);
  }
}
inline Device_Info select_device_with_id(const uint id, const vector<Device_Info>& devices=get_devices()) { // returns device with specified ID
  if(devices.size()>0){
    if(id<(uint)devices.size() && id>=0) {
      return devices[id];
    } else {
      print_warning("Your selected Device ID ("+to_string(id)+") is wrong.");
      return devices[0]; // is never executed, just to avoid compiler warnings
    }
  } else {
    return Device_Info(-1);

  }
}

/**
 * @ingroup cpp_api
 * @brief Manages an active OpenCL device, command queue, and compiled program.
 *
 * Passed as pointer `device` (dereferenced as `*device`) into every Rcpp interface function.
 */
class Device {
private:
  cl::Program cl_program;         ///< Compiled OpenCL program object for the active kernel.
  cl::CommandQueue cl_queue;      ///< Command queue used to enqueue buffers and kernels.
  bool exists_ = false;           ///< `true` once the device context and queue are bound.
  string c_code;                  ///< Injected OpenCL C helper/math library source code.
  string kernel_code;             ///< Raw OpenCL C kernel source code loaded from file or string.
  string compiled_code;           ///< Full concatenated source (capabilities + math lib + kernel).
  string kernel_file;             ///< Full path to the active `.cl` kernel source file.
  string kernel_name;             ///< Filename or identifier of the loaded kernel (`"STDIN"` for inline strings).
  string kernel_path;             ///< Base directory containing `.cl` kernel files.
  string binary_cache_path;       ///< Target path for the cached `.bin` artifact under `.cl_cache/`.
  int platform_idx = 0;           ///< Zero-based OpenCL platform index passed to `ocl_compiler`.
  int device_idx = 0;             ///< Zero-based device index within the platform passed to `ocl_compiler`.
  string compiler_path;           ///< Directory containing the standalone `ocl_compiler` binary.
  string compiler_binary;         ///< Executable name (`"ocl_compiler"` on Unix, `"ocl_compiler.exe"` on Windows).
  string math_library_path;       ///< Path to the injected math library file (e.g. `libkernel.cl` or concatenated bundle).
  bool kernel_loaded = false;     ///< `true` if kernel source code has been loaded into memory.
  bool kernel_compiled = false;   ///< `true` if the OpenCL program binary is built and ready to execute.
  string build_options_ = "";     ///< Extra OpenCL compiler flags (e.g. `"-D USE_FAST_RNG"`).


    inline string enable_device_capabilities() const { 
      cl::Platform plat(info.cl_device.getInfo<CL_DEVICE_PLATFORM>());
      std::string platform_name = plat.getInfo<CL_PLATFORM_NAME>();
      
      bool is_amd = (platform_name.find("AMD") != std::string::npos) || 
                    (platform_name.find("Advanced Micro Devices") != std::string::npos);

      std::string header = 
      string(info.patch_nvidia_fp16         ? "\n #define cl_khr_fp16"                : "")+ 
      string(info.is_fp64_capable           ? "\n typedef double real;"                : "\n typedef float real;")+ 
      string(info.is_fp64_capable           ? "\n typedef double2 real2;"                : "\n typedef float2 real2;")+
      string(info.is_fp64_capable           ? "\n typedef double3 real3;"                : "\n typedef float3 real3;")+
      string(info.is_fp64_capable           ? "\n typedef double4 real4;"                : "\n typedef float4 real4;")+
      string(info.is_fp64_capable           ? "\n typedef double8 real8;"                : "\n typedef float8 real8;")+
      string(info.patch_legacy_gpu_fma      ? "\n #define fma(a, b, c) ((a)*(b)+(c))" : "")+ 
      string(info.intel_compute_capability  ? "\n #define cl_intel_compute_capability "+to_string(info.intel_compute_capability) : "")+ 
      string(info.nvidia_compute_capability ? "\n #define cl_nv_compute_capability "+to_string(info.nvidia_compute_capability) : "")+ 
      string(info.is_dp4a_capable==0u       ? "\n #undef __opencl_c_integer_dot_product_input_4x8bit\n #undef __opencl_c_integer_dot_product_input_4x8bit_packed" : "")+ 
      "\n #define cl_workgroup_size "+to_string(WORKGROUP_SIZE)+"u";

      // pure explicit macro setup for amd
      if (is_amd) {
          if (info.is_fp64_capable) {
            header += "\n";
          }
          // We don't inject pragmas for AMD! All extensions are omitted.
      } else {
          // ===================================================================
          // STANDARD PATH FOR NVIDIA / INTEL (Uses the classic extensions)
          // ===================================================================
          if (info.is_fp64_capable) {
              header += "\n #ifdef cl_khr_fp64";
              header += "\n #pragma OPENCL EXTENSION cl_khr_fp64 : enable";
              header += "\n #endif";
          }
          header += "\n #ifdef cl_khr_fp16";
          header += "\n #pragma OPENCL EXTENSION cl_khr_fp16 : enable";
          header += "\n #endif";
          header += "\n #ifdef cl_khr_int64_base_atomics";
          header += "\n #pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable";
          header += "\n #endif";
      }

      header += "\n";
      return header;
  }

public:
  /** @brief Returns `true` if the OpenCL device context and queue are initialized. */
  inline bool exists() const { return this->exists_; }
  inline void exists(bool state) { this->exists_ = state; }
  /** @brief Returns the global OpenCL device index (`0`-based). */
  inline int device_index() const { return this->info.id; }
  inline void device_index(int id) { this->info.id = id; }
  /** @brief Returns the device index within its OpenCL platform. */
  inline int device_id() const { return this->device_idx; }
  inline void device_id(int id) { this->device_idx = id; }
  /** @brief Returns the OpenCL platform index. */
  inline int platform_id() const { return this->platform_idx; }
  inline void platform_id(int id) { this->platform_idx = id; }

  // the native hardware initializer (Uses Placement New)
  inline void initialize_hardware(const Device_Info& info) {
    // 1. If the device was already active, we call the destructor,
    // to cleanly release old context and queue resources from the previous map.
    if (this->exists()) {
      this->~Device();
    }

    // 2. We carry your large, original constructor
    // exactly at the memory address of "this" (the global singleton)!
    new (this) Device(info);

    // 3. Safely reset cache flags for the new device
    this->kernel_compiled = false;
    this->c_code = "";
  }
  Device_Info info;
  /** @brief Constructs an active `Device` from a discovered `Device_Info` descriptor. */
  inline Device(const Device_Info& info, const string& opencl_c_code=get_opencl_c_code()) {
    auto t_start = std::chrono::high_resolution_clock::now();
    
    print_device_info(info);
    this->info = info;
    this->c_code = "";
#ifdef _WIN32
    // Forces the NVIDIA driver to be strictly synchronous on Windows in the R thread
    // In-order behavior, making asynchronous kernel lock physically impossible!
    cl_int err = CL_SUCCESS;
    cl_command_queue_properties properties = CL_QUEUE_PROFILING_ENABLE;
    this->cl_queue = cl::CommandQueue(info.cl_context, info.cl_device,properties, &err ); // queue to push commands for the device
    // Optional security check (if desired)
    if (err != CL_SUCCESS) {
      print_error("Error creating synchronous CommandQueue on Windows: " + to_string((int)err));
    }
#else
    // Linux and macOS continue to use the standard behavior
    this->cl_queue = cl::CommandQueue(info.cl_context, info.cl_device); // queue to push commands for the device
#endif
    this->platform_idx = info.platform_idx;
    this->device_idx = info.device_idx;
    this->compiler_path = "./";
    this->math_library_path = "";

#ifdef _WIN32
    this->compiler_binary = "ocl_compiler.exe";
#else
    this->compiler_binary = "ocl_compiler"; 
#endif
    this->exists(true);
  }

  /** @brief Wraps pre-created raw C OpenCL handles (`cl_context`, `cl_device_id`, `cl_command_queue`) without retaining them. */
  inline Device(cl_context ext_context, cl_device_id ext_device, cl_command_queue ext_queue, int idx = 0, int p_idx = 0, int d_idx = 0) {
    auto t_start = std::chrono::high_resolution_clock::now();

    this->exists_ = true;
    this->c_code = "";
    this->kernel_compiled = false;
    this->device_index(idx);
    this->platform_idx = p_idx;
    this->device_idx = d_idx;
    this->compiler_path = "./";
    this->math_library_path = "";

#ifdef _WIN32
    this->compiler_binary = "ocl_compiler.exe";
#else
    this->compiler_binary = "ocl_compiler"; 
#endif

    auto t_base = std::chrono::high_resolution_clock::now();
    double d_base = std::chrono::duration<double>(t_base - t_start).count();
    
    // empty pipes before critical driver wrapping
#ifdef OPENCLEAR_R_BUILD
    // CRAN-compliant flushing of the R output buffer
    Rcpp::Rcout << std::flush;
    Rcpp::Rcerr << std::flush;
#else
    // The original Windows/Standalone path remains untouched
    #if defined(_WIN32)
        std::cout << std::flush; std::cerr << std::flush;
        fflush(stdout); fflush(stderr);
    #endif
#endif
    //  ONLY WRAP IF A CUE HAS ACTUALLY BEEN PASSED:
    if (ext_queue != NULL) {
#ifdef _WIN32
    this->cl_queue = cl::CommandQueue(ext_queue, false);
#else
    this->cl_queue = cl::CommandQueue(ext_queue, true);
#endif
    } else {
        // If NULL was passed, we initialize an empty, silent object,
        // so that the member variable remains cleanly defined in RAM!
        this->cl_queue = cl::CommandQueue(); 
    }
    auto t_queue = std::chrono::high_resolution_clock::now();
    double d_queue = std::chrono::duration<double>(t_queue - t_base).count();
    double g_queue = std::chrono::duration<double>(t_queue - t_start).count();

    // THE NVIDIA LINUX FIX: We explicitly wrap the raw handles with 'false' (do not retain)!
    // This makes the subsequent copying to the class member absolutely crash-proof.
    this->info.cl_context = cl::Context(ext_context, false);
    this->info.cl_device  = cl::Device(ext_device, false);

    // FIXME:
try {
        this->info.name   = trim(this->info.cl_device.getInfo<CL_DEVICE_NAME>());
        this->info.vendor = trim(this->info.cl_device.getInfo<CL_DEVICE_VENDOR>());
        this->info.driver_version = trim(this->info.cl_device.getInfo<CL_DRIVER_VERSION>());
        
        // Read out the exact FP64 switch (prevents the Iris Xe JIT crash!)
        std::string ext = this->info.cl_device.getInfo<CL_DEVICE_EXTENSIONS>();
        this->info.is_fp64_capable = (uint)this->info.cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE>() * 
                                     (uint)(contains(ext, "cl_khr_fp64") || contains(ext, "cl_amd_fp64"));
        
        this->info.opencl_c_version = this->info.cl_device.getInfo<CL_DEVICE_OPENCL_C_VERSION>().substr(9, 3);
        this->info.memory           = (uint)(this->info.cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>() / 1048576ull);
        this->info.compute_units    = (uint)this->info.cl_device.getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>();
        this->info.clock_frequency  = (uint)this->info.cl_device.getInfo<CL_DEVICE_MAX_CLOCK_FREQUENCY>();
        this->info.is_cpu           = this->info.cl_device.getInfo<CL_DEVICE_TYPE>() == CL_DEVICE_TYPE_CPU;
        this->info.is_gpu           = this->info.cl_device.getInfo<CL_DEVICE_TYPE>() == CL_DEVICE_TYPE_GPU;
        this->info.uses_ram         = this->info.is_cpu || (bool)this->info.cl_device.getInfo<CL_DEVICE_HOST_UNIFIED_MEMORY>();
    } 
    catch (...) {    this->info.opencl_c_version = "3.0";
      this->info.patch_intel_gpu_above_4gb = false;
      this->info.name = "OpenCLeaR Shared Accelerator";
      this->info.vendor = "Generic OpenCL Driver";
      this->info.memory = 4096u;
      this->info.compute_units = 16u;
      this->info.clock_frequency = 1000u;
      this->info.is_fp64_capable = true;
    }
    // =========================================================================
    //  ORIGINAL CORES/TFLOPs LOGIC (ADAPTED FOR WINDOWS BRIDGE)
    // =========================================================================
    {
        cl_uint vendor_id = 0;
        try { this->info.cl_device.getInfo(CL_DEVICE_VENDOR_ID, &vendor_id); } catch(...) {}
        
        float cores_per_cu = 1.0f;
        uint ipc = 2u; // Standard Instruction Per Clock Fallback
        
        // Local copies for modifications from the original heuristic
        uint compute_units = this->info.compute_units;
        std::string name = this->info.name;
        std::string vendor = this->info.vendor;
        std::string driver_version = this->info.driver_version;
        bool is_gpu = this->info.is_gpu;
        bool is_cpu = this->info.is_cpu;
        bool uses_ram = this->info.uses_ram;

        if(vendor_id == 0x1002) { // AMD GPU/CPU
            const bool is_full_profile = trim(this->info.cl_device.getInfo<CL_DEVICE_PROFILE>()) == "FULL_PROFILE";
            const bool amd_dual_cu = is_gpu && is_full_profile && contains_any(to_lower(name), {"gfx10", "gfx11", "gfx12"});
            const bool amd_ipc_4 = is_gpu && contains_any(to_lower(name), {"gfx11", "gfx12", "gfx942", "gfx950"});
            if(amd_dual_cu) compute_units *= 2u;
            if(amd_ipc_4) ipc = 4u;
            cores_per_cu = is_gpu ? 64.0f : 0.5f;
            
            // Query AMD board name if extension is available
            std::string amd_device_name;
            try {
              char board_name[256] = {0};
              if (this->info.cl_device.getInfo(0x4038, &board_name) == CL_SUCCESS) {
                amd_device_name = trim(std::string(board_name));
              }
            } catch(...) {} // 0x4038 = CL_DEVICE_BOARD_NAME_AMD
              if(is_gpu && amd_device_name.length() > 0u) this->info.name = amd_device_name;
        } 
        else if(vendor_id == 0x8086) { // Intel GPU/CPU
            cl_uint intel_device_ip_version = 0;
            try { this->info.cl_device.getInfo(0x425B, &intel_device_ip_version); } catch(...) {} // 0x425B = CL_DEVICE_IP_VERSION_INTEL
            uint intel_device_ip_version_clean = (uint)intel_device_ip_version & 0xFFFFC03Fu;
            uint intel_compute_capability = 100000u * (intel_device_ip_version_clean >> 22) + 100u * ((intel_device_ip_version_clean >> 14) & 0xFFu) + (intel_device_ip_version_clean & 0x3Fu);
            const bool intel_16_cores_per_cu = (intel_compute_capability >= 1206000u && intel_compute_capability < 1207000u) || (intel_compute_capability >= 2000000u);
            cores_per_cu = is_gpu ? (intel_16_cores_per_cu ? 16.0f : 8.0f) : 0.5f;
            
            if(is_gpu && !uses_ram) {
                this->info.memory = (uint)((this->info.cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>() * 50ull / 49ull) / 1048576ull);
            }
        } 
        else if(vendor_id == 0x10DE || vendor_id == 0x13B5) { // Nvidia GPU/CPU
            uint nvidia_compute_capability = 0;
            if(is_gpu) {
                cl_uint major = 0, minor = 0;
                try { this->info.cl_device.getInfo(0x400c, &major); } catch(...) {} // CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV
                try { this->info.cl_device.getInfo(0x400d, &minor); } catch(...) {} // CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV
                nvidia_compute_capability = 10u * (uint)major + (uint)minor;
            }
            const bool nvidia__32_cores_per_cu = (nvidia_compute_capability < 30u);
            const bool nvidia_192_cores_per_cu = (nvidia_compute_capability >= 30u && nvidia_compute_capability < 50u);
            const bool nvidia__64_cores_per_cu = (nvidia_compute_capability >= 70u && nvidia_compute_capability <= 80u) || nvidia_compute_capability == 60u;
            cores_per_cu = is_gpu ? (nvidia__32_cores_per_cu ? 32.0f : nvidia_192_cores_per_cu ? 192.0f : nvidia__64_cores_per_cu ? 64.0f : 128.0f) : 1.0f;
        } 
        else if(vendor_id == 0x1027F00) { // Apple iGPU
            cores_per_cu = 128.0f;
        } 
        else if(vendor_id == 0x1022 || vendor_id == 0x10006 || vendor_id == 0x6C636F70) { // x86 CPUs with PoCL
            cores_per_cu = 0.5f;
        } 
        else if(contains(to_lower(vendor), "arm")) { // ARM
            cores_per_cu = is_gpu ? 8.0f : 1.0f;
        }

        // 🛡️ INTEL CPU DRIVER FIX
        // If the Intel CPU driver returns 0 MHz, we switch to a stable standard clock,
        // so that the TFLOPs calculation does not result in 0.
        uint clock_freq = this->info.clock_frequency;
        if (clock_freq == 0u && is_cpu) {
            clock_freq = 3000u; // 3.0 GHz Heuristik-Fallback für Berechnungen
        }

        this->info.cores = (uint)((float)compute_units * cores_per_cu);
        this->info.tflops = 1E-6f * (float)this->info.cores * (float)ipc * (float)clock_freq;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double d_info = std::chrono::duration<double>(t_end - t_queue).count();
    double g_end = std::chrono::duration<double>(t_end - t_start).count();
  }
  // In-place update without copy destructor hell!
  inline void update_from_handles(cl_context ext_context, cl_device_id ext_device, cl_command_queue ext_queue = NULL, int idx = 0, int p_idx = 0, int d_idx = 0) {
    this->exists(true);
    this->c_code = "";
    this->kernel_compiled = false;
    this->device_index(idx);
    this->platform_idx = p_idx;
    this->device_idx = d_idx;

#ifdef _WIN32
    this->compiler_binary = "ocl_compiler.exe";
#else
    this->compiler_binary = "ocl_compiler"; 
#endif

    // Assignment of core wrappers (NVIDIA securely packaged)
    this->info.cl_context = cl::Context(ext_context, false); 
    this->info.cl_device  = cl::Device(ext_device, false);

    // Integrate queue protection wall
    if (ext_queue != NULL && ext_queue != 0) {
#ifdef _WIN32
        this->cl_queue = cl::CommandQueue(ext_queue, false);
#else
        this->cl_queue = cl::CommandQueue(ext_queue, true);
#endif
    } else {
        this->cl_queue = cl::CommandQueue(); 
    }

    try {
        this->info.name   = trim(this->info.cl_device.getInfo<CL_DEVICE_NAME>());
        this->info.vendor = trim(this->info.cl_device.getInfo<CL_DEVICE_VENDOR>());
        this->info.driver_version = trim(this->info.cl_device.getInfo<CL_DRIVER_VERSION>());
        
        // Exakte FP64-Weiche auslesen (Verhindert den Iris Xe JIT-Crash!)
        std::string ext = this->info.cl_device.getInfo<CL_DEVICE_EXTENSIONS>();
        this->info.is_fp64_capable = (uint)this->info.cl_device.getInfo<CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE>() * 
                                     (uint)(contains(ext, "cl_khr_fp64") || contains(ext, "cl_amd_fp64"));
        
        this->info.opencl_c_version = this->info.cl_device.getInfo<CL_DEVICE_OPENCL_C_VERSION>().substr(9, 3);
        this->info.memory           = (uint)(this->info.cl_device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>() / 1048576ull);
        this->info.compute_units    = (uint)this->info.cl_device.getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>();
        this->info.clock_frequency  = (uint)this->info.cl_device.getInfo<CL_DEVICE_MAX_CLOCK_FREQUENCY>();
        this->info.is_cpu           = this->info.cl_device.getInfo<CL_DEVICE_TYPE>() == CL_DEVICE_TYPE_CPU;
        this->info.is_gpu           = this->info.cl_device.getInfo<CL_DEVICE_TYPE>() == CL_DEVICE_TYPE_GPU;
        this->info.uses_ram         = this->info.is_cpu || (bool)this->info.cl_device.getInfo<CL_DEVICE_HOST_UNIFIED_MEMORY>();
    } 
    catch (...) {    this->info.opencl_c_version = "3.0";
      this->info.patch_intel_gpu_above_4gb = false;
      this->info.name = "OpenCLeaR Shared Accelerator";
      this->info.vendor = "Generic OpenCL Driver";
      this->info.memory = 4096u;
      this->info.compute_units = 16u;
      this->info.clock_frequency = 1000u;
      this->info.is_fp64_capable = true;
    }
  }

  inline Device() {
    this->c_code = "";
    this->kernel_compiled = false;
  } // default constructor
  /** @brief Inserts an OpenCL command queue barrier synchronizing prior enqueued commands. */
  inline void barrier(const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { cl_queue.enqueueBarrierWithWaitList(event_waitlist, event_returned); }
  /** @brief Blocks the host thread until all queued commands on this device have completed. */
  inline void finish_queue() { cl_queue.finish(); }
  /** @brief Returns the underlying Khronos `cl::Context`. */
  inline cl::Context get_cl_context() const { return info.cl_context; }
  /** @brief Returns the compiled `cl::Program` for the active kernel. */
  inline cl::Program get_cl_program() const { return cl_program; }
  /** @brief Returns the active `cl::CommandQueue`. */
  inline cl::CommandQueue get_cl_queue() const { return cl_queue; }
  /** @brief Alias for `exists()`; returns `true` when the device is ready. */
  inline bool is_initialized() const { return exists_; }
  /** @brief Sets the injected OpenCL C helper/math library source string. */
  inline void set_c_code(const string& c_code){
    this->c_code = c_code;
  }
  /** @brief Returns the currently injected OpenCL C helper/math library source. */
  inline string get_c_code(){
    return this->c_code;
  }
  /** @brief Returns the full concatenated OpenCL C source passed to the compiler. */
  inline string get_compiled_code(){
    return this->compiled_code;
  }
  /** @brief Sets the raw OpenCL C kernel source string. */
  inline void set_kernel_code(const string& kernel_code){
    this->kernel_code = kernel_code;
  }
  /** @brief Returns the currently loaded raw OpenCL C kernel source. */
  inline string get_kernel_code(){
    return this->kernel_code;
  }
  inline void set_kernel_file(const string& kernel_file){
    this->kernel_file = kernel_file;
  }
  inline string get_kernel_file(){
    return this->kernel_file;
  }
  inline void set_kernel_path(const string& kernel_path){
    this->kernel_path = kernel_path;
  }
  inline string get_kernel_path(){
    return this->kernel_path;
  }
  inline void set_kernel_name(const string& kernel_name){
    this->kernel_name = kernel_name;
  }
  inline string get_kernel_name(){
    return this->kernel_name;
  }
  /** @brief Sets the path to the `.cl` math library injected ahead of the kernel. */
  inline void set_math_library_path(const std::string& path) {
    this->math_library_path = path;
  }

  /** @brief Returns the path of the active `.cl` math library. */
  inline std::string get_math_library_path() const {
    return this->math_library_path;
  }
  /** @brief Returns the `.cl_cache/.../*.bin` path for the current device, precision, and RNG mode. */
  inline std::string get_binary_cache_path() const {
    return this->binary_cache_path;
  }
  inline void set_compiler_path(const std::string& path) { this->compiler_path = path; }
  inline std::string get_compiler_path() const { return this->compiler_path; }

  inline void set_compiler_binary(const std::string& binary) { this->compiler_binary = binary; }
  inline std::string get_compiler_binary() const { return this->compiler_binary; }

  /** @brief Sets extra OpenCL compiler flags (e.g., `"-D USE_FAST_RNG"`). */
  inline void set_build_options(const std::string& opts) { this->build_options_ = opts; }
  inline std::string get_build_options() const { return this->build_options_; }

  /** @brief Injects OpenCL C kernel source directly from an in-memory string (`kernel_name = "STDIN"`). */
  inline void set_kernel_source(const std::string& source_code) {
    this->kernel_code = source_code;
    this->kernel_compiled = false; // Forces the next compile_kernel() to be built fresh
    this->kernel_name="STDIN";
    this->kernel_path="";
    this->kernel_loaded=true;
  }

  /** @brief Loads an OpenCL C `.cl` kernel file from `path/file` into memory. */
  inline void load_kernel(string path, string file, bool force_load = false){
    print_info("loading kernel from >"+path+"< / >"+file+"< over >"+this->kernel_name+"<\n");
    // If the path and file are absolutely identical AND we are not forced to reload -> CANCEL!
    if (!force_load && this->kernel_compiled && this->kernel_path == path && this->kernel_file == file) {
      print_warning("kernel >"+this->kernel_name+"< already loaded: " + file +"\n");
      return;
    }
    this->kernel_compiled = false; // force recompile
    string target_file = path;
    if (!target_file.empty() && target_file.back() != '/' && target_file.back() != '\\') {
      target_file += "/";
    }
    target_file += file;

    std::ifstream infile(target_file);
    bool found = infile.good();
    infile.close();


    if(found) {
      this->kernel_file = target_file;
      string kernel_source = read_file(this->kernel_file);


      this->set_kernel_code(kernel_source);
      this->kernel_name=file;
      this->kernel_path=path;
      this->kernel_loaded=true;

      print_info("successfuly loaded kernel from >"+this->kernel_path+"< / >"+this->kernel_name+"<\n");
    } else {
      print_error("kernel not found: " + target_file);
    }

  }
  /** @brief JIT-compiles the loaded kernel in-process via `cl::Program::build` with automatic PoCL fallback. */
  inline void compile_kernel(std::string opt = "", bool force_recompile = false){
    auto t_start = std::chrono::high_resolution_clock::now();

    if (!force_recompile && this->kernel_compiled) {
      print_info("skipping compile step");
      return;
    }
    cl::Program::Sources cl_source;
    if (this->c_code.empty()) {
      this->c_code = get_opencl_c_code();
    }

    compiled_code = enable_device_capabilities() + "\n" + "\n" + c_code + "\n" + kernel_code;

    if (std::getenv("OPENCLEAR_DEBUG_KERNEL")) {
        std::ofstream debug_file("debug_kernel.cl");
        debug_file << compiled_code;
        debug_file.close();
    }


    cl_source.push_back({ compiled_code.c_str(), compiled_code.length() });
    this->cl_program = cl::Program(info.cl_context, cl_source);

    auto t_prog = std::chrono::high_resolution_clock::now();

    string build_options = opt + " -cl-std=CL" + info.opencl_c_version;

    if (opt.find("-cl-opt-disable") == string::npos) {
      build_options += " -cl-finite-math-only -cl-no-signed-zeros -cl-mad-enable";
    }

    if (info.patch_intel_gpu_above_4gb && !info.is_cpu) {
      build_options += " -cl-intel-greater-than-4GB-buffer-required";
    }
#ifndef LOG
    std::string final_options = build_options + " -w";
#else
    std::string final_options = build_options;
#endif

    int error = 0;
    auto t_build_start = std::chrono::high_resolution_clock::now();

#ifdef _WIN32

    bool build_finished = false;

    //  C++20 EXPLICIT & LIGHTWEIGHT: Uses the stable pointer over 'this'
    std::thread t([this, final_options, &build_finished, &error]() {
      error = this->cl_program.build({ this->info.cl_device }, final_options.c_str());
      build_finished = true;
    });

    while (!build_finished) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    
    // Dissolves the thread in an orderly manner after it is finished
    if (t.joinable()) {
      t.join();
    }
    
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
#else
;
    // DYNAMIC FALLBACK FOR POCL DRIVER ANOMALY
    try {
      error = cl_program.build({ this->info.cl_device }, final_options.c_str());
    }
    catch (...) {
      std::string error_log = "";
      try { error_log = cl_program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(info.cl_device); } catch(...) {}

      // If pocl complains about its own CL3.0 option, we force it to an empty string!
      if (error_log.find("-cl-std=CL3.0") != std::string::npos || error_log.find("CL3.0") != std::string::npos) {
          try {
              // An empty string forces pocl to discard its internal ghost options
              error = cl_program.build({ this->info.cl_device }, "");
          } catch(...) {
              error = -11; // If it still crashes
          }
      } else {
          println("\n=================== NATIVE OPENCL BUILD LOG (CATCH) ===================\n");
          println(error_log);
          println("\n========================================================================\n\n");
          throw std::runtime_error("OpenCL Fatal Build Exception");
      }
    }
    
    // Security check after the fallback attempt
    if (error != 0) {
        throw std::runtime_error("OpenCL Fatal Build Exception after fallback compilation.");
    }
#endif


    auto t_build_end = std::chrono::high_resolution_clock::now();

    std::string hardware_log = "";
    try {
      hardware_log = cl_program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(info.cl_device);
    } catch(...) {
      hardware_log = "Couldn't read build log.";
    }

    if(error) {
      this->kernel_compiled = false;

      // We throw a cl::Error so that the catch block in the ocl_compiler catches it cleanly!
      throw std::runtime_error("OpenCL Fatal Build Exception");
    } else {
      print_info("OpenCL C code successfully compiled.");
      this->kernel_compiled = true;

    }
    println("\n=================== NATIVE OPENCL BUILD LOG (SUCCESS) ===================\n");
    println(hardware_log);
    println("\n=========================================================================\n\n");

#ifdef PTX
    write_file("bin/kernel.ptx", (char*)&cl_program.getInfo<CL_PROGRAM_BINARIES>());
#endif
  }

  /** @brief Computes the platform-, device-, precision-, and RNG-specific `.cl_cache/` binary path. */
  void initialize_binary_cache_path() {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (this->platform_idx >= (int)platforms.size()) return;
    cl::Platform platform = platforms[this->platform_idx];

    std::vector<cl::Device> devices;
    platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
    if (this->device_idx >= (int)devices.size()) return;
    cl::Device dev = devices[this->device_idx];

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

    std::string platform_name = platform.getInfo<CL_PLATFORM_NAME>();
    std::string device_name = dev.getInfo<CL_DEVICE_NAME>();

    auto clean_str = [](std::string s) {
      std::string res = "";
      for (char c : s) {
        if (std::isalnum(c)) res += std::tolower(c);
        else if (c == ' ' || c == '-' || c == '_') res += '_';
      }
      return res;
    };

    std::string base_filename = "kernel";
    if (!this->kernel_name.empty()) {
      std::string raw_file = this->kernel_name;
      size_t last_dot = raw_file.find_last_of(".");
      base_filename = (last_dot == std::string::npos) ? raw_file : raw_file.substr(0, last_dot);
    }

    std::string target_dir = "./.cl_cache/" + os_label + "/" + clean_str(platform_name) + "/" + clean_str(device_name);
#if defined(FP64_MODE) && FP64_MODE == 0
    std::string clean_basename = base_filename + "_float";
#else
    std::string clean_basename = base_filename + "_double";
#endif
    if (this->build_options_.find("USE_FAST_RNG") != std::string::npos) {
      clean_basename += "_xor";
    } else {
      clean_basename += "_mt";
    }
    this->binary_cache_path = target_dir + "/" + clean_basename + ".bin";
  }

  /** @brief Loads a precompiled device binary (`.bin`) into `cl_program` without invoking the JIT compiler. */
  inline void load_compiled_binary(const std::string& binary_path) {
    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Read file
    std::ifstream file(binary_path, std::ios::binary | std::ios::ate);
    if (!file.good()) {
      throw std::runtime_error("OpenCL Binary not found: " + binary_path);
    }

    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<unsigned char> buffer(size);
    file.read((char*)buffer.data(), size);
    file.close();

    // mathematical checksum check (simple, extremely fast byte sum)
    unsigned long long byte_sum = 0;
    for (unsigned char b : buffer) {
      byte_sum += b;
    }

    auto t1 = std::chrono::high_resolution_clock::now();

    // 2. Prepare Khronos vectors
    cl::Program::Binaries binaries = { buffer };
    cl::vector<cl::Device> devices_vec = { this->info.cl_device };
    cl::vector<cl_int> binary_statuses;
    cl_int error = 0;

    auto t2 = std::chrono::high_resolution_clock::now();

    this->cl_program = cl::Program(info.cl_context, devices_vec, binaries, &binary_statuses, &error);

    auto t3 = std::chrono::high_resolution_clock::now();

    if (error || (binary_statuses.size() > 0 && binary_statuses[0] != CL_SUCCESS)) {
      throw std::runtime_error("Error loading OpenCL binary. Code: " + std::to_string(error));
    }


    cl_program.build(devices_vec, "");

    auto t4 = std::chrono::high_resolution_clock::now();

    this->kernel_compiled = true;
#ifdef OPENCLEAR_R_BUILD
    // CRAN-compliant flushing of the R output buffer
    Rcpp::Rcout << std::flush;
    Rcpp::Rcerr << std::flush;
#else
    // The original Windows/Standalone path remains untouched
    #if defined(_WIN32)
        std::cout << std::flush; std::cerr << std::flush;
        fflush(stdout); fflush(stderr);
    #endif
#endif
  }
  
  /** @brief Exports the compiled device machine code / SPIR-V binary from `cl_program` to `binary_path`. */
  inline void export_compiled_binary(const std::string& binary_path) {
    try {

      size_t real_size = 0;
      cl_int err = clGetProgramInfo(this->cl_program(), CL_PROGRAM_BINARY_SIZES,
                                    sizeof(size_t), &real_size, NULL);

      if (err != CL_SUCCESS || real_size == 0) {
        //std::cerr << "Warning: No valid binary values ​​reported by the driver!Code: " << err << std::endl;
        return;
      }

      std::vector<unsigned char> raw_buffer(real_size);
      std::vector<unsigned char*> binaries_pointers = { raw_buffer.data() };


      err = clGetProgramInfo(this->cl_program(), CL_PROGRAM_BINARIES,
                             sizeof(unsigned char*) * binaries_pointers.size(),
                             binaries_pointers.data(), NULL);

      if (err == CL_SUCCESS) {
        std::ofstream out(binary_path, std::ios::binary | std::ios::out);
        out.write(reinterpret_cast<const char*>(raw_buffer.data()), real_size);
        out.close();
      } else {
        //std::cerr << "Error retrieving binary data. Code: " << err << std::endl;
      }
    }
    catch (const std::exception& e) {
      //std::cerr << "Exception in export_compiled_binary: " << e.what() << std::endl;
    }
  }
  /** @brief Loads a cached `.bin` if up to date, or invokes the external `ocl_compiler` CLI and loads the result. */
  inline void load_or_build_kernel() {
    std::string binary_path = this->get_binary_cache_path();
    std::string source_path = this->get_kernel_path();

    if (binary_path.empty()) {
      throw std::runtime_error("💥 Fehler: Cache-Pfad konnte im Backend nicht ermittelt werden!");
    }

    // 1. Prüfen, ob das vorkompilierte Binary überhaupt existiert
    std::ifstream check_file(binary_path, std::ios::binary);
    bool binary_exists = check_file.good();
    check_file.close();

    // 2. DER MAKE-ÄHNLICHE ZEITSTEMPEL-VERGLEICH (C++11 konform für macOS 10.12+)
    bool source_is_newer = false;
    if (binary_exists && !source_path.empty()) {
#ifdef _WIN32
      struct _stat stat_source;
      struct _stat stat_binary;
      int src_res = _stat(source_path.c_str(), &stat_source);
      int bin_res = _stat(binary_path.c_str(), &stat_binary);
#else
      struct stat stat_source;
      struct stat stat_binary;
      int src_res = stat(source_path.c_str(), &stat_source);
      int bin_res = stat(binary_path.c_str(), &stat_binary);
#endif
      // Holt die Dateistatistiken (st_mtime = Letzte Modifikationszeit)

      if (src_res == 0 && bin_res == 0) {
        if (stat_source.st_mtime > stat_binary.st_mtime) {
          source_is_newer = true;
          //std::cout << "🔄 [MAKE-REBUILD] OpenCL-Quellcode wurde veraendert! Erwische veraltetes Binary..." << std::endl << std::flush;
        }
      }
      if (!source_is_newer && !this->math_library_path.empty()) {
#ifdef _WIN32
        struct _stat stat_lib;
        int lib_res = _stat(this->math_library_path.c_str(), &stat_lib);
#else
        struct stat stat_lib;
        int lib_res = stat(this->math_library_path.c_str(), &stat_lib);
#endif
        if (lib_res == 0 && bin_res == 0 && stat_lib.st_mtime > stat_binary.st_mtime) {
          source_is_newer = true;
        }
      }      
    }

    // 🚀 INTELLIGENTE WARMSTART-WEICHE
    if (binary_exists && !source_is_newer) {
      //std::cout << "⏱️ [BACKEND] Vorkompiliertes, aktuelles Binary gefunden. Überspringe JIT..." << std::endl << std::flush;
      this->load_compiled_binary(binary_path);
    } else {
      //std::cout << "⏱️ [BACKEND] Binary fehlt oder ist veraltet. Starte Standalone-Kompilierung..." << std::endl << std::flush;
      // 🎯 SAUBERE TRENNUNG: Basis-Pfad holen und sicherstellen, dass er mit einem Slash endet
      std::string base_dir = this->kernel_path;
      if (!base_dir.empty() && base_dir.back() != '/' && base_dir.back() != '\\') {
        base_dir += "/";
      }

      // Falls kernel_name leer ist, nutzen wir einen sicheren Default
      std::string k_name = this->kernel_name.empty() ? "kernel.cl" : this->kernel_name;

      // 🎯 Hier werden Verzeichnis und Dateiname exakt zusammengeführt!
      std::string source_path = base_dir + k_name;
      std::string binary_path = this->get_binary_cache_path();
      // Ordnerstruktur für den Cache rekursiv anlegen
      std::string target_dir = binary_path.substr(0, binary_path.find_last_of("/\\"));
      native_mkdir_recursive(target_dir);
      // Plattform-sichere Compiler-Befehlskette (cmd.exe safe)
      std::string full_compiler_cmd = "";
#ifdef _WIN32
      // Wenn der Pfad unter Windows der Default "./" oder leeres Verzeichnis ist,
      // rufen wir die Exe direkt ohne Slashes auf, damit cmd.exe nicht stolpert!
      if (this->compiler_path == "./" || this->compiler_path == "." || this->compiler_path.empty()) {
        full_compiler_cmd = this->compiler_binary;
      } else {
        full_compiler_cmd = this->compiler_path;
        if (full_compiler_cmd.back() != '/' && full_compiler_cmd.back() != '\\') {
          full_compiler_cmd += "/";
        }
        full_compiler_cmd += this->compiler_binary;
      }
#else
      // Linux und macOS nutzen weiterhin die universelle Slash-Verschmelzung
      full_compiler_cmd = this->compiler_path;
      if (!full_compiler_cmd.empty() && full_compiler_cmd.back() != '/' && full_compiler_cmd.back() != '\\') {
        full_compiler_cmd += "/";
      }
      full_compiler_cmd += this->compiler_binary;
      // 🎯 ERZWINGT EXECUTE-RECHTE (0755): Repariert fliegend die R-Check Umask-Sperren!
      chmod(full_compiler_cmd.c_str(), S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH);

#endif

      // 🎯 NUTZT DIE INTERNEN MEMBER-INDIZES: Vollkommen autonom und fehlerfrei!
      std::string compiler_cmd = full_compiler_cmd +
        " -k " + this->get_kernel_path() +
        " -i " + source_path +
        " -c ./.cl_cache" +
        " -p " + std::to_string(this->platform_idx) +
        " -d " + std::to_string(this->device_idx);
      // 🎯 JETZT AKTIVIEREN: Wenn der Pfad zur Math-Library nicht leer ist, hängen wir das -l Flag an!
      if (!this->math_library_path.empty()) {
        compiler_cmd += " -l " + this->math_library_path;
      }
      if (!this->build_options_.empty()) {
          compiler_cmd += " -o \"" + this->build_options_ + "\"";
      }
      
      // =========================================================================
      // 🏎️ DET TURBO-TUNNEL: Reiche das -f Flag bitscharf an den ocl_compiler weiter!
      // =========================================================================
#if defined(FP64_MODE) && FP64_MODE == 0
      compiler_cmd += " -f"; // Zwingt den ocl_compiler via CLI in den Float-Modus!
#endif
      
      println("🔄 [BACKEND-EXEC] " + compiler_cmd);// << std::endl << std::flush;
#ifdef OPENCLEAR_R_BUILD
      Rcpp::Rcout << "🔄 [CRITICAL-DEBUG] " << compiler_cmd << "\n";
      Rcpp::Rcout << std::flush;
      #ifdef _WIN32
          R_FlushConsole(); // Zwingt R unter Windows, JETZT den Bildschirm zu aktualisieren
      #endif
#else
      std::cout << "🔄 [CRITICAL-DEBUG] " << compiler_cmd << "\n" << std::flush;
#endif
      int status = std::system(compiler_cmd.c_str());
      if (status != 0) {
        throw std::runtime_error("💥 Fehler: Der Standalone CLI-Compiler-Prozess lieferte einen Fehler-Code (" + std::to_string(status) + ")!");
      }

      //std::cout << "💾 [BACKEND] Neues Binary erfolgreich erzeugt. Lade Code..." << std::endl << std::flush;
      this->load_compiled_binary(binary_path);
      
      // 🚀 NEUE KONTROLLE: Sind wir unbeschadet zurückgekehrt?
      //std::cout << "🎉 [BACKEND-JIT] >>> ZURÜCK IM AUFRUFER! load_compiled_binary erfolgreich überlebt. <<<" << std::endl << std::flush;
      //std::cout << "🔍 [DEBUG-JIT] Status kernel_compiled: " << (this->kernel_compiled ? "TRUE" : "FALSE") << std::endl << std::flush;
#ifdef OPENCLEAR_R_BUILD
    // CRAN-konformes Leeren des R-Ausgabe-Puffers
    Rcpp::Rcout << std::flush;
    Rcpp::Rcerr << std::flush;
#else
    // Der originale Windows/Standalone-Pfad bleibt unangetastet
    #if defined(_WIN32)
        std::cout << std::flush; std::cerr << std::flush;
        fflush(stdout); fflush(stderr);
    #endif
#endif
    }
  }

};

/**
 * @ingroup cpp_api
 * @brief Paired host and OpenCL device buffer with automatic zero-copy support on unified-memory devices.
 *
 * Typically instantiated as `Memory<real>` inside Rcpp interface snippets. On CPUs and integrated
 * GPUs (`uses_ram == true`), fuses host and device allocations via `CL_MEM_USE_HOST_PTR`.
 *
 * @tparam T Element data type (e.g., `real`, `int`, `uint`).
 */
template<typename T> class Memory {
private:
  ulong N = 0ull; // buffer length
  uint d = 1u; // buffer dimensions
  bool host_buffer_exists = false;
  bool device_buffer_exists = false;
  bool external_host_buffer = false; // Memory object has been created with an externally supplied host buffer/pointer
  bool is_zero_copy = false; // if possible (device is CPU or iGPU), and if allowed by user, use zero-copy buffer: host+device buffers are fused into one
  T* host_buffer = nullptr; // host buffer
  T* host_buffer_unaligned = nullptr; // unaligned host buffer (only required for zero-copy to align host_buffer)
  cl::Buffer device_buffer; // device buffer
  Device* device = nullptr; // pointer to linked Device
  cl::CommandQueue cl_queue; // command queue
  inline void initialize_auxiliary_pointers() {
    /********/ x = s0 = host_buffer; /******/ if(d>0x4u) s4 = host_buffer+N*0x4ull; if(d>0x8u) s8 = host_buffer+N*0x8ull; if(d>0xCu) sC = host_buffer+N*0xCull;
    if(d>0x1u) y = s1 = host_buffer+N; /****/ if(d>0x5u) s5 = host_buffer+N*0x5ull; if(d>0x9u) s9 = host_buffer+N*0x9ull; if(d>0xDu) sD = host_buffer+N*0xDull;
    if(d>0x2u) z = s2 = host_buffer+N*0x2ull; if(d>0x6u) s6 = host_buffer+N*0x6ull; if(d>0xAu) sA = host_buffer+N*0xAull; if(d>0xEu) sE = host_buffer+N*0xEull;
    if(d>0x3u) w = s3 = host_buffer+N*0x3ull; if(d>0x7u) s7 = host_buffer+N*0x7ull; if(d>0xBu) sB = host_buffer+N*0xBull; if(d>0xFu) sF = host_buffer+N*0xFull;
  }
  inline void allocate_host_buffer(Device& device, const bool allocate_host, const bool allow_zero_copy) {
    if(allocate_host) {
      const ulong alignment = allow_zero_copy&&device.info.uses_ram ? 4096ull : 64ull; // host_buffer must be aligned to 4096 Bytes for CL_MEM_USE_HOST_PTR, and to 64 Bytes for optimal enqueueReadBuffer performance on modern CPUs
      const ulong padding   = allow_zero_copy&&device.info.uses_ram ?   64ull :  0ull; // for CL_MEM_USE_HOST_PTR, 64 Bytes padding is required because device_buffer capacity in this case must be a multiple of 64 Bytes
      host_buffer_unaligned = new T[N*(ulong)d+(alignment+padding)/sizeof(T)]; // over-allocate host_buffer_unaligned by (alignment+padding) Bytes
      host_buffer = (T*)((((ulong)host_buffer_unaligned+alignment-1ull)/alignment)*alignment); // align host_buffer by fine-tuning pointer to be a multiple of alignment
      initialize_auxiliary_pointers();
      host_buffer_exists = true;
    }
  }
  inline void allocate_device_buffer(Device& device, const bool allocate_device, const bool allow_zero_copy) {
    this->device = &device;
    this->cl_queue = device.get_cl_queue();
    if(allocate_device) {
#ifdef _WIN32
      // 🛡️ INTEL CPU ALLOCATION PROTECTOR
      // Zwingt die CPU-Runtime zu absolutem Stillstand, BEVOR ein neuer
      // Buffer mit veränderter Dimension im RAM verdrahtet wird.
      cl_queue.finish();
#endif
      device.info.memory_used += (uint)(capacity()/1048576ull); // track device memory usage
      if(device.info.memory_used>device.info.memory) print_error("Device \""+device.info.name+"\" does not have enough memory. Allocating another "+to_string((uint)(capacity()/1048576ull))+" MB would use a total of "+to_string(device.info.memory_used)+" MB / "+to_string(device.info.memory)+" MB.");
      int error = 0;
      is_zero_copy = allow_zero_copy&&host_buffer_exists&&device.info.uses_ram&&(!external_host_buffer||((ulong)host_buffer%4096ull==0ull&&capacity()%64ull==0ull));
      device_buffer = cl::Buffer( // if(is_zero_copy) { don't allocate extra memory on CPUs/iGPUs } else { allocate VRAM on GPUs }
                                  device.get_cl_context(),
                                  CL_MEM_READ_WRITE|((int)is_zero_copy*CL_MEM_USE_HOST_PTR)|((int)device.info.patch_intel_gpu_above_4gb<<23), // for Intel GPUs set flag CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL = (1<<23)
                                  is_zero_copy ? ((capacity()+63ull)/64ull)*64ull : capacity(), // device_buffer capacity must be a multiple of 64 Bytes for CL_MEM_USE_HOST_PTR
                                  is_zero_copy ? (void*)host_buffer : nullptr,
                                  &error
                                  );
      if(error==-61) print_error("Memory size is too large at "+to_string((uint)(capacity()/1048576ull))+" MB. Device \""+device.info.name+"\" accepts a maximum buffer size of "+to_string(device.info.max_global_buffer)+" MB.");
      else if(error) print_error("Device buffer allocation failed with error code "+to_string(error)+".");
      device_buffer_exists = true;
    }
  }
public:
  T *x=nullptr, *y=nullptr, *z=nullptr, *w=nullptr; // host buffer auxiliary pointers for multi-dimensional array access (array of structures)
  T *s0=nullptr, *s1=nullptr, *s2=nullptr, *s3=nullptr, *s4=nullptr, *s5=nullptr, *s6=nullptr, *s7=nullptr, *s8=nullptr, *s9=nullptr, *sA=nullptr, *sB=nullptr, *sC=nullptr, *sD=nullptr, *sE=nullptr, *sF=nullptr;
  /**
   * @brief Allocates a paired host and/or device buffer initialized to `value`.
   * @param device          Target OpenCL `Device` (pass `*device`).
   * @param N               Number of elements per dimension.
   * @param dimensions      Number of Structure-of-Arrays (SoA) dimensions (1 to 16, default 1).
   * @param allocate_host   Whether to allocate host RAM buffer (default `true`).
   * @param allocate_device Whether to allocate OpenCL device buffer (default `true`).
   * @param value           Initial fill value (default `0`).
   * @param allow_zero_copy Allow zero-copy `CL_MEM_USE_HOST_PTR` on CPUs/iGPUs (default `true`).
   */
  inline Memory(Device& device, const ulong N, const uint dimensions=1u, const bool allocate_host=true, const bool allocate_device=true, const T value=(T)0, const bool allow_zero_copy=true) {
    if(!device.is_initialized()) print_error("No Device selected. Call Device constructor.");
    if(N*(ulong)dimensions==0ull) print_error("Memory size must be larger than 0.");
    this->N = N;
    this->d = dimensions;
    allocate_host_buffer(device, allocate_host, allow_zero_copy); // allocate host_buffer first
    allocate_device_buffer(device, allocate_device, allow_zero_copy); // allocate device_buffer second
    reset(value);
  }
  /**
   * @brief Wraps an existing external host pointer (e.g., `REAL(r_vec)` or `INTEGER(r_vec)`) without copying host RAM.
   * @param device      Target OpenCL `Device` (pass `*device`).
   * @param N           Number of elements per dimension.
   * @param dimensions  Number of SoA dimensions (1 to 16).
   * @param host_buffer Pointer to externally managed host memory.
   */
  inline Memory(Device& device, const ulong N, const uint dimensions, T* const host_buffer, const bool allocate_device=true, const bool allow_zero_copy=true) {
    if(!device.is_initialized()) print_error("No Device selected. Call Device constructor.");
    if(N*(ulong)dimensions==0ull) print_error("Memory size must be larger than 0.");
    this->N = N;
    this->d = dimensions;
    this->host_buffer = host_buffer;
    initialize_auxiliary_pointers();
    host_buffer_exists = true;
    external_host_buffer = true;
    allocate_device_buffer(device, allocate_device, allow_zero_copy);
    write_to_device();
  }
  inline Memory() {} // default constructor
  inline ~Memory() {
    delete_buffers();
  }
  template<typename U> operator Memory<U>(){
    return  Memory<U>(*(this->device), this->length(), this->dimensions(), (U*) this->host_buffer, false, true);
  }
  inline Memory& operator=(Memory&& memory) noexcept { // move assignment
    delete_buffers(); // delete existing buffers and restore default state
    N = memory.length(); // copy values/pointers from memory
    d = memory.dimensions();
    device = memory.device;
    cl_queue = memory.device->get_cl_queue();
    if(memory.host_buffer_exists) {
      host_buffer = memory.exchange_host_buffer(nullptr); // transfer host_buffer pointer
      host_buffer_unaligned = memory.exchange_host_buffer_unaligned(nullptr); // transfer host_buffer_unaligned pointer
      initialize_auxiliary_pointers();
      external_host_buffer = memory.external_host_buffer;
      host_buffer_exists = true;
    }
    if(memory.device_buffer_exists) {
      device_buffer = memory.get_cl_buffer(); // transfer device_buffer pointer
      device->info.memory_used += (uint)(capacity()/1048576ull); // track device memory usage
      is_zero_copy = memory.is_zero_copy;
      device_buffer_exists = true;
    }
    return *this; // destructor of memory will be called automatically
  }
  inline T* const exchange_host_buffer(T* const host_buffer) { // sets host_buffer to new pointer and returns old pointer
    T* const swap = this->host_buffer;
    this->host_buffer = host_buffer;
    return swap;
  }
  inline T* const exchange_host_buffer_unaligned(T* const host_buffer_unaligned) { // sets host_buffer_unaligned to new pointer and returns old pointer
    T* const swap = this->host_buffer_unaligned;
    this->host_buffer_unaligned = host_buffer_unaligned;
    return swap;
  }
  inline void add_host_buffer() { // makes only sense if there is no host buffer yet but an existing device buffer
    if(!host_buffer_exists&&device_buffer_exists) {
      host_buffer = new T[N*(ulong)d];
      initialize_auxiliary_pointers();
      read_from_device();
      host_buffer_exists = true;
    } else if(!device_buffer_exists) {
      print_error("There is no existing device buffer, so can't add host buffer.");
    }
  }
  inline void add_device_buffer(const bool allow_zero_copy=true) { // makes only sense if there is no device buffer yet but an existing host buffer
    if(!device_buffer_exists&&host_buffer_exists) {
      allocate_device_buffer(*device, true, allow_zero_copy);
      write_to_device();
    } else if(!host_buffer_exists) {
      print_error("There is no existing host buffer, so can't add device buffer.");
    }
  }
  inline void delete_host_buffer() {
    host_buffer_exists = false;
    if(!external_host_buffer) {
      host_buffer = nullptr;
      delete[] host_buffer_unaligned;
    }
    if(!device_buffer_exists) {
      N = 0ull;
      d = 1u;
    }
  }
  inline void delete_device_buffer() {
    if(device_buffer_exists) device->info.memory_used -= (uint)(capacity()/1048576ull); // track device memory usage
    device_buffer_exists = false;
    device_buffer = nullptr;
    if(!host_buffer_exists) {
      N = 0ull;
      d = 1u;
    }
  }
  inline void delete_buffers() {
    delete_device_buffer();
    delete_host_buffer();
  }
  /** @brief Fills the host buffer with `value` and synchronizes it to the device. */
  inline void reset(const T value=(T)0) {
    //if(device_buffer_exists) cl_queue.enqueueFillBuffer(device_buffer, value, 0ull, capacity()); // faster than "write_to_device();"
    if(host_buffer_exists) std::fill(host_buffer, host_buffer+range(), value); // faster than "for(ulong i=0ull; i<range(); i++) host_buffer[i] = value;"
    write_to_device(); // enqueueFillBuffer is broken for large buffers on Nvidia GPUs!
    //if(device_buffer_exists) cl_queue.finish();
  }
  /** @brief Returns the number of elements per dimension (`N`). */
  inline const ulong length() const { return N; }
  /** @brief Returns the number of Structure-of-Arrays dimensions (`d`). */
  inline const uint dimensions() const { return d; }
  /** @brief Returns the total number of elements across all dimensions (`N * d`). */
  inline const ulong range() const { return N*(ulong)d; }
  /** @brief Returns the total buffer size in bytes (`N * d * sizeof(T)`). */
  inline const ulong capacity() const { return N*(ulong)d*sizeof(T); } // returns capacity of the buffer in Bytes
  /** @brief Returns a raw pointer to the underlying host buffer. */
  inline T* const data() { return host_buffer; }
  inline const T* const data() const { return host_buffer; }
  inline T* const operator()() { return host_buffer; }
  inline const T* const operator()() const { return host_buffer; }
  /** @brief Indexed element access to the host buffer (`0 <= i < N * d`). */
  inline T& operator[](const ulong i) { return host_buffer[i]; }
  inline const T& operator[](const ulong i) const { return host_buffer[i]; }
  inline const T operator()(const ulong i) const { return host_buffer[i]; }
  inline const T operator()(const ulong i, const uint dimension) const { return host_buffer[i+(ulong)dimension*N]; } // array of structures
  /** @brief Copies the entire device buffer back to host RAM (no-op on zero-copy buffers). */
  inline void read_from_device(const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
#ifdef _WIN32
      // 🛡️ DER WINDOWS-DEADLOCK-BRECHER:
      // Zwingt Windows, die Befehlskette sofort an die RTX 4080 / Intel Iris abzufeuern,
      // und gibt dem Scheduler Zeit für den Thread-Wechsel, damit R nicht einfriert!
      clFlush(cl_queue());
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      // 🛡️ INTEL CPU DRIVER CRASH WALL
      // Erzwingt, dass alle vorherigen Berechnungen komplett abgeschlossen sind,
      // bevor der veränderte Buffer (z.B. von 10 auf 1000) gelesen wird!
      cl_queue.finish();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
      cl_queue.enqueueReadBuffer(device_buffer, blocking, 0ull, capacity(), (void*)host_buffer, event_waitlist, event_returned);
    }
  }
  /** @brief Copies the entire host buffer to device VRAM (no-op on zero-copy buffers). */
  inline void write_to_device(const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
#ifdef _WIN32
      // 🛡️ INTEL CPU ALLOCATION PROTECTOR
      // Zwingt die CPU-Runtime zu absolutem Stillstand, BEVOR ein neuer
      // Buffer mit veränderter Dimension im RAM verdrahtet wird.
      cl_queue.finish();
#endif      
      cl_queue.enqueueWriteBuffer(device_buffer, blocking, 0ull, capacity(), (void*)host_buffer, event_waitlist, event_returned);
    }
  }
  inline void read_from_device(const ulong offset, const ulong length, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      const ulong safe_offset=min(offset, range()), safe_length=min(length, range()-safe_offset);
      if(safe_length>0ull) {
#ifdef _WIN32
        clFlush(cl_queue());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
        cl_queue.enqueueReadBuffer(device_buffer, blocking, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
      }
    }
  }
  inline void write_to_device(const ulong offset, const ulong length, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      const ulong safe_offset=min(offset, range()), safe_length=min(length, range()-safe_offset);
      if(safe_length>0ull) cl_queue.enqueueWriteBuffer(device_buffer, blocking, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
    }
  }
  inline void read_from_device_1d(const ulong x0, const ulong x1, const int dimension=-1, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { // read 1D domain from device, either for all vector dimensions (-1) or for a specified dimension
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      const uint i0=(uint)max(0, dimension), i1=dimension<0 ? d : i0+1u;
      for(uint i=i0; i<i1; i++) {
        const ulong safe_offset=min((ulong)i*N+x0, range()), safe_length=min(x1-x0, range()-safe_offset);
        if(safe_length>0ull) cl_queue.enqueueReadBuffer(device_buffer, false, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
      }
      if(blocking) cl_queue.finish();
    }
  }
  inline void write_to_device_1d(const ulong x0, const ulong x1, const int dimension=-1, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { // write 1D domain to device, either for all vector dimensions (-1) or for a specified dimension
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      const uint i0=(uint)max(0, dimension), i1=dimension<0 ? d : i0+1u;
      for(uint i=i0; i<i1; i++) {
        const ulong safe_offset=min((ulong)i*N+x0, range()), safe_length=min(x1-x0, range()-safe_offset);
        if(safe_length>0ull) cl_queue.enqueueWriteBuffer(device_buffer, false, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
      }
      if(blocking) cl_queue.finish();
    }
  }
  inline void read_from_device_2d(const ulong x0, const ulong x1, const ulong y0, const ulong y1, const ulong Nx, const ulong Ny, const int dimension=-1, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { // read 2D domain from device, either for all vector dimensions (-1) or for a specified dimension
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      for(uint y=y0; y<y1; y++) {
        const ulong n = x0+y*Nx;
        const uint i0=(uint)max(0, dimension), i1=dimension<0 ? d : i0+1u;
        for(uint i=i0; i<i1; i++) {
          const ulong safe_offset=min((ulong)i*N+n, range()), safe_length=min(x1-x0, range()-safe_offset);
          if(safe_length>0ull) cl_queue.enqueueReadBuffer(device_buffer, false, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
        }
      }
      if(blocking) cl_queue.finish();
    }
  }
  inline void write_to_device_2d(const ulong x0, const ulong x1, const ulong y0, const ulong y1, const ulong Nx, const ulong Ny, const int dimension=-1, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { // write 2D domain to device, either for all vector dimensions (-1) or for a specified dimension
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      for(uint y=y0; y<y1; y++) {
        const ulong n = x0+y*Nx;
        const uint i0=(uint)max(0, dimension), i1=dimension<0 ? d : i0+1u;
        for(uint i=i0; i<i1; i++) {
          const ulong safe_offset=min((ulong)i*N+n, range()), safe_length=min(x1-x0, range()-safe_offset);
          if(safe_length>0ull) cl_queue.enqueueWriteBuffer(device_buffer, false, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
        }
      }
      if(blocking) cl_queue.finish();
    }
  }
  inline void read_from_device_3d(const ulong x0, const ulong x1, const ulong y0, const ulong y1, const ulong z0, const ulong z1, const ulong Nx, const ulong Ny, const ulong Nz, const int dimension=-1, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { // read 3D domain from device, either for all vector dimensions (-1) or for a specified dimension
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      for(uint z=z0; z<z1; z++) {
        for(uint y=y0; y<y1; y++) {
          const ulong n = x0+(y+z*Ny)*Nx;
          const uint i0=(uint)max(0, dimension), i1=dimension<0 ? d : i0+1u;
          for(uint i=i0; i<i1; i++) {
            const ulong safe_offset=min((ulong)i*N+n, range()), safe_length=min(x1-x0, range()-safe_offset);
            if(safe_length>0ull) cl_queue.enqueueReadBuffer(device_buffer, false, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
          }
        }
      }
      if(blocking) cl_queue.finish();
    }
  }
  inline void write_to_device_3d(const ulong x0, const ulong x1, const ulong y0, const ulong y1, const ulong z0, const ulong z1, const ulong Nx, const ulong Ny, const ulong Nz, const int dimension=-1, const bool blocking=true, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { // write 3D domain to device, either for all vector dimensions (-1) or for a specified dimension
    if(host_buffer_exists&&device_buffer_exists&&!is_zero_copy) {
      for(uint z=z0; z<z1; z++) {
        for(uint y=y0; y<y1; y++) {
          const ulong n = x0+(y+z*Ny)*Nx;
          const uint i0=(uint)max(0, dimension), i1=dimension<0 ? d : i0+1u;
          for(uint i=i0; i<i1; i++) {
            const ulong safe_offset=min((ulong)i*N+n, range()), safe_length=min(x1-x0, range()-safe_offset);
            if(safe_length>0ull) cl_queue.enqueueWriteBuffer(device_buffer, false, safe_offset*sizeof(T), safe_length*sizeof(T), (void*)(host_buffer+safe_offset), event_waitlist, event_returned);
          }
        }
      }
      if(blocking) cl_queue.finish();
    }
  }
  /** @brief Asynchronously enqueues a non-blocking device-to-host transfer. */
  inline void enqueue_read_from_device(const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { read_from_device(false, event_waitlist, event_returned); }
  /** @brief Asynchronously enqueues a non-blocking host-to-device transfer. */
  inline void enqueue_write_to_device(const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { write_to_device(false, event_waitlist, event_returned); }
  inline void enqueue_read_from_device(const ulong offset, const ulong length, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { read_from_device(offset, length, false, event_waitlist, event_returned); }
  inline void enqueue_write_to_device(const ulong offset, const ulong length, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) { write_to_device(offset, length, false, event_waitlist, event_returned); }
  /** @brief Blocks until all queued transfers on this buffer's command queue complete. */
  inline void finish_queue() { cl_queue.finish(); }
  inline const cl::Buffer& get_cl_buffer() const { return device_buffer; }
};

/**
 * @ingroup cpp_api
 * @brief Binds arguments and dispatches a compiled `__kernel` function on an OpenCL `Device`.
 *
 * Uses variadic templates to bind `Memory<T>` buffers and scalar arguments in order,
 * automatically padding the 1D/2D global ND-range to multiples of `WORKGROUP_SIZE` (64)
 * with safe `cl::NullRange` fallback for small grids (`N < workgroup_size`).
 */
class Kernel {
private:
  ulong N = 0ull; // kernel range
  ulong M = 0ull; // kernel range, 2d, not yet used
  uint number_of_parameters = 0u;
  string name = "";
  cl::Kernel cl_kernel;
  cl::NDRange cl_range_global, cl_range_local;
  cl::CommandQueue cl_queue;
  inline void check_for_errors(const int error) {
    if(error==-48) print_error("There is no OpenCL kernel with name \""+name+"(...)\" in the OpenCL C code! Check spelling!");
    if(error<-48&&error>-53) print_error("Parameters for OpenCL kernel \""+name+"(...)\" don't match between C++ and OpenCL C!");
    if(error==-54) print_error("Workgrop size "+to_string(WORKGROUP_SIZE)+" for OpenCL kernel \""+name+"(...)\" is invalid!");
    if(error!=0) print_error("OpenCL kernel \""+name+"(...)\" failed with error code "+to_string(error)+"!");
  }
  template<typename T> inline void link_parameter(const uint position, const Memory<T>& memory) {
    check_for_errors(cl_kernel.setArg(position, memory.get_cl_buffer()));
  }
  template<typename T> inline void link_parameter(const uint position, const T& constant) {
    check_for_errors(cl_kernel.setArg(position, sizeof(T), (void*)&constant));
  }
  inline void link_parameters(const uint starting_position) {
    number_of_parameters = max(number_of_parameters, starting_position);
  }
  template<class T, class... U> inline void link_parameters(const uint starting_position, const T& parameter, const U&... parameters) {
    link_parameter(starting_position, parameter);
    link_parameters(starting_position+1u, parameters...);
  }
public:
  /**
   * @brief Constructs a 1D kernel dispatch object and binds all kernel arguments.
   * @param device     Target OpenCL `Device` (pass `*device`).
   * @param N          Total number of 1D work-items.
   * @param name       Name of the `__kernel` function in the `.cl` source.
   * @param parameters Variadic list of `Memory<T>` buffers and scalar constants matching the kernel signature.
   */
  template<class... T> inline Kernel(const Device& device, const ulong N, const string& name, const T&... parameters) { // accepts Memory<T> objects and fundamental data type constants
    if(!device.is_initialized()) print_error("No OpenCL Device selected. Call Device constructor.");
    this->name = name;
    cl_kernel = cl::Kernel(device.get_cl_program(), name.c_str());
    link_parameters(0u, parameters...); // expand variadic template to link kernel parameters
    set_ranges(N);
    cl_queue = device.get_cl_queue();
  }
  template<class... T> inline Kernel(const Device& device, const ulong N, const uint workgroup_size, const string& name, const T&... parameters) { // accepts Memory<T> objects and fundamental data type constants
    if(!device.is_initialized()) print_error("No OpenCL Device selected. Call Device constructor.");
    cl_kernel = cl::Kernel(device.get_cl_program(), name.c_str());
    link_parameters(0u, parameters...); // expand variadic template to link kernel parameters
    set_ranges(N, (ulong)workgroup_size);
    cl_queue = device.get_cl_queue();
  }
  template<class... T> inline Kernel(const Device& device, const ulong N, const ulong M, const uint workgroup_size, const string& name, const T&... parameters) { // accepts Memory<T> objects and fundamental data type constants
    if(!device.is_initialized()) print_error("No OpenCL Device selected. Call Device constructor.");
    cl_kernel = cl::Kernel(device.get_cl_program(), name.c_str());
    link_parameters(0u, parameters...); // expand variadic template to link kernel parameters
    set_ranges_2d(N, M, (ulong)workgroup_size);
    cl_queue = device.get_cl_queue();
  }
  inline Kernel() {} // default constructor

  /**
   * @brief Configures the 1D global and local ND-range execution grid.
   * @param N              Total number of work-items.
   * @param workgroup_size Local workgroup size (defaults to `WORKGROUP_SIZE = 64`).
   */
  inline Kernel& set_ranges(const ulong N, const ulong workgroup_size=(ulong)WORKGROUP_SIZE) {
    this->N = N;

    // 🎯 FINALE MAC- & KLEINMATRIX-RETTUNG
    // Wenn das Grid kleiner als die Workgroup ist, überlassen wir der Hardware die Aufteilung (cl::NullRange)
    if (N < workgroup_size) {
      cl_range_global = cl::NDRange(N); // Exakte Thread-Anzahl ohne Aufrunden
      cl_range_local = cl::NullRange;   // Hardware entscheidet selbst
    } else {
      cl_range_global = cl::NDRange(((N + workgroup_size - 1ull) / workgroup_size) * workgroup_size);
      cl_range_local = cl::NDRange(workgroup_size);
    }
    return *this;
  }

  /**
   * @brief Configures a 2D global and local ND-range execution grid.
   * @param N              Grid extent along dimension 0 (`get_global_id(0)`).
   * @param M              Grid extent along dimension 1 (`get_global_id(1)`).
   * @param workgroup_size Local workgroup size (defaults to `WORKGROUP_SIZE = 64`).
   */
  inline Kernel& set_ranges_2d(const ulong N, const ulong M, const ulong workgroup_size=(ulong)WORKGROUP_SIZE) {
    this->N = N;
    this->M = M;

    if ((N * M) < workgroup_size) {
      cl_range_global = cl::NDRange(N, M);
      cl_range_local = cl::NullRange;
    } else {
      cl_range_global = cl::NDRange(((N + workgroup_size - 1ull) / workgroup_size) * workgroup_size,
                                    ((M + workgroup_size - 1ull) / workgroup_size) * workgroup_size);
      cl_range_local = cl::NDRange(workgroup_size);
    }
    return *this;
  }


  inline const ulong range() const { return N; }
  inline uint get_number_of_parameters() const { return number_of_parameters; }
  /** @brief Appends additional kernel arguments after the currently bound parameters. */
  template<class... T> inline Kernel& add_parameters(const T&... parameters) { // add parameters to the list of existing parameters
    link_parameters(number_of_parameters, parameters...); // expand variadic template to link kernel parameters
    return *this;
  }
  /** @brief Updates one or more kernel arguments starting at `starting_position` (useful for ping-pong buffer swaps). */
  template<class... T> inline Kernel& set_parameters(const uint starting_position, const T&... parameters) { // set parameters starting at specified position
    link_parameters(starting_position, parameters...); // expand variadic template to link kernel parameters
    return *this;
  }
  /** @brief Enqueues the kernel `t` times onto the command queue without blocking. */
  inline Kernel& enqueue_run(const uint t=1u, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    // dynamic workgroup rescue workaround on old macs
    // If cl_range_local is set, we check whether the global threads are a smooth multiple.
    // If not (or if global < local), we force the driver to auto-split via cl::NullRange.
    cl::NDRange actual_local = cl_range_local;
    if (cl_range_local.size() > 0 && cl_range_global.size() > 0) {
      size_t global_size = cl_range_global[0];
      size_t local_size = cl_range_local[0];
      if (global_size < local_size || (global_size % local_size != 0)) {
        actual_local = cl::NullRange; // Rescue for Mac & small test matrices!
      }
    }

    for(uint i=0u; i<t; i++) {
      check_for_errors(cl_queue.enqueueNDRangeKernel(cl_kernel, cl::NullRange, cl_range_global, actual_local, event_waitlist, event_returned));
    }
    return *this;
  }
  /** @brief Enqueues the kernel `t` times and blocks until execution finishes. */
  inline Kernel& run(const uint t=1u, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    enqueue_run(t, event_waitlist, event_returned);
    finish_queue();
    return *this;
  }
  /** @brief Shorthand operator equivalent to `run(t)`. */
  inline Kernel& operator()(const uint t=1u, const vector<Event>* event_waitlist=nullptr, Event* event_returned=nullptr) {
    return run(t, event_waitlist, event_returned);
  }
  inline Kernel& finish_queue() {
    cl_queue.finish();
    return *this;
  }
};
