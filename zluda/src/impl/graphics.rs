use crate::r#impl::context::{self, Context};
use cl3::{
    ext::CL_MEM_READ_WRITE,
    gl::{cl_context, cl_int, cl_mem, cl_mem_flags, cl_uint},
};
use cuda_types::cuda::*;
use hip_runtime_sys::{
    hipArray_t, hipError_t, hipGraphicsMapResources, hipGraphicsResource_t,
    hipGraphicsSubResourceGetMappedArray, hipGraphicsUnmapResources, hipStream_t,
};
use std::{ffi::c_void, io::Write, mem, ptr};
use windows::{
    core::Interface,
    Win32::Graphics::{
        Direct3D11::{ID3D11Device, ID3D11Resource, ID3D11Texture2D, ID3D11Texture3D},
        Dxgi::IDXGIAdapter,
    },
};
use zluda_common::FromCuda;

// Diagnostic logging for D3D11/OpenCL interoperability.
// Writes to %TEMP%/zluda-graphics.log in the Proton/Wine process environment.
fn log_graphics(message: &str) {
    let path = std::env::temp_dir().join("zluda-graphics.log");
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(file, "{}", message);
    }
}

pub(crate) struct OpenCLContext {
    _dll: libloading::os::windows::Library,
    cl_create_from_d3d11_texture_2d_khr: unsafe extern "C" fn(
        context: cl_context,
        flags: cl_mem_flags,
        resource: *mut c_void,
        subresource: cl_uint,
        errcode_ret: *mut cl_int,
    ) -> cl_mem,
    cl_create_from_d3d11_texture_3d_khr: unsafe extern "C" fn(
        context: cl_context,
        flags: cl_mem_flags,
        resource: *mut c_void,
        subresource: cl_uint,
        errcode_ret: *mut cl_int,
    ) -> cl_mem,
    ctx: opencl3::context::Context,
}

//                        ██
//                      ██  ██
//                    ██      ██
//                  ██          ██
//                  ██          ██
//                ██              ██
//              ██      ██████      ██
//              ██      ██████      ██
//            ██        ██████        ██
//            ██        ██████        ██
//          ██          ██████          ██
//        ██            ██████            ██
//        ██            ██████            ██
//      ██              ██████              ██
//      ██                                  ██
//    ██                ██████                ██
//    ██                ██████                ██
//  ██                  ██████                  ██
//  ██                                          ██
//    ██████████████████████████████████████████
//
// Warning: This code is very dumb. HIP doesn't have native support for D3D11
// interop. Instead we rely on the fact that AMD's HIP runtime and OpenCL
// runtime share the codebase. That means we can create OpenCL memory objects
// from D3D11 resources, pass them as HIP ones and everything more or less works
pub(crate) unsafe fn d3d11_register_resource(
    cuda_resource: &mut cuda_types::cuda::CUgraphicsResource,
    d3d_dresource: &ID3D11Resource,
    _flags: ::core::ffi::c_uint,
) -> CUresult {
    log_graphics(&format!(
        "register_resource: ID3D11Resource={:p}, flags={}",
        d3d_dresource.as_raw(),
        _flags
    ));

    if let Ok(d3d_dresource) = d3d_dresource.cast::<ID3D11Texture3D>() {
        log_graphics("resource type: ID3D11Texture3D");
        let device = match d3d_dresource.GetDevice() {
            Ok(device) => device,
            Err(err) => {
                log_graphics(&format!("Texture3D GetDevice failed: {:?}", err));
                return Err(CUerror::DEVICE_UNAVAILABLE);
            }
        };
        let mut errcode = 0;
        let clmem = with_opencl_context(&device, |opencl| {
            log_graphics("calling clCreateFromD3D11Texture3DKHR");
            let mem = (opencl.cl_create_from_d3d11_texture_3d_khr)(
                opencl.ctx.get(),
                CL_MEM_READ_WRITE,
                d3d_dresource.as_raw(),
                0,
                &mut errcode,
            );
            log_graphics(&format!(
                "clCreateFromD3D11Texture3DKHR returned mem={:p}, errcode={}",
                mem, errcode
            ));
            mem
        })?;
        if errcode != cl3::error_codes::CL_SUCCESS {
            log_graphics(&format!(
                "Texture3D import failed with OpenCL errcode={}",
                errcode
            ));
            return CUresult::ERROR_UNKNOWN;
        }
        *cuda_resource = clmem.cast();
        log_graphics(&format!("Texture3D registration succeeded: {:p}", clmem));
        return Ok(());
    } else if let Ok(d3d_dresource) = d3d_dresource.cast::<ID3D11Texture2D>() {
        log_graphics("resource type: ID3D11Texture2D");
        let device = match d3d_dresource.GetDevice() {
            Ok(device) => device,
            Err(err) => {
                log_graphics(&format!("Texture2D GetDevice failed: {:?}", err));
                return Err(CUerror::DEVICE_UNAVAILABLE);
            }
        };
        let mut errcode = 0;
        let clmem = with_opencl_context(&device, |opencl| {
            log_graphics("calling clCreateFromD3D11Texture2DKHR");
            let mem = (opencl.cl_create_from_d3d11_texture_2d_khr)(
                opencl.ctx.get(),
                CL_MEM_READ_WRITE,
                d3d_dresource.as_raw(),
                0,
                &mut errcode,
            );
            log_graphics(&format!(
                "clCreateFromD3D11Texture2DKHR returned mem={:p}, errcode={}",
                mem, errcode
            ));
            mem
        })?;
        if errcode != cl3::error_codes::CL_SUCCESS {
            log_graphics(&format!(
                "Texture2D import failed with OpenCL errcode={}",
                errcode
            ));
            return CUresult::ERROR_UNKNOWN;
        }
        *cuda_resource = clmem.cast();
        log_graphics(&format!("Texture2D registration succeeded: {:p}", clmem));
        return Ok(());
    }

    log_graphics("resource rejected: not ID3D11Texture2D or ID3D11Texture3D");
    CUresult::ERROR_INVALID_VALUE
}

fn with_opencl_context<T>(
    d3d_device: &ID3D11Device,
    fn_: impl FnOnce(&OpenCLContext) -> T,
) -> Result<T, CUerror> {
    log_graphics("with_opencl_context: entered");
    let cu_ctx: CUcontext = context::get_current_context()?;
    let ctx: &Context = FromCuda::<_, CUerror>::from_cuda(&cu_ctx)?;
    let global = crate::r#impl::driver::global_state()?;
    let device = global.devices.get(ctx.device as usize);
    let device = device.ok_or(CUerror::INVALID_DEVICE)?;
    log_graphics(&format!(
        "HIP context device index: {}; OpenCL context cached: {}",
        ctx.device,
        device.opencl_context.lock().map(|g| g.is_some()).unwrap_or(false)
    ));

    let mut opencl_context = device.opencl_context.lock().map_err(|_| CUerror::UNKNOWN)?;
    let opencl_context = match &*opencl_context {
        Some(c) => {
            log_graphics("using cached OpenCL D3D11 context");
            c
        }
        None => {
            log_graphics("initializing OpenCL D3D11 context");
            let ctx = initialize_opencl_context(d3d_device).map_err(|err| {
                log_graphics(&format!(
                    "initialize_opencl_context FAILED: {:?}",
                    err
                ));
                CUerror::UNKNOWN
            })?;
            *opencl_context = Some(ctx);
            log_graphics("OpenCL D3D11 context initialized successfully");
            opencl_context.as_mut().unwrap()
        }
    };
    Ok(fn_(opencl_context))
}

fn initialize_opencl_context(device: &ID3D11Device) -> opencl3::Result<OpenCLContext> {
    log_graphics("initialize_opencl_context: entered");

    let adapter = device.cast::<IDXGIAdapter>().map_err(|err| {
        log_graphics(&format!("ID3D11Device -> IDXGIAdapter cast FAILED: {:?}", err));
        opencl3::error_codes::ClError(opencl3::error_codes::CL_INVALID_DEVICE)
    })?;

    let adapter_desc = unsafe { adapter.GetDesc() }.map_err(|err| {
        log_graphics(&format!("IDXGIAdapter::GetDesc FAILED: {:?}", err));
        opencl3::error_codes::ClError(opencl3::error_codes::CL_INVALID_DEVICE)
    })?;
    let d3d_luid = adapter_desc.AdapterLuid;
    let d3d_luid_bytes: [u8; 8] =
        unsafe { mem::transmute::<_, [u8; 8]>(d3d_luid) };
    log_graphics(&format!(
        "D3D11 adapter LUID: {:02X?}",
        d3d_luid_bytes
    ));

    let platforms = opencl3::platform::get_platforms().map_err(|err| {
        log_graphics(&format!("OpenCL get_platforms FAILED: {:?}", err));
        err
    })?;
    log_graphics(&format!("OpenCL platform count: {}", platforms.len()));

    for (platform_index, p) in platforms.into_iter().enumerate() {
        let platform_name = p.name().unwrap_or_else(|err| {
            format!("<platform name query failed: {:?}>", err)
        });
        let platform_extensions = p.extensions().unwrap_or_else(|err| {
            format!("<platform extensions query failed: {:?}>", err)
        });
        log_graphics(&format!(
            "OpenCL platform[{}]: name='{}'; D3D11-sharing-advertised={}",
            platform_index,
            platform_name,
            platform_extensions.split_whitespace()
                .any(|e| e == "cl_khr_d3d11_sharing")
        ));

        let devices = p.get_devices(cl3::device::CL_DEVICE_TYPE_GPU).map_err(|err| {
            log_graphics(&format!(
                "platform[{}] get GPU devices FAILED: {:?}",
                platform_index, err
            ));
            err
        })?;
        log_graphics(&format!(
            "OpenCL platform[{}] GPU device count: {}",
            platform_index,
            devices.len()
        ));

        for raw_dev in &devices {
            let dev = opencl3::device::Device::new(*raw_dev);
            let dev_name = dev.name().unwrap_or_else(|err| {
                format!("<device name query failed: {:?}>", err)
            });
            let dev_extensions = dev.extensions().unwrap_or_else(|err| {
                format!("<device extensions query failed: {:?}>", err)
            });
            let dev_luid = dev.luid_khr();
            log_graphics(&format!(
                "OpenCL device: name='{}'; LUID={:?}; D3D11-sharing-advertised={}",
                dev_name,
                dev_luid,
                dev_extensions.split_whitespace()
                    .any(|e| e == "cl_khr_d3d11_sharing")
            ));
        }

        let ocl_dev = devices.into_iter().find(|dev| {
            let dev = opencl3::device::Device::new(*dev);
            let ocl_luid = dev.luid_khr();
            ocl_luid == Ok(unsafe { mem::transmute::<_, [u8; 8]>(d3d_luid) })
        });
        let Some(ocl_dev) = ocl_dev else {
            log_graphics(&format!(
                "platform[{}]: no OpenCL GPU matched D3D11 adapter LUID",
                platform_index
            ));
            continue;
        };
        log_graphics(&format!(
            "platform[{}]: found OpenCL device matching D3D11 adapter LUID",
            platform_index
        ));

        let opencl_context = opencl3::context::Context::from_devices(
            &[ocl_dev],
            &[
                cl3::ext::CL_CONTEXT_PLATFORM,
                p.id() as _,
                cl3::d3d11::CL_CONTEXT_D3D11_DEVICE_KHR as _,
                device.as_raw() as _,
                0,
            ],
            None,
            ptr::null_mut(),
        )
        .map_err(|err| {
            log_graphics(&format!(
                "OpenCL D3D11 Context::from_devices FAILED: {:?}",
                err
            ));
            err
        })?;
        log_graphics("OpenCL D3D11 Context::from_devices succeeded");

        let dll =
            libloading::os::windows::Library::open_already_loaded("OpenCL").map_err(|err| {
                log_graphics(&format!("OpenCL DLL lookup FAILED: {:?}", err));
                opencl3::error_codes::ClError(opencl3::error_codes::DLOPEN_RUNTIME_LOAD_FAILED)
            })?;

        let extensions_fn_for_platform = unsafe {
            dll.get::<cl3::ext::clIcdGetFunctionAddressForPlatformKHR_fn>(
                c"clGetExtensionFunctionAddressForPlatform".to_bytes_with_nul(),
            )
        }
        .map_err(|err| {
            log_graphics(&format!(
                "clGetExtensionFunctionAddressForPlatform lookup FAILED: {:?}",
                err
            ));
            opencl3::error_codes::ClError(opencl3::error_codes::DLOPEN_RUNTIME_LOAD_FAILED)
        })?
        .ok_or_else(|| {
            log_graphics("clGetExtensionFunctionAddressForPlatform symbol missing");
            opencl3::error_codes::ClError(opencl3::error_codes::DLOPEN_RUNTIME_LOAD_FAILED)
        })?;

        let cl_create_from_d3d11_texture_2d_khr = unsafe {
            extensions_fn_for_platform(p.id(), c"clCreateFromD3D11Texture2DKHR".as_ptr())
        };
        log_graphics(&format!(
            "clCreateFromD3D11Texture2DKHR function pointer: {}",
            if cl_create_from_d3d11_texture_2d_khr.is_null() { "NULL" } else { "available" }
        ));
        if cl_create_from_d3d11_texture_2d_khr.is_null() {
            log_graphics("clCreateFromD3D11Texture2DKHR unavailable");
            return Err(opencl3::error_codes::ClError(
                opencl3::error_codes::DLOPEN_RUNTIME_LOAD_FAILED,
            ));
        }

        let cl_create_from_d3d11_texture_3d_khr = unsafe {
            extensions_fn_for_platform(p.id(), c"clCreateFromD3D11Texture3DKHR".as_ptr())
        };
        log_graphics(&format!(
            "clCreateFromD3D11Texture3DKHR function pointer: {}",
            if cl_create_from_d3d11_texture_3d_khr.is_null() { "NULL" } else { "available" }
        ));
        if cl_create_from_d3d11_texture_3d_khr.is_null() {
            log_graphics("clCreateFromD3D11Texture3DKHR unavailable");
            return Err(opencl3::error_codes::ClError(
                opencl3::error_codes::DLOPEN_RUNTIME_LOAD_FAILED,
            ));
        }

        log_graphics("initialize_opencl_context: SUCCESS");
        return Ok(OpenCLContext {
            _dll: dll,
            cl_create_from_d3d11_texture_2d_khr: unsafe {
                mem::transmute(cl_create_from_d3d11_texture_2d_khr)
            },
            cl_create_from_d3d11_texture_3d_khr: unsafe {
                mem::transmute(cl_create_from_d3d11_texture_3d_khr)
            },
            ctx: opencl_context,
        });
    }

    log_graphics("initialize_opencl_context FAILED: no matching OpenCL device");
    Err(opencl3::error_codes::ClError(
        opencl3::error_codes::CL_DEVICE_NOT_FOUND,
    ))
}

pub(crate) unsafe fn map_resources(
    count: ::core::ffi::c_uint,
    resources: *mut hipGraphicsResource_t,
    stream: hipStream_t,
) -> hipError_t {
    hipGraphicsMapResources(count as i32, resources, stream)
}

pub(crate) unsafe fn unregister_resource(_resource: hipGraphicsResource_t) -> hipError_t {
    Ok(())
}

pub(crate) unsafe fn resource_set_map_flags_v2(
    _resource: hipGraphicsResource_t,
    _flags: ::core::ffi::c_uint,
) -> CUresult {
    Ok(())
}

pub(crate) unsafe fn unmap_resources(
    count: ::core::ffi::c_uint,
    resources: *mut hipGraphicsResource_t,
    stream: hipStream_t,
) -> hipError_t {
    hipGraphicsUnmapResources(count as i32, resources, stream)
}

pub(crate) unsafe fn sub_resource_get_mapped_array(
    array: *mut hipArray_t,
    resource: hipGraphicsResource_t,
    array_index: ::core::ffi::c_uint,
    mip_level: ::core::ffi::c_uint,
) -> hipError_t {
    hipGraphicsSubResourceGetMappedArray(array, resource, array_index, mip_level)
}
