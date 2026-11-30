use cuda_types::cuda::*;
use hip_runtime_sys::*;
use windows::Win32::Graphics::Dxgi::IDXGIAdapter;

use crate::r#impl::driver::global_state;
use std::io::Write;


fn log_d3d11(message: &str) {
    let path = std::env::temp_dir().join("zluda-d3d11-luid.log");

    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(file, "{}", message);
    }
}

pub(crate) unsafe fn get_device(device: &mut CUdevice, adapter: &IDXGIAdapter) -> CUresult {
    log_d3d11("get_device entered");

    let dx_desc = match adapter.GetDesc() {
        Ok(desc) => desc,
        Err(_) => {
            log_d3d11("IDXGIAdapter::GetDesc failed");
            return Err(CUerror::UNKNOWN);
        }
    };

    let dx_luid: [i8; 8] =
        std::mem::transmute::<_, [i8; 8]>(dx_desc.AdapterLuid);

    log_d3d11(&format!(
        "DXGI adapter LUID: {:02X?}",
        dx_luid.iter().map(|b| *b as u8).collect::<Vec<_>>()
    ));

    let device_count = global_state()?.devices.len();

    log_d3d11(&format!("HIP device count: {}", device_count));


    for dev in 0..device_count {
        let mut props = std::mem::zeroed();
        hipGetDevicePropertiesR0600(&mut props, dev as i32)?;

        log_d3d11(&format!(
            "HIP device {} LUID: {:02X?}",
            dev,
            props.luid.iter().map(|b| *b as u8).collect::<Vec<_>>()
        ));

        if props.luid == dx_luid {
            log_d3d11(&format!("MATCH FOUND: HIP device {}", dev));
            *device = dev as i32;
            return Ok(());
        }
    }

    // Diagnostic fallback: only one HIP device is available.
    if device_count == 1 {
        log_d3d11(
            "LUID mismatch; using HIP device 0 as single-device diagnostic fallback"
        );
        *device = 0;
        return Ok(());
    }

    log_d3d11("NO MATCHING HIP DEVICE");
    Err(CUerror::NOT_FOUND)

}

