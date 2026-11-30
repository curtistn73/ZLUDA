use cuda_types::cuda::*;
use hip_runtime_sys::*;
use windows::Win32::Graphics::Dxgi::IDXGIAdapter;

use crate::r#impl::driver::global_state;

pub(crate) unsafe fn get_device(device: &mut CUdevice, adapter: &IDXGIAdapter) -> CUresult {
    let dx_desc = adapter.GetDesc().map_err(|_| CUerror::UNKNOWN)?;

    let dx_luid: [i8; 8] =
        std::mem::transmute::<_, [i8; 8]>(dx_desc.AdapterLuid);

    eprintln!(
        "[ZLUDA D3D11] DXGI adapter LUID: {:02X?}",
        dx_luid.iter().map(|b| *b as u8).collect::<Vec<_>>()
    );

    let device_count = global_state()?.devices.len();

    eprintln!(
        "[ZLUDA D3D11] HIP device count: {}",
        device_count
    );

    for dev in 0..device_count {
        let mut props = std::mem::zeroed();
        hipGetDevicePropertiesR0600(&mut props, dev as i32)?;

        eprintln!(
            "[ZLUDA D3D11] HIP device {} LUID: {:02X?}",
            dev,
            props.luid.iter().map(|b| *b as u8).collect::<Vec<_>>()
        );

        if props.luid == dx_luid {
            eprintln!(
                "[ZLUDA D3D11] MATCH FOUND: HIP device {}",
                dev
            );
            *device = dev as i32;
            return Ok(());
        }
    }

    eprintln!("[ZLUDA D3D11] NO MATCHING HIP DEVICE");

    Err(CUerror::NOT_FOUND)
}
